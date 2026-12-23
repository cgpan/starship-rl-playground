"""Loads the Python file you write, and saves and restores the agent inside it."""

from __future__ import annotations

import importlib.util
import inspect
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor


class AgentError(Exception):
    """Something in the agent file needs fixing. The message says what."""


NOT_FINITE = (
    "act() returned numbers that are not finite (NaN or infinity). Training has probably blown up. "
    "A smaller learning rate often helps."
)
REWARD_NOT_FINITE = "reward(state) returned NaN or infinity for some rockets."


@dataclass(frozen=True)
class Task:
    """What an agent is told about its job when it is created."""

    challenge: int
    num_envs: int  # rockets flying at once
    obs_dim: int
    action_dim: int
    senses: list[str]  # what each observation column means
    scales: dict[str, float]  # what each observation was divided by
    controls: list[str]  # what each action column does
    device: torch.device

    @classmethod
    def of(cls, env) -> Task:
        return cls(
            challenge=env.challenge.number,
            num_envs=env.num_envs,
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            senses=env.senses,
            scales={name: float(scale) for name, scale in env.challenge.senses.items()},
            controls=env.controls,
            device=env.device,
        )


@dataclass
class AgentFile:
    """A loaded agent file: its agent class and, if it has one, its reward function."""

    path: Path
    agent_class: type
    reward: Callable | None

    def create(self, task: Task):
        """Make a new, untrained agent."""
        takes_task = bool(_parameters(self.agent_class))
        return self.agent_class(task) if takes_task else self.agent_class()

    @property
    def can_learn(self) -> bool:
        return callable(getattr(self.agent_class, "learn", None))


def load_agent_file(path: str | Path) -> AgentFile:
    path = Path(path)
    if not path.is_file():
        raise AgentError(
            f"There is no file called {path}. To make a starter file, run: starship new {path.name}"
        )
    # Give each file its own module name so two agents never overwrite each other.
    name = f"starship_agent_{path.stem}_{abs(hash(path.resolve()))}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise AgentError(f"{path} is not a Python file. Its name should end in .py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    folder = str(path.resolve().parent)
    if folder not in sys.path:
        sys.path.append(folder)  # so that the file can import others beside it
    writes_bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)  # mistakes in the file surface here with their traceback
    finally:
        sys.dont_write_bytecode = writes_bytecode

    agents = [c for c in vars(module).values() if inspect.isclass(c) and hasattr(c, "act")]
    # MyAgent wins, also when it was imported. Otherwise there must be one class to pick from.
    found = [c for c in agents if c is getattr(module, "MyAgent", None)] or [
        c for c in agents if c.__module__ == name
    ]
    if len(found) != 1:
        names = ", ".join(c.__name__ for c in found) or "none"
        raise AgentError(
            f"{path.name} should have one class with an act() method (found: {names}). "
            "If you need several, call the one to use MyAgent."
        )
    reward = getattr(module, "reward", None)
    if reward is not None and not callable(reward):
        raise AgentError(f"In {path.name}, reward should be a function: def reward(state): ...")
    return AgentFile(path, found[0], reward)


def policy(agent, explore: bool) -> Callable[[Tensor], Tensor]:
    """The agent's act(), with explore passed on if act() accepts it."""
    parameters = _parameters(agent.act)
    if "explore" in parameters:
        act = lambda obs: agent.act(obs, explore=explore)  # noqa: E731
    else:
        act = agent.act

    @torch.no_grad()
    def choose(obs: Tensor) -> Tensor:
        actions = act(obs)
        if not isinstance(actions, Tensor):
            actions = torch.as_tensor(actions, dtype=torch.float32, device=obs.device)
        return actions

    return choose


# ---------------------------------------------------------------- Saving and restoring


def agent_state(agent) -> dict:
    """Everything needed to bring this agent back: networks, optimisers, tensors and numbers."""
    if callable(getattr(agent, "state_dict", None)):
        return {"own": agent.state_dict()}
    saved, skipped = {}, []
    for name, value in vars(agent).items():
        if isinstance(value, torch.nn.Parameter | Tensor):
            saved[name] = value.detach().clone()
        elif callable(getattr(value, "state_dict", None)):
            saved[name] = value.state_dict()
        elif isinstance(value, bool | int | float | str | None):
            saved[name] = value
        elif not _holds_only_parameters(value):
            skipped.append(name)
    return {"attributes": saved, "skipped": skipped}


def restore_agent(agent, state: dict) -> None:
    """Undo :func:`agent_state` on a freshly created agent."""
    if "own" in state:
        agent.load_state_dict(state["own"])
        return
    for name, saved in state["attributes"].items():
        current = getattr(agent, name, None)
        if isinstance(current, Tensor) and isinstance(saved, Tensor):
            with torch.no_grad():
                current.copy_(saved)  # in place, so optimisers keep pointing at it
        elif callable(getattr(current, "load_state_dict", None)):
            current.load_state_dict(saved)
        else:
            setattr(agent, name, saved)


def _holds_only_parameters(value) -> bool:
    """True for things like ``self.parameters = [...]``, which the networks already cover."""
    if isinstance(value, torch.device | torch.dtype | Task):
        return True
    return isinstance(value, list | tuple) and all(isinstance(v, torch.nn.Parameter) for v in value)


def _parameters(function) -> list[str]:
    try:
        return list(inspect.signature(function).parameters)
    except (TypeError, ValueError):
        return []
