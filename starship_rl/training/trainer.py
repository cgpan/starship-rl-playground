"""The training loop: fly, let the agent learn, and now and then save a version to watch."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from ..envs import FLYING, LANDED, LandingEnv
from ..sim import Vehicle
from .agent_file import (
    NOT_FINITE,
    REWARD_NOT_FINITE,
    AgentError,
    AgentFile,
    Task,
    agent_state,
    policy,
    restore_agent,
)
from .flights import Flights, fly
from .replay import pack
from .rollout import Rollout
from .runs import RunFolder

SCORE_SEED = 20_000_003  # starts used to score every version, never used for training
DEFAULT_ROLLOUT_STEPS = 64


@dataclass
class Settings:
    """How to train."""

    level: int = 1
    envs: int = 256
    updates: int = 150  # how many times learn() is called
    versions: int = 24  # how many versions to save besides the untrained one
    flights: int = 256  # flights per score, and rockets you can watch
    seed: int = 0
    wind: float = 0.0  # m/s, strongest wind during training
    device: str = "cpu"


class Trainer:
    """Trains one agent and writes everything worth keeping into its run folder."""

    def __init__(self, file: AgentFile, settings: Settings, run: RunFolder, vehicle: Vehicle):
        torch.manual_seed(settings.seed)
        self.settings, self.run, self.file = settings, run, file
        self.env = make_env(file, settings, settings.envs, vehicle, seed=settings.seed)
        self.task = Task.of(self.env)
        self.agent = file.create(self.task)
        self.show_env = make_env(file, settings, settings.flights, vehicle, seed=SCORE_SEED)
        self.show_starts = self.show_env.sample_starts(settings.flights, SCORE_SEED, settings.wind)
        self.collector = Collector(self.env, self.agent)
        self.update = 0
        self.saved: list[dict] = []
        self.training_time = 0.0

    @property
    def decisions(self) -> int:
        return self.update * self.collector.steps * self.settings.envs

    def start_from(self, policy_file: dict) -> None:
        """Begin with what an earlier run learned instead of from nothing."""
        try:
            restore_agent(self.agent, policy_file["agent"])
        except (RuntimeError, KeyError, ValueError) as problem:
            raise AgentError(
                f"The saved policy does not fit this agent. Has the network changed? ({problem})"
            ) from problem

    def train(
        self,
        on_version: Callable[[dict], None] = lambda version: None,
        between_updates: Callable[[], None] = lambda: None,
    ) -> None:
        on_version(self.save_version())
        if not self.file.can_learn:
            return
        schedule = version_schedule(self.settings.updates, self.settings.versions)
        while self.update < self.settings.updates:
            started = time.perf_counter()
            rollout, flown = self.collector.collect(self.update / self.settings.updates)
            numbers = self.agent.learn(rollout) or {}
            self.update += 1
            self.training_time += time.perf_counter() - started
            line = {"update": self.update, "decisions": self.decisions, **flown}
            self.run.add_update({**line, "agent": plain_numbers(numbers)})
            if self.update in schedule:
                on_version(self.save_version())
            between_updates()

    def save_version(self) -> dict:
        """Score the policy as it is now and keep it, with a recording of its flights."""
        act = policy(self.agent, explore=False)
        flights = fly(self.show_env, act, self.show_starts)
        number = len(self.saved)
        line = {
            "update": self.update,
            "decisions": self.decisions,
            "seconds": round(self.training_time, 2),
            "score": flights.score(),
        }
        obs = self.show_env.reset(self.show_starts)
        saved_policy = {"agent": agent_state(self.agent), "check": _sample(act, obs)}
        self.run.add_version(number, line, pack(flights, version=number), saved_policy)
        self.saved.append({"version": number, **line})
        return self.saved[-1]

    def finish(self, status: str) -> dict:
        """Write down how the run ended, and make sure its last state is one of the versions."""
        if not self.saved or self.saved[-1]["update"] != self.update:
            self.save_version()
        return self.run.update_info(
            status=status,
            updates_done=self.update,
            training_seconds=round(self.training_time, 1),
            best_version=best_version(self.saved)["version"],
        )


class Collector:
    """Flies the training rockets and gathers what learn() needs."""

    def __init__(self, env: LandingEnv, agent):
        self.env, self.agent = env, agent
        self.steps = int(getattr(agent, "rollout_steps", DEFAULT_ROLLOUT_STEPS))
        self.act = policy(agent, explore=True)
        shape = (self.steps, env.num_envs)
        self.observations = torch.empty(*shape, env.obs_dim, device=env.device)
        self.actions = torch.empty(*shape, env.action_dim, device=env.device)
        self.rewards = torch.empty(shape, device=env.device)
        self.outcomes = torch.empty(shape, dtype=torch.long, device=env.device)
        self.flight_reward = torch.zeros(env.num_envs, device=env.device)
        self.obs = env.reset()

    @torch.no_grad()
    def collect(self, progress: float = 0.0) -> tuple[Rollout, dict]:
        """One rollout, and a summary of the flights that ended during it."""
        finished_reward = torch.zeros((), device=self.env.device)
        for t in range(self.steps):
            actions = self.act(self.obs)
            self.observations[t] = self.obs
            self.obs, reward, done, info = self.env.step(actions)
            self.actions[t] = actions
            self.rewards[t] = reward
            self.outcomes[t] = info["final"].outcome
            self.flight_reward += reward
            finished_reward += (self.flight_reward * done).sum()
            self.flight_reward *= ~done
        if not torch.isfinite(self.actions).all():
            raise AgentError(NOT_FINITE)
        if not torch.isfinite(self.rewards).all():
            raise AgentError(REWARD_NOT_FINITE)

        ended = int((self.outcomes != FLYING).sum())
        landed = int((self.outcomes == LANDED).sum())
        summary = {
            "flights": ended,
            "landed": landed / ended if ended else None,
            "reward": float(finished_reward) / ended if ended else None,
        }
        # Fresh copies, so an agent that keeps old rollouts does not see them overwritten.
        rollout = Rollout(
            observations=self.observations.clone(),
            actions=self.actions.clone(),
            rewards=self.rewards.clone(),
            dones=self.outcomes != FLYING,
            last_observation=self.obs.clone(),
            progress=progress,
        )
        return rollout, summary


class Reflyer:
    """Flies saved versions of a run again, for example in a different wind. Uses the CPU."""

    def __init__(self, run: RunFolder, file: AgentFile):
        self.run, self.file = run, file
        self.info = run.info()
        self.vehicle = Vehicle(run.vehicle_file)

    def fly(self, version: int, wind: float, flights: int, seed: int = SCORE_SEED) -> Flights:
        """The same starting positions as the version's own recording, with a wind from the east."""
        settings = Settings(level=self.info["level"], wind=wind)
        env = make_env(self.file, settings, flights, self.vehicle, seed=seed)
        agent = self.load(version, Task.of(env))
        state, winds = env.sample_starts(flights, seed, wind)
        winds = torch.zeros_like(winds)
        winds[:, 0] = -wind
        return fly(env, policy(agent, explore=False), (state, winds))

    def load(self, version: int, task: Task):
        """Bring back the agent as it was at ``version``, and check that it really is the same."""
        saved = self.run.load_policy(version)
        agent = self.file.create(task)
        restore_agent(agent, saved["agent"])
        check = saved["check"]
        if check["repeatable"]:
            actions = policy(agent, explore=False)(check["obs"])
            if not torch.allclose(actions, check["actions"], atol=1e-3):
                skipped = ", ".join(saved["agent"].get("skipped", [])) or "something"
                raise AgentError(
                    f"Version {version} does not act the way it did when it was saved, because the "
                    f"agent keeps something that cannot be saved ({skipped}). Give your agent "
                    "state_dict() and load_state_dict(state) methods that cover it."
                )
        return agent


def _sample(act, obs: Tensor) -> dict:
    """A few observations and the actions they lead to, to recognise this policy by later."""
    first, second = act(obs), act(obs)
    return {
        "obs": obs[:8].cpu(),
        "actions": first[:8].cpu(),
        "repeatable": bool(torch.equal(first, second)),
    }


def make_env(file: AgentFile, settings: Settings, count: int, vehicle: Vehicle, seed: int):
    return LandingEnv(
        level=settings.level,
        num_envs=count,
        device=settings.device,
        seed=seed,
        wind=settings.wind,
        reward=file.reward,
        vehicle=vehicle,
    )


def version_schedule(updates: int, versions: int) -> set[int]:
    """After which updates to save a version: close together early, when most changes."""
    return {max(1, round(updates * (i / versions) ** 1.5)) for i in range(1, versions + 1)}


def best_version(versions: list[dict]) -> dict:
    """The version that lands most often. The reward breaks ties."""
    return max(versions, key=lambda v: (v["score"]["landed"], v["score"]["reward"]))


def plain_numbers(numbers: dict) -> dict:
    """What learn() returned, as numbers that can be written to a file."""
    plain = {}
    for name, value in numbers.items():
        try:
            plain[str(name)] = float(value)
        except (TypeError, ValueError):
            raise AgentError(
                f"learn() returned {name}={value!r}. It should return a dictionary of single "
                "numbers, or nothing."
            ) from None
    return plain


# ---------------------------------------------------------------- Choosing a device


@dataclass
class Trial:
    """How one device did on a single update of the user's own agent."""

    device: str
    envs: int
    decisions_per_second: float
    memory: int | None  # bytes at the busiest moment, or None where it can't be measured


def available_devices() -> list[str]:
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    if torch.backends.mps.is_available():
        devices.append("mps")
    return devices


class DeviceError(Exception):
    """A graphics card that cannot be trusted with a neural network."""


def check_device(device: str) -> None:
    """Make sure that one neural network layer gives the same numbers as on the CPU.

    PyTorch 2.16 leaves out the bias on some Macs with macOS 26, and agents would then learn
    nonsense without any error. See https://github.com/pytorch/pytorch/issues/188438
    """
    if not torch.allclose(_layer_on(device), _layer_on("cpu"), atol=1e-3):
        raise DeviceError(
            f"PyTorch {torch.__version__} gets neural networks wrong on this "
            f"{device_name(device)}. Another version of PyTorch may work. The CPU does."
        )


def _layer_on(device: str) -> Tensor:
    generator = torch.Generator().manual_seed(0)
    sizes = {"input": (8, 14), "weight": (64, 14), "bias": (64,)}
    numbers = {name: torch.randn(size, generator=generator) for name, size in sizes.items()}
    layer = torch.nn.functional.linear(**{name: n.to(device) for name, n in numbers.items()})
    return layer.cpu()


def device_name(device: str) -> str:
    if device.startswith("cuda"):
        return torch.cuda.get_device_name(device)
    return "Apple GPU" if device == "mps" else "CPU"


def try_device(file: AgentFile, settings: Settings, vehicle: Vehicle) -> Trial:
    """Time one update with a throwaway agent, after one more to warm up."""
    device = settings.device
    check_device(device)
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    env = make_env(file, settings, settings.envs, vehicle, seed=1)
    agent = file.create(Task.of(env))
    collector = Collector(env, agent)

    def one_update():
        rollout, _ = collector.collect()
        if file.can_learn:
            agent.learn(rollout)
        _wait_for(device)

    one_update()
    started = time.perf_counter()
    one_update()
    seconds = time.perf_counter() - started
    decisions = collector.steps * settings.envs
    return Trial(device, settings.envs, decisions / seconds, _memory_used(device))


def _wait_for(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _memory_used(device: str) -> int | None:
    if device.startswith("cuda"):
        return torch.cuda.max_memory_reserved()
    if device == "mps":
        return torch.mps.driver_allocated_memory()
    return None
