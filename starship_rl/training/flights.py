"""Flies a policy once from a fixed set of starts, scores it, and records every flight."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from ..envs import OUTCOMES, LandingEnv
from ..envs.view import FLYING, LANDED
from .agent_file import NOT_FINITE, REWARD_NOT_FINITE, AgentError

# What is recorded for each rocket, ten times per second.
CHANNELS = (
    "x", "y", "height",  # m, bottom of the ship
    "speed_x", "speed_y", "speed_up",  # m/s
    "qw", "qx", "qy", "qz",  # attitude quaternion
    "engine_1", "engine_2", "engine_3",  # thrust, 0 to 1
    "steer_x", "steer_y",  # where the engines point, -1 to 1
    "flap_1", "flap_2", "flap_3", "flap_4",  # 0 folded to 1 open
    "fuel",  # t
)  # fmt: skip


@dataclass
class Flights:
    """One flight per start, and how each went."""

    frames: np.ndarray  # [channels, rockets, frames] float32
    end_frame: np.ndarray  # [rockets] the frame where each flight ended
    outcome: np.ndarray  # [rockets] a key of OUTCOMES
    touched: np.ndarray  # [rockets] True if the flight ended on the ground, not in the air
    wind: np.ndarray  # [rockets, 3] steady wind, m/s
    total_reward: np.ndarray  # [rockets]
    step_time: float  # s between frames

    def value(self, channel: str) -> np.ndarray:
        """[rockets] a channel's last value in each flight."""
        rows = np.arange(len(self.end_frame))
        return self.frames[CHANNELS.index(channel), rows, self.end_frame]

    def score(self) -> dict:
        """The numbers shown for a version. Speeds and fuel are None when no flight has them."""
        landed = self.outcome == LANDED

        def mean(values, rows):
            return float(values[rows].mean()) if rows.any() else None

        return {
            "flights": len(landed),
            "landed": float(landed.mean()),
            "reward": float(self.total_reward.mean()),
            "touchdown_speed": mean(-self.value("speed_up"), self.touched),
            "fuel_left": mean(self.value("fuel"), landed),
            "flight_time": float(self.end_frame.mean() * self.step_time),
            "outcomes": {
                name: int((self.outcome == code).sum())
                for code, name in OUTCOMES.items()
                if code != FLYING
            },
        }


@torch.no_grad()
def fly(env: LandingEnv, act: Callable[[Tensor], Tensor], starts) -> Flights:
    """Fly every rocket of ``env`` once from ``starts`` and record it.

    The environment restarts rockets whose flight ended. We ignore those extra flights.
    """
    env.gust_seed(0)
    obs = env.reset(starts)
    count = env.num_envs
    going = torch.ones(count, dtype=torch.bool, device=env.device)
    outcome = torch.zeros(count, dtype=torch.long, device=env.device)
    touched = torch.zeros(count, dtype=torch.bool, device=env.device)
    end_frame = torch.zeros(count, dtype=torch.long, device=env.device)
    total = torch.zeros(count, device=env.device)
    sane = torch.ones((), dtype=torch.bool, device=env.device)
    frame = _frame(env.view, env.state)
    frames = [frame]
    longest = round(env.challenge.flight_limits["time"] / env.dynamics.step_time) + 1
    for step in range(1, longest + 1):
        actions = act(obs)
        sane = sane & torch.isfinite(actions).all()
        obs, reward, done, info = env.step(actions)
        # Hold each rocket's last frame once its flight is over.
        frame = torch.where(going, _frame(info["final"], info["final_state"]), frame)
        frames.append(frame)
        total += reward * going
        ended = done & going
        outcome = torch.where(ended, info["final"].outcome, outcome)
        touched = touched | (ended & info["final"].touched)
        end_frame = torch.where(ended, step, end_frame)
        going = going & ~done
        if step % 10 == 0 and not (going.any() and sane):  # every step would slow a GPU down
            break
    if not sane:
        raise AgentError(NOT_FINITE)
    if not torch.isfinite(total).all():
        raise AgentError(REWARD_NOT_FINITE)
    last = int(end_frame.max().item())
    return Flights(
        frames=torch.stack(frames[: last + 1], dim=2).cpu().numpy(),
        end_frame=end_frame.cpu().numpy(),
        outcome=outcome.cpu().numpy(),
        touched=touched.cpu().numpy(),
        wind=env.steady_wind_at_start.cpu().numpy(),
        total_reward=total.cpu().numpy(),
        step_time=env.dynamics.step_time,
    )


def _frame(view, state) -> Tensor:
    """[channels, rockets] for one moment."""
    rows = torch.cat(
        (view.position, view.velocity, state.attitude, view.throttle, view.steering, view.flaps),
        dim=1,
    )
    return torch.cat((rows, view.fuel[:, None]), dim=1).T
