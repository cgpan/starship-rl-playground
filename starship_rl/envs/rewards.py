"""The reward used unless your agent file defines its own ``reward(state)``."""

from __future__ import annotations

from torch import Tensor

from .view import View


def default_reward(state: View) -> Tensor:
    """Pay for getting closer to a good landing, then for the landing itself.

    ``state`` is a :class:`~starship_rl.envs.view.View`. ``state.previous`` is the same rockets
    one decision earlier, so ``trouble(state.previous) - trouble(state)`` is this step's progress.
    """
    progress = trouble(state.previous) - trouble(state)
    return progress + 5.0 * state.landed - 5.0 * state.crashed


def trouble(state: View) -> Tensor:
    """How far a rocket is from sitting still, upright, on the pad. Zero is perfect."""
    # Braking gently at 1 m/s^2 from this speed brings the ship to walking pace at the pad.
    safe_speed = 1.0 + (2.0 * state.height.clamp(min=0)).sqrt()
    return (
        state.distance / 5
        + state.height / 50
        + (state.falling_speed - safe_speed).abs() / 5
        + state.sideways_speed / 3
        + state.tilt / 10
        + state.spin / 10
    )
