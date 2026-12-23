"""The reward used unless your agent file defines its own ``reward(state)``."""

from __future__ import annotations

import torch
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
    """How far a rocket is from where it should be at this height. Zero is perfect.

    That is above the pad, falling at the right speed, not sliding or spinning, and upright. For a
    ship that still falls belly first, lying flat is right. The numbers are in challenges.yaml.
    """
    plan = state.challenge.plan
    height = state.height.clamp(min=0)
    # Braking steadily from this speed brings the ship to walking pace at the pad.
    right_speed = (1.0 + (2.0 * plan["braking"] * height).sqrt()).clamp(max=plan["top_speed"])
    right_tilt = torch.zeros_like(height)
    if "lie_flat_above" in plan:
        low, high = plan["upright_below"], plan["lie_flat_above"]
        right_tilt = 90 * ((height - low) / (high - low)).clamp(0, 1)
    return (
        state.distance / (height / 40).clamp(min=5)  # up high there is still time to move over
        + 4 * state.height / plan["start_height"]
        + (state.falling_speed - right_speed).abs() / 5
        + state.sideways_speed / 3
        + (state.tilt - right_tilt).abs() / 10
        + state.spin / 10
    )
