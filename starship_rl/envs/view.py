"""What a flight looks like right now, in everyday units. Reward functions receive this."""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch import Tensor

from .challenge import Challenge

FLYING, LANDED, HIT_HARD, TIPPED, MISSED, FLEW_AWAY, NO_FUEL = range(7)

OUTCOMES = {
    FLYING: "Still flying",
    LANDED: "Landed",
    HIT_HARD: "Hit too hard",
    TIPPED: "Tipped or slid",
    MISSED: "Missed the pad",
    FLEW_AWAY: "Flew away",
    NO_FUEL: "Out of fuel or time",
}


@dataclass
class View:
    """One row per rocket. Positions and speeds are those of the bottom of the ship."""

    position: Tensor  # [N, 3] m from the pad centre: east, north, up
    velocity: Tensor  # [N, 3] m/s: east, north, up
    nose: Tensor  # [N, 3] direction the nose points, length 1
    nose_rate: Tensor  # [N, 3] 1/s, how fast that direction is changing
    belly: Tensor  # [N, 3] direction the heat shield faces, length 1
    fuel: Tensor  # [N] t
    throttle: Tensor  # [N, 3] each engine's thrust, 0 to 1
    lit: Tensor  # [N, 3] True for engines that burn or are starting
    spent: Tensor  # [N, 3] True for engines that burned and went out. They stay out.
    steering: Tensor  # [N, 2] where the engines point, -1 to 1
    flaps: Tensor  # [N, 4] 0 folded to 1 open
    time: Tensor  # [N] s since the flight started
    outcome: Tensor  # [N] a key of OUTCOMES. 0 while flying.
    touched: Tensor  # [N] True on the step where the ship meets the ground
    challenge: Challenge  # what they are flying, with its limits and its plan
    previous: View | None = None  # the same rockets one decision earlier

    @property
    def height(self) -> Tensor:
        """Metres above the pad."""
        return self.position[:, 2]

    @property
    def distance(self) -> Tensor:
        """Metres sideways from the pad centre."""
        return self.position[:, :2].norm(dim=1)

    @property
    def falling_speed(self) -> Tensor:
        """m/s, positive when coming down."""
        return -self.velocity[:, 2]

    @property
    def sideways_speed(self) -> Tensor:
        """m/s, never negative."""
        return self.velocity[:, :2].norm(dim=1)

    @property
    def tilt(self) -> Tensor:
        """Degrees away from upright."""
        sideways = self.nose[:, :2].norm(dim=1)
        return torch.rad2deg(torch.atan2(sideways, self.nose[:, 2]))

    @property
    def spin(self) -> Tensor:
        """How fast the ship is tipping, in degrees per second."""
        return torch.rad2deg(self.nose_rate.norm(dim=1))

    @property
    def landed(self) -> Tensor:
        """True on the one step where a rocket lands within all limits."""
        return self.outcome == LANDED

    @property
    def crashed(self) -> Tensor:
        """True on the one step where a flight ends any other way."""
        return self.outcome > LANDED

    def where(self, mask: Tensor, other: View) -> View:
        """This view where ``mask`` is True, ``other`` elsewhere. Drops ``previous``."""
        picked = {"challenge": self.challenge}
        for f in fields(self):
            a, b = getattr(self, f.name), getattr(other, f.name)
            if isinstance(a, Tensor):
                picked[f.name] = torch.where(mask.reshape(-1, *[1] * (a.dim() - 1)), a, b)
        return View(**picked)
