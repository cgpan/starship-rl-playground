"""Reads ``challenges.yaml``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

CHALLENGES_FILE = Path(__file__).with_name("challenges.yaml")


@dataclass(frozen=True)
class Challenge:
    number: int
    name: str
    goal: str
    teaches: str
    simplified: str  # what is easier here than on the real ship
    engines: int
    engines_on_centreline: bool
    controls: dict[str, str]  # name: what it does
    senses: dict[str, float]  # name: what the reading is divided by
    sense_notes: dict[str, str]  # name: what the reading means
    start: dict
    plan: dict[str, float]
    training: dict[str, int]
    landing_limits: dict[str, float]
    flight_limits: dict[str, float]
    glide: dict[str, float] | None = None  # rules for the way down, if there are any


def all_challenges() -> dict[int, Challenge]:
    with open(CHALLENGES_FILE, encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    return {int(number): _read(int(number), values) for number, values in raw.items()}


def _read(number: int, values: dict) -> Challenge:
    senses = values.pop("senses")
    return Challenge(
        number=number,
        senses={name: float(scale) for name, (scale, _) in senses.items()},
        sense_notes={name: note for name, (_, note) in senses.items()},
        **values,
    )


def get_challenge(number: int) -> Challenge:
    challenges = all_challenges()
    if number not in challenges:
        choices = ", ".join(str(n) for n in challenges)
        raise ValueError(f"There is no challenge {number} yet. Available: {choices}.")
    return challenges[number]
