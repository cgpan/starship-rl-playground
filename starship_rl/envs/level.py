"""Reads ``levels.yaml``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

LEVELS_FILE = Path(__file__).with_name("levels.yaml")


@dataclass(frozen=True)
class Level:
    number: int
    name: str
    goal: str
    teaches: str
    engines: int
    engines_on_centreline: bool
    controls: dict[str, str]
    senses: dict[str, float]
    start: dict
    landing_limits: dict[str, float]
    flight_limits: dict[str, float]


def all_levels() -> dict[int, Level]:
    with open(LEVELS_FILE, encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    return {int(number): Level(number=int(number), **values) for number, values in raw.items()}


def get_level(number: int) -> Level:
    levels = all_levels()
    if number not in levels:
        choices = ", ".join(str(n) for n in levels)
        raise ValueError(f"There is no level {number} yet. Available: {choices}.")
    return levels[number]
