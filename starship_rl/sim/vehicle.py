"""Loads a vehicle file such as ``starship_v3.yaml`` and works out the numbers physics needs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

GRAVITY = 9.80665  # m/s^2, also the definition of one tonne-force
AIR_DENSITY = 1.225  # kg/m^3 at sea level
AIR_SCALE_HEIGHT = 8500.0  # m, height over which air density falls by a factor of e
LABELS = ("published", "estimate", "assumption")

DEFAULT_VEHICLE = Path(__file__).with_name("starship_v3.yaml")


@dataclass(frozen=True)
class Entry:
    """One line of the vehicle file: a value and where it comes from."""

    name: str
    value: float
    unit: str
    label: str
    source: str = ""
    note: str = ""


class Vehicle:
    """The rocket's fixed properties. ``vehicle.height`` and so on read the file's values."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else DEFAULT_VEHICLE
        self.entries = _read(self.path)
        for name, entry in self.entries.items():
            setattr(self, name, entry.value)

        # The file uses the units people quote. Physics uses SI units.
        self.radius = self.diameter / 2
        self.max_thrust = self.engine_thrust * 1000 * GRAVITY  # N per engine
        self.exhaust_speed = self.engine_specific_impulse * GRAVITY  # m/s
        self.dry_mass_kg = self.dry_mass * 1000
        self.landing_propellant_kg = self.landing_propellant * 1000
        self.roll_torque = self.roll_thruster_torque * 1000  # N m

        # Mass, centre of mass and inertia are all simple functions of the fuel on board:
        #   mass            = m0 + fuel
        #   first moment    = m1 + fuel * f1      (mass times height)
        #   second moment   = m2 + fuel * f2      (mass times height squared)
        # The file gives the centre of mass and inertia with the landing propellant on board,
        # so we subtract that propellant to find the dry ship's own m1 and m2.
        ox = self.oxygen_share_of_propellant
        self.fuel_first_moment = ox * self.oxygen_tank_height + (1 - ox) * self.methane_tank_height
        self.fuel_second_moment = (
            ox * self.oxygen_tank_height**2 + (1 - ox) * self.methane_tank_height**2
        )
        full = self.dry_mass_kg + self.landing_propellant_kg
        com = (1 - self.centre_of_mass_from_nose) * self.height
        self.dry_first_moment = full * com - self.landing_propellant_kg * self.fuel_first_moment
        self.dry_second_moment = (
            self.pitch_inertia
            + full * com**2
            - self.landing_propellant_kg * self.fuel_second_moment
        )
        dry_com = self.dry_first_moment / self.dry_mass_kg
        dry_inertia = self.dry_second_moment - self.dry_mass_kg * dry_com**2
        if not 0 < dry_com < self.height or dry_inertia <= 0:
            raise ValueError(
                f"{self.path.name}: with these masses the empty ship would have its centre of "
                f"mass at {dry_com:.1f} m and a pitch inertia of {dry_inertia:.2e} kg m^2, which "
                "is impossible. Check dry_mass, landing_propellant, centre_of_mass_from_nose, "
                "pitch_inertia and the tank heights."
            )

    def mass_properties(self, fuel):
        """Mass (kg), centre-of-mass height above the bottom (m) and pitch inertia (kg m^2)."""
        mass = self.dry_mass_kg + fuel
        com = (self.dry_first_moment + fuel * self.fuel_first_moment) / mass
        inertia = self.dry_second_moment + fuel * self.fuel_second_moment - mass * com**2
        return mass, com, inertia


def _read(path: Path) -> dict[str, Entry]:
    if not path.exists():
        raise FileNotFoundError(f"Vehicle file not found: {path}")
    with open(path, encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    expected = set(raw) if path == DEFAULT_VEHICLE else set(_read(DEFAULT_VEHICLE))
    if missing := expected - set(raw):
        raise ValueError(f"{path.name} is missing: {', '.join(sorted(missing))}")
    if unknown := set(raw) - expected:
        raise ValueError(f"{path.name} has entries we don't know: {', '.join(sorted(unknown))}")
    entries = {}
    for name, item in raw.items():
        if item.get("label") not in LABELS:
            raise ValueError(f"{path.name}: label of {name} must be one of {', '.join(LABELS)}")
        entries[name] = Entry(
            name=name,
            value=float(item["value"]),
            unit=str(item["unit"]),
            label=item["label"],
            source=item.get("source", ""),
            note=" ".join(str(item.get("note", "")).split()),
        )
    return entries
