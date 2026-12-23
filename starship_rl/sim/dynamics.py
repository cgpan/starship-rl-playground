"""The physics: many Starships flying at once, each a rigid body with engines, flaps and fuel.

Axes
    World: x east, y north, z up, in metres.
    Body:  z along the ship towards the nose, x towards the belly (the heat-shield side).
    Attitude is a quaternion (w, x, y, z) that turns body directions into world directions.

Every tensor has one row per rocket, so one call moves the whole fleet. There are no loops over
rockets, which is why 1,000 rockets cost little more than one on a GPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import torch
from torch import Tensor

from .vehicle import AIR_DENSITY, AIR_SCALE_HEIGHT, GRAVITY, Vehicle


class _Rows:
    """Helpers shared by dataclasses whose fields all have one row per rocket."""

    def clone(self):
        return type(self)(**{f.name: getattr(self, f.name).clone() for f in fields(self)})

    def to(self, device):
        return type(self)(**{f.name: getattr(self, f.name).to(device) for f in fields(self)})

    def rows(self, index):
        """The rockets picked out by ``index`` (a slice or an index tensor)."""
        return type(self)(**{f.name: getattr(self, f.name)[index] for f in fields(self)})

    def where(self, mask: Tensor, other):
        """This state where ``mask`` is True, ``other`` elsewhere."""
        picked = {}
        for f in fields(self):
            a, b = getattr(self, f.name), getattr(other, f.name)
            picked[f.name] = torch.where(mask.reshape(-1, *[1] * (a.dim() - 1)), a, b)
        return type(self)(**picked)


@dataclass
class RocketState(_Rows):
    """Everything that changes during a flight."""

    position: Tensor  # [N, 3] centre of mass, m
    velocity: Tensor  # [N, 3] m/s
    attitude: Tensor  # [N, 4] quaternion, body to world
    spin: Tensor  # [N, 3] rad/s, in body axes
    fuel: Tensor  # [N] kg
    thrust: Tensor  # [N, 3] each engine's thrust now, as a fraction of full thrust
    gimbal: Tensor  # [N, 3, 2] each engine's swivel now, rad, pushing the tail along x and y
    flaps: Tensor  # [N, 4] 0 folded to 1 open: forward left, forward right, aft left, aft right


@dataclass
class Commands(_Rows):
    """What the flight computer asks for. The hardware takes a moment to follow."""

    throttle: Tensor  # [N, 3] 0 is off, otherwise between the engine's minimum and 1
    gimbal: Tensor  # [N, 3, 2] rad
    flaps: Tensor  # [N, 4] 0 to 1
    roll: Tensor  # [N] -1 to 1, share of the roll thrusters' torque


class StarshipDynamics:
    """Moves a batch of rockets forward in time."""

    def __init__(
        self,
        vehicle: Vehicle,
        device: torch.device | str = "cpu",
        step_time: float = 0.1,
        substeps: int = 2,
        engines_on_centreline: bool = False,
    ):
        self.vehicle = v = vehicle
        self.device = torch.device(device)
        self.step_time = step_time
        self.substeps = substeps
        self.dt = step_time / substeps

        def constant(values):
            return torch.tensor(values, dtype=torch.float32, device=self.device)

        ring = 0.0 if engines_on_centreline else v.engine_ring_radius
        angles = [math.radians(a) for a in (90, 210, 330)]
        self.engine_positions = constant(
            [[ring * math.cos(a), ring * math.sin(a), v.engine_pivot_height] for a in angles]
        )
        side, up, down = v.flap_side_offset, v.forward_flap_height, v.aft_flap_height
        self.flap_positions = constant(
            [[0, side, up], [0, -side, up], [0, side, down], [0, -side, down]]
        )
        self.flap_areas = constant([v.forward_flap_area] * 2 + [v.aft_flap_area] * 2)

        self.gravity = constant([0.0, 0.0, -GRAVITY])
        self.gimbal_limit = math.radians(v.engine_gimbal_limit)
        self.gimbal_step = math.radians(v.engine_gimbal_rate) * self.dt
        self.flap_step = v.flap_rate * self.dt
        # Share of the gap to a new throttle command closed by the end of a time step, and the
        # average share closed during it.
        lag = self.dt / v.engine_response_time
        self.engine_blend = 1 - math.exp(-lag)
        self.engine_blend_mean = 1 - self.engine_blend / lag
        self.full_flow = v.max_thrust / v.exhaust_speed  # kg/s of propellant per engine
        self.side_pressure_centre = (1 - v.side_pressure_centre_from_nose) * v.height

        # Drag = 1/2 * air density * coefficient * area * speed^2. These are the constant parts.
        # Crosswise and lengthwise flow meet very different areas, so they get their own.
        cross = v.side_drag_coefficient * v.side_area
        end = v.end_drag_coefficient * math.pi * v.radius**2
        self.body_drag = constant([cross, cross, end]) / 2
        # A turning ship also meets air at its ends. Adding that up along its length gives:
        self.spin_drag = v.side_drag_coefficient * v.diameter * v.height**3 / 24
        self.flap_drag = v.flap_drag_coefficient * self.flap_areas / 2

    def step(self, state: RocketState, commands: Commands, wind: Tensor) -> RocketState:
        """Fly ``step_time`` seconds with fixed commands and wind ([N, 3], m/s)."""
        dt = self.dt
        position, velocity = state.position, state.velocity
        attitude, spin = state.attitude, state.spin
        fuel, thrust, gimbal, flaps = state.fuel, state.thrust, state.gimbal, state.flaps

        # Fuel use changes these by about 0.1% per step, so once per step is often enough.
        mass, com_height, pitch_inertia = self.vehicle.mass_properties(fuel)
        roll_inertia = torch.full_like(mass, self.vehicle.roll_inertia)
        inertia = torch.stack((pitch_inertia, pitch_inertia, roll_inertia), dim=1)
        com = torch.stack((torch.zeros_like(com_height),) * 2 + (com_height,), dim=1)
        engine_arms = self.engine_positions - com[:, None]
        flap_arms = self.flap_positions - com[:, None]
        body_arm = self.side_pressure_centre - com_height
        air = AIR_DENSITY * torch.exp(-position[:, 2] / AIR_SCALE_HEIGHT)
        roll_torque = commands.roll.clamp(-1, 1) * self.vehicle.roll_torque

        # Forces swing round with the ship, so work them out for its attitude half-way through each
        # time step. Turning half a step ahead now, and half a step less at the end, does that.
        attitude = turned(attitude, spin * (dt / 2))
        for substep in range(self.substeps):
            # 1. Hardware moves towards its commands. Forces use its average over the time step.
            running = (fuel > 0)[:, None]
            gap = commands.throttle - thrust
            push = (thrust + gap * self.engine_blend_mean) * running
            thrust = (thrust + gap * self.engine_blend) * running
            swivel = (commands.gimbal - gimbal).clamp(-self.gimbal_step, self.gimbal_step)
            aim = gimbal + _mean_travel(swivel, self.gimbal_step)
            gimbal = gimbal + swivel
            unfold = (commands.flaps - flaps).clamp(-self.flap_step, self.flap_step)
            opening = flaps + _mean_travel(unfold, self.flap_step)
            flaps = flaps + unfold
            fuel = (fuel - push.sum(1) * self.full_flow * dt).clamp(min=0)

            # 2. Forces and torques, in body axes.
            engine_force = _directions(aim) * (push * self.vehicle.max_thrust)[:, :, None]
            force = engine_force.sum(1)
            torque = torch.linalg.cross(engine_arms, engine_force).sum(1)

            turn = rotation_matrix(attitude)
            airflow = (turn.mT @ (velocity - wind)[:, :, None])[:, :, 0]
            speed = airflow.norm(dim=1)
            pressure = -air * speed  # drag points against the airflow
            drag = pressure[:, None] * self.body_drag * airflow
            # A turning ship sweeps its flaps through the air, which slows the turn down.
            sweep = spin[:, 1:2] * flap_arms[:, :, 2] - spin[:, 2:] * flap_arms[:, :, 1]
            flap_push = pressure[:, None] * (airflow[:, :1] + sweep) * self.flap_drag * opening
            flap_force = torch.nn.functional.pad(flap_push[:, :, None], (0, 2))  # along belly axis
            force = force + drag + flap_force.sum(1)
            torque = torque + torch.linalg.cross(flap_arms, flap_force).sum(1)
            pitch, yaw, roll = spin.unbind(1)
            torque = torque + torch.stack(
                (
                    -body_arm * drag[:, 1] + pressure * self.spin_drag * pitch,
                    body_arm * drag[:, 0] + pressure * self.spin_drag * yaw,
                    roll_torque,
                ),
                dim=1,
            )

            # 3. Newton and Euler: accelerations, then new speeds, then new position and attitude.
            acceleration = (turn @ force[:, :, None])[:, :, 0] / mass[:, None] + self.gravity
            new_velocity = velocity + acceleration * dt
            position = position + (velocity + new_velocity) * (dt / 2)
            velocity = new_velocity
            # A spinning body also turns itself (the cross products). Going by the spin halfway
            # through the step keeps that accurate.
            middle = spin + (torque - torch.linalg.cross(spin, inertia * spin)) / inertia * (dt / 2)
            new_spin = spin + (torque - torch.linalg.cross(middle, inertia * middle)) / inertia * dt
            spin = new_spin
            last = substep == self.substeps - 1
            attitude = turned(attitude, spin * (dt / 2 if last else dt))

        # Burning fuel slides the centre of mass along the ship. ``position`` and ``velocity``
        # follow that point, so shift them with it. The ship itself does not jump.
        _, new_height, _ = self.vehicle.mass_properties(fuel)
        nose = nose_direction(attitude)
        shift = nose * (new_height - com_height)[:, None]
        spin_world = rotate(attitude, spin)
        position = position + shift
        velocity = velocity + torch.linalg.cross(spin_world, shift)

        return RocketState(position, velocity, attitude, spin, fuel, thrust, gimbal, flaps)

    def bottom(self, state: RocketState) -> tuple[Tensor, Tensor]:
        """Position and velocity of the centre of the ship's bottom, where it touches down."""
        _, com_height, _ = self.vehicle.mass_properties(state.fuel)
        arm = nose_direction(state.attitude) * -com_height[:, None]
        position = state.position + arm
        velocity = state.velocity + torch.linalg.cross(rotate(state.attitude, state.spin), arm)
        return position, velocity


# ------------------------------------------------------------------ Rotation helpers


def rotation_matrix(q: Tensor) -> Tensor:
    """[N, 3, 3] matrices that turn body directions into world directions."""
    w, x, y, z = q.unbind(-1)
    rows = (
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    )  # fmt: skip
    return torch.stack(rows, dim=-1).reshape(*q.shape[:-1], 3, 3)


def nose_direction(q: Tensor) -> Tensor:
    """[N, 3] unit vectors along the ship towards the nose, in world axes."""
    w, x, y, z = q.unbind(-1)
    return torch.stack((2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)), dim=-1)


def belly_direction(q: Tensor) -> Tensor:
    """[N, 3] unit vectors that the heat shield faces, in world axes."""
    w, x, y, z = q.unbind(-1)
    return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), dim=-1)


def rotate(q: Tensor, vector: Tensor) -> Tensor:
    """Turn body-axes vectors into world axes."""
    w, axis = q[..., :1], q[..., 1:]
    twice = 2 * torch.linalg.cross(axis, vector)
    return vector + w * twice + torch.linalg.cross(axis, twice)


def turned(q: Tensor, angle: Tensor) -> Tensor:
    """Attitude after a small extra turn ``angle`` ([N, 3] rad, in body axes)."""
    w, axis = q[..., :1], q[..., 1:]
    half = angle / 2
    new_w = w - (axis * half).sum(-1, keepdim=True)
    new_axis = axis + w * half + torch.linalg.cross(axis, half)
    new = torch.cat((new_w, new_axis), dim=-1)
    return new / new.norm(dim=-1, keepdim=True)


def _mean_travel(move: Tensor, largest: float) -> Tensor:
    """Average distance covered during a time step by a part that moves at a fixed rate, then stops.

    ``largest`` is how far it could go in the whole step.
    """
    return move * (1 - move.abs() / (2 * largest))


def _directions(gimbal: Tensor) -> Tensor:
    """Unit thrust directions in body axes for swivel angles [..., 2]."""
    tangents = torch.tan(gimbal)
    direction = torch.nn.functional.pad(tangents, (0, 1), value=1.0)
    return direction / direction.norm(dim=-1, keepdim=True)
