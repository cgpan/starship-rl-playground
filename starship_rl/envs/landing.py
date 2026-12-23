"""The landing task: many rockets, each flying its own attempt again and again."""

from __future__ import annotations

import math
import random
from collections.abc import Callable

import torch
from torch import Tensor

from ..sim import Commands, RocketState, StarshipDynamics, Vehicle
from ..sim.dynamics import nose_direction, rotate
from .level import Level, get_level
from .rewards import default_reward
from .view import FLEW_AWAY, FLYING, HIT_HARD, LANDED, MISSED, NO_FUEL, TIPPED, View

DECISION_TIME = 0.1  # s between decisions, so the agent acts 10 times per second
GUST_SHARE = 0.2  # typical gust, as a share of the steady wind
GUST_TIME = 2.0  # s, how long a gust lasts


class LandingEnv:
    """``num_envs`` rockets that restart by themselves whenever a flight ends.

    >>> env = LandingEnv(level=1, num_envs=256)
    >>> obs = env.reset()                                # [256, env.obs_dim]
    >>> obs, reward, done, info = env.step(actions)      # actions: [256, env.action_dim], -1 to 1

    When ``done`` is True, the returned ``obs`` already belongs to the next flight.
    """

    def __init__(
        self,
        level: int | Level = 1,
        num_envs: int = 256,
        device: torch.device | str = "cpu",
        seed: int = 0,
        wind: float = 0.0,
        reward: Callable[[View], Tensor] | None = None,
        vehicle: Vehicle | None = None,
    ):
        self.level = level if isinstance(level, Level) else get_level(level)
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.wind = float(wind)
        self.reward_function = reward or default_reward
        self.vehicle = vehicle or Vehicle()
        self.dynamics = StarshipDynamics(
            self.vehicle,
            self.device,
            step_time=DECISION_TIME,
            engines_on_centreline=self.level.engines_on_centreline,
        )
        self.controls = list(self.level.controls)
        self.senses = list(self.level.senses)
        self.action_dim = len(self.controls)
        self.obs_dim = len(self.senses)
        scales = [float(s) for s in self.level.senses.values()]
        self._scales = torch.tensor(scales, dtype=torch.float32, device=self.device)
        self._reasons = torch.tensor([HIT_HARD, TIPPED, MISSED], device=self.device)

        self._gust_random = torch.Generator(self.device)
        self.seed(seed)
        self.reset()

    # -------------------------------------------------------------- Starting flights

    def seed(self, seed: int) -> None:
        """Make everything random that follows repeatable: starts, winds and gusts."""
        self._random = random.Random(seed)
        self.gust_seed(seed)
        # Starts are drawn in one large batch up front. Restarting a rocket then only copies a row.
        self._pool_size = max(16384, 4 * self.num_envs)
        self._pool = self.sample_starts(self._pool_size, seed, self.wind)

    def sample_starts(self, count: int, seed: int, wind: float = 0.0) -> tuple[RocketState, Tensor]:
        """Random starting states and winds. The same seed gives the same flights on any device."""
        generator = torch.Generator("cpu").manual_seed(seed)
        start = self.level.start

        def uniform(low, high):
            return low + (high - low) * torch.rand(count, generator=generator)

        def in_circle(radius):
            """[count, 2] points spread evenly over a disc."""
            r = radius * torch.rand(count, generator=generator).sqrt()
            angle = uniform(0, 2 * math.pi)
            return torch.stack((r * angle.cos(), r * angle.sin()), dim=1)

        zeros = torch.zeros(count)
        fuel = uniform(*start["fuel"]) * 1000
        lean = torch.deg2rad(in_circle(start["tilt"]))
        half = lean / 2  # tip the nose towards the direction of ``lean``
        attitude = torch.stack((torch.ones(count), -half[:, 1], half[:, 0], zeros), dim=1)
        attitude = attitude / attitude.norm(dim=1, keepdim=True)
        spin = torch.deg2rad(in_circle(start["spin"]))
        spin = torch.stack((spin[:, 0], spin[:, 1], zeros), dim=1)

        offset, height = in_circle(start["sideways_offset"]), uniform(*start["height"])
        bottom = torch.cat((offset, height[:, None]), dim=1)
        sideways = in_circle(start["sideways_speed"])
        velocity = torch.cat((sideways, -uniform(*start["falling_speed"])[:, None]), dim=1)
        mass, com_height, _ = self.vehicle.mass_properties(fuel)

        # Start with the engine already carrying the ship's weight, as if mid-burn.
        thrust = torch.zeros(count, 3)
        hover = mass * 9.80665 / (self.vehicle.max_thrust * self.level.engines)
        thrust[:, : self.level.engines] = hover.clamp(self.vehicle.engine_min_throttle, 1)[:, None]

        state = RocketState(
            position=bottom + nose_direction(attitude) * com_height[:, None],
            velocity=velocity,
            attitude=attitude,
            spin=spin,
            fuel=fuel,
            thrust=thrust,
            gimbal=torch.zeros(count, 3, 2),
            flaps=torch.zeros(count, 4),
        )
        speed, direction = uniform(0, wind), uniform(0, 2 * math.pi)
        winds = torch.stack((speed * direction.cos(), speed * direction.sin(), zeros), dim=1)
        return state.to(self.device), winds.to(self.device)

    def reset(self, starts: tuple[RocketState, Tensor] | None = None) -> Tensor:
        """Start every rocket afresh, from random starts or from the ones given."""
        if starts is None:
            starts = self._next_starts()
        self.state, self.steady_wind = starts[0].clone(), starts[1].clone()
        self.steady_wind_at_start = starts[1]
        self.gust = torch.zeros_like(self.steady_wind)
        self.time = torch.zeros(self.num_envs, device=self.device)
        self.view = self._look(self.state, self.time)
        return self.observe(self.view)

    def gust_seed(self, seed: int) -> None:
        """Make the gusts that follow repeatable."""
        self._gust_random.manual_seed(seed)

    def _next_starts(self) -> tuple[RocketState, Tensor]:
        first = self._random.randrange(self._pool_size - self.num_envs + 1)
        rows = slice(first, first + self.num_envs)
        return self._pool[0].rows(rows), self._pool[1][rows]

    # -------------------------------------------------------------- Flying

    @torch.no_grad()
    def step(self, actions: Tensor) -> tuple[Tensor, Tensor, Tensor, dict]:
        """Fly 0.1 s. Returns observations, rewards, whether each flight ended, and details."""
        before = self.view
        state = self.dynamics.step(self.state, self._commands(actions), self._wind_now())
        time = self.time + DECISION_TIME
        after = self._look(state, time)
        after, state = self._judge(before, after, state)
        after.previous = before
        reward = self.reward_function(after)
        done = after.outcome != FLYING
        info = {"final": after, "final_state": state}

        starts, winds = self._next_starts()
        self.state = starts.where(done, state)
        self.steady_wind = torch.where(done[:, None], winds, self.steady_wind)
        self.gust = self.gust * (~done)[:, None]
        self.time = time * ~done
        self.view = self._look(starts, torch.zeros_like(time)).where(done, after)
        return self.observe(self.view), reward, done, info

    def _commands(self, actions: Tensor) -> Commands:
        """Turn the agent's numbers (-1 to 1) into engine, flap and thruster commands."""
        if actions.shape != (self.num_envs, self.action_dim):
            raise ValueError(
                f"act() returned actions of shape {tuple(actions.shape)}, but this level needs "
                f"({self.num_envs}, {self.action_dim}): one row per rocket and one column each "
                f"for {', '.join(self.controls)}."
            )
        actions = actions.to(self.device, torch.float32).clamp(-1, 1)
        column = {name: actions[:, i] for i, name in enumerate(self.controls)}
        zeros = torch.zeros(self.num_envs, device=self.device)

        lowest = self.vehicle.engine_min_throttle
        level = lowest + (1 - lowest) * (column["throttle"] + 1) / 2
        throttle = torch.zeros(self.num_envs, 3, device=self.device)
        throttle[:, : self.level.engines] = level[:, None]
        # Tipping the nose one way means pushing the tail the other way.
        steer = torch.stack((column["steer_x"], column["steer_y"]), dim=1)
        gimbal = (-steer * self.dynamics.gimbal_limit)[:, None].expand(-1, 3, -1)
        return Commands(throttle, gimbal, zeros[:, None].expand(-1, 4), zeros)

    def _wind_now(self) -> Tensor:
        """Wind at each rocket's height: steady wind that grows with height, plus gusts."""
        if self.wind == 0:
            return self.steady_wind
        keep = math.exp(-DECISION_TIME / GUST_TIME)
        noise = torch.randn(self.gust.shape, generator=self._gust_random, device=self.device)
        strength = GUST_SHARE * self.steady_wind.norm(dim=1, keepdim=True)
        self.gust = self.gust * keep + noise * strength * math.sqrt(1 - keep**2)
        height = self.state.position[:, 2:].clamp(min=1.0)
        return (self.steady_wind + self.gust) * (height / 10) ** (1 / 7)

    def _look(self, state: RocketState, time: Tensor) -> View:
        """Read off a view from the physics state."""
        position, velocity = self.dynamics.bottom(state)
        nose = nose_direction(state.attitude)
        return View(
            position=position,
            velocity=velocity,
            nose=nose,
            nose_rate=torch.linalg.cross(rotate(state.attitude, state.spin), nose),
            fuel=state.fuel / 1000,
            throttle=state.thrust,
            steering=-state.gimbal[:, 0] / self.dynamics.gimbal_limit,
            flaps=state.flaps,
            time=time,
            outcome=torch.zeros_like(time, dtype=torch.long),
            touched=torch.zeros_like(time, dtype=torch.bool),
        )

    def _judge(self, before: View, after: View, state: RocketState) -> tuple[View, RocketState]:
        """Decide which flights just ended, and how."""
        limits, flight = self.level.landing_limits, self.level.flight_limits

        # The lowest point is the edge of the bottom, or the nose if the ship is upside down.
        gap_before, gap_after = self._ground_gap(before), self._ground_gap(after)
        touched = gap_after <= 0
        # Touchdown happened between two decisions. Go back to the moment of contact.
        share = (gap_before / (gap_before - gap_after).clamp(min=1e-6)).clamp(0, 1)
        share = torch.where(touched, share, torch.ones_like(share))
        after, state = self._rewind(before, after, state, share)

        excess = torch.stack(
            (
                after.falling_speed / limits["falling_speed"],
                torch.maximum(
                    after.sideways_speed / limits["sideways_speed"],
                    torch.maximum(after.tilt / limits["tilt"], after.spin / limits["spin"]),
                ),
                after.distance / limits["distance"],
            ),
            dim=1,
        )
        worst, which = excess.max(dim=1)
        landing = torch.where(worst <= 1, LANDED, self._reasons[which])
        landing = torch.where((worst > 1) & (after.fuel <= 0), NO_FUEL, landing)

        outcome = torch.zeros_like(landing)
        outcome = torch.where(after.time >= flight["time"], NO_FUEL, outcome)
        away = (after.distance > flight["distance"]) | (after.height > flight["height"])
        outcome = torch.where(away, FLEW_AWAY, outcome)
        outcome = torch.where(after.tilt > flight["tilt"], TIPPED, outcome)
        after.outcome = torch.where(touched, landing, outcome)
        after.touched = touched
        return after, state

    def _ground_gap(self, view: View) -> Tensor:
        edge = self.vehicle.radius * view.nose[:, :2].norm(dim=1)
        tip = view.height + self.vehicle.height * view.nose[:, 2]
        return torch.minimum(view.height - edge, tip)

    @staticmethod
    def _rewind(before: View, after: View, state: RocketState, share: Tensor):
        """Blend back to ``share`` of the way from ``before`` to ``after``."""

        def blend(a, b):
            return a + (b - a) * share[:, None]

        shift = (after.position - before.position) * (share - 1)[:, None]
        after.position = after.position + shift
        after.velocity = blend(before.velocity, after.velocity)
        after.nose = blend(before.nose, after.nose)
        after.nose = after.nose / after.nose.norm(dim=1, keepdim=True)
        after.nose_rate = blend(before.nose_rate, after.nose_rate)
        state.position = state.position + shift
        return after, state

    def observe(self, view: View) -> Tensor:
        """[N, obs_dim] readings, in the order of ``env.senses`` and scaled as the level says."""
        readings = {
            "x": view.position[:, 0],
            "y": view.position[:, 1],
            "height": view.position[:, 2],
            "speed_x": view.velocity[:, 0],
            "speed_y": view.velocity[:, 1],
            "speed_up": view.velocity[:, 2],
            "lean_x": view.nose[:, 0],
            "lean_y": view.nose[:, 1],
            "lean_rate_x": view.nose_rate[:, 0],
            "lean_rate_y": view.nose_rate[:, 1],
            "fuel": view.fuel,
            "throttle": view.throttle[:, 0],
            "steer_x": view.steering[:, 0],
            "steer_y": view.steering[:, 1],
        }
        return torch.stack([readings[name] for name in self.senses], dim=1) / self._scales
