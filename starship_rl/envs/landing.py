"""The landing task: many rockets, each flying its own attempt again and again."""

from __future__ import annotations

import math
import random
from collections.abc import Callable

import torch
from torch import Tensor

from ..sim import Commands, RocketState, StarshipDynamics, Vehicle
from ..sim.dynamics import belly_direction, nose_direction, rotate
from .challenge import Challenge, get_challenge
from .rewards import default_reward
from .view import FLEW_AWAY, FLYING, HIT_HARD, LANDED, MISSED, NO_FUEL, TIPPED, View

DECISION_TIME = 0.1  # s between decisions, so the agent acts 10 times per second
SWITCH_TIME = 0.5  # s, how long the agent has to ask for another engine before it is lit
GUST_SHARE = 0.2  # typical gust, as a share of the steady wind
GUST_TIME = 2.0  # s, how long a gust lasts


class LandingEnv:
    """``num_envs`` rockets that restart by themselves whenever a flight ends.

    >>> env = LandingEnv(challenge=1, num_envs=256)
    >>> obs = env.reset()                                # [256, env.obs_dim]
    >>> obs, reward, done, info = env.step(actions)      # actions: [256, env.action_dim], -1 to 1

    When ``done`` is True, the returned ``obs`` already belongs to the next flight.
    """

    def __init__(
        self,
        challenge: int | Challenge = 1,
        num_envs: int = 256,
        device: torch.device | str = "cpu",
        seed: int = 0,
        wind: float = 0.0,
        reward: Callable[[View], Tensor] | None = None,
        vehicle: Vehicle | None = None,
    ):
        self.challenge = challenge if isinstance(challenge, Challenge) else get_challenge(challenge)
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.wind = float(wind)
        self.reward_function = reward or default_reward
        self.vehicle = vehicle or Vehicle()
        self.dynamics = StarshipDynamics(
            self.vehicle,
            self.device,
            step_time=DECISION_TIME,
            engines_on_centreline=self.challenge.engines_on_centreline,
        )
        self.controls = list(self.challenge.controls)
        self.senses = list(self.challenge.senses)
        self.action_dim = len(self.controls)
        self.obs_dim = len(self.senses)
        scales = [float(s) for s in self.challenge.senses.values()]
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
        start = self.challenge.start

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
        if lying := "pad_ahead" in start:
            heading, nose_up = torch.deg2rad(uniform(*start["heading"])), lean[:, 0]
            attitude = _lying(heading, nose_up)
        else:
            attitude = _leaning(lean)
        spin = torch.deg2rad(in_circle(start["spin"]))
        # Lying down, the flaps can only stop the nose from going up or down.
        spin = torch.stack((zeros if lying else spin[:, 0], spin[:, 1], zeros), dim=1)

        offset, height = in_circle(start["sideways_offset"]), uniform(*start["height"])
        if lying:
            ahead = torch.stack((heading.cos(), heading.sin()), dim=1)
            offset = offset - ahead * uniform(*start["pad_ahead"])[:, None]
        bottom = torch.cat((offset, height[:, None]), dim=1)
        sideways = in_circle(start["sideways_speed"])
        velocity = torch.cat((sideways, -uniform(*start["falling_speed"])[:, None]), dim=1)
        mass, com_height, _ = self.vehicle.mass_properties(fuel)

        thrust, flaps = torch.zeros(count, 3), torch.zeros(count, 4)
        if lying:  # with the engines off
            front, back = start["flaps"]
            flaps[:] = torch.tensor([front, front, back, back])
        else:  # with one engine already carrying the ship's weight, as if mid-burn
            hover = mass * 9.80665 / self.vehicle.max_thrust
            thrust[:, 0] = hover.clamp(self.vehicle.engine_min_throttle, 1)

        state = RocketState(
            position=bottom + nose_direction(attitude) * com_height[:, None],
            velocity=velocity,
            attitude=attitude,
            spin=spin,
            fuel=fuel,
            thrust=thrust,
            gimbal=torch.zeros(count, 3, 2),
            flaps=flaps,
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
        self.lit = self.state.thrust > 0  # which engines have been told to burn
        self.spent = torch.zeros_like(self.lit)  # which engines have gone out again
        self.asked = self.lit.sum(1).float()  # how many the agent asks for, averaged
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
        after = self._look(state, time, self.lit, self.spent)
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
        self.lit, self.spent = self.view.lit, self.view.spent
        self.asked = torch.where(done, self.lit.sum(1).float(), self.asked)
        return self.observe(self.view), reward, done, info

    def _commands(self, actions: Tensor) -> Commands:
        """Turn the agent's numbers (-1 to 1) into engine, flap and thruster commands."""
        if actions.shape != (self.num_envs, self.action_dim):
            raise ValueError(
                f"act() returned actions of shape {tuple(actions.shape)}, but this challenge needs "
                f"({self.num_envs}, {self.action_dim}): one row per rocket and one column each "
                f"for {', '.join(self.controls)}."
            )
        actions = actions.to(self.device, torch.float32).clamp(-1, 1)
        column = {name: actions[:, i] for i, name in enumerate(self.controls)}
        zeros = torch.zeros(self.num_envs, device=self.device)

        # An engine that burns gives at least 40% of its full thrust.
        lowest = self.vehicle.engine_min_throttle
        share = lowest + (1 - lowest) * (column["throttle"] + 1) / 2
        # Tipping the nose one way means pushing the tail the other way.
        if "engines" in column:
            self._switch_engines(1.5 * (column["engines"] + 1))
            tail = torch.stack((column["steer_pitch"], -column["steer_yaw"]), dim=1)
            front, back = (column["flaps_front"] + 1) / 2, (column["flaps_back"] + 1) / 2
            flaps = torch.stack((front, front, back, back), dim=1)
        else:  # one engine that never goes out, and no flaps
            tail = torch.stack((-column["steer_x"], -column["steer_y"]), dim=1)
            flaps = zeros[:, None].expand(-1, 4)
        gimbal = (tail * self.dynamics.gimbal_limit)[:, None].expand(-1, 3, -1)
        return Commands(self.lit * share[:, None], gimbal, flaps, zeros)

    def _switch_engines(self, wanted: Tensor) -> None:
        """Light engines or put them out, if the agent asks for ``wanted`` of them (0 to 3).

        Engines are not switched for a moment's whim: what counts is the average request over the
        last half second or so. The number changes once that is clearly closer to another one.
        Each engine burns only once per flight, so that agents cannot flicker them on and off.
        """
        self.asked = self.asked + (wanted - self.asked) * DECISION_TIME / SWITCH_TIME
        now = self.lit.sum(1)
        count = torch.where((self.asked - now).abs() > 0.6, self.asked.round(), now)
        if glide := self.challenge.glide:
            count = count * (self.view.height <= glide["engines_below"])
        usable = ~self.spent
        lit = usable & (usable.float().cumsum(1) <= count[:, None])
        self.spent = self.spent | (self.lit & ~lit)
        self.lit = lit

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

    def _look(
        self,
        state: RocketState,
        time: Tensor,
        lit: Tensor | None = None,
        spent: Tensor | None = None,
    ) -> View:
        """Read off a view from the physics state."""
        position, velocity = self.dynamics.bottom(state)
        lit = state.thrust > 0 if lit is None else lit
        nose = nose_direction(state.attitude)
        return View(
            position=position,
            velocity=velocity,
            nose=nose,
            nose_rate=torch.linalg.cross(rotate(state.attitude, state.spin), nose),
            belly=belly_direction(state.attitude),
            fuel=state.fuel / 1000,
            throttle=state.thrust,
            lit=lit,
            spent=torch.zeros_like(lit) if spent is None else spent,
            steering=-state.gimbal[:, 0] / self.dynamics.gimbal_limit,
            flaps=state.flaps,
            time=time,
            outcome=torch.zeros_like(time, dtype=torch.long),
            touched=torch.zeros_like(time, dtype=torch.bool),
            challenge=self.challenge,
        )

    def _judge(self, before: View, after: View, state: RocketState) -> tuple[View, RocketState]:
        """Decide which flights just ended, and how."""
        limits, flight = self.challenge.landing_limits, self.challenge.flight_limits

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
        if glide := self.challenge.glide:
            tipped = (after.tilt - 90).abs() > glide["tilt"]
            high = after.height > glide["belly_down_above"]
            outcome = torch.where(tipped & high, TIPPED, outcome)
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
        after.belly = blend(before.belly, after.belly)
        after.belly = after.belly / after.belly.norm(dim=1, keepdim=True)
        state.position = state.position + shift
        return after, state

    def observe(self, view: View) -> Tensor:
        """[N, obs_dim] readings, in the order of ``env.senses`` and divided by their scales."""
        readings = self._readings(view)
        return torch.stack([readings[name] for name in self.senses], dim=1) / self._scales

    def _readings(self, view: View) -> dict[str, Tensor]:
        return self._from_outside(view) if "x" in self.senses else self._from_on_board(view)

    @staticmethod
    def _from_outside(view: View) -> dict[str, Tensor]:
        """What the ship looks like from outside, with east and north as the directions."""
        return {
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

    @staticmethod
    def _from_on_board(view: View) -> dict[str, Tensor]:
        """What the crew would see. *Ahead* is where the nose points while the ship lies flat.

        The ship turns upright around the line from its left to its right side, so that line stays
        level, and ahead and left keep their meaning during the whole flight.
        """
        left = torch.linalg.cross(view.nose, view.belly)
        across = left[:, :2] / left[:, :2].norm(dim=1, keepdim=True).clamp(min=1e-6)
        along = torch.stack((across[:, 1], -across[:, 0]), dim=1)
        return {
            "pad_ahead": -(view.position[:, :2] * along).sum(1),
            "pad_left": -(view.position[:, :2] * across).sum(1),
            "height": view.position[:, 2],
            "speed_ahead": (view.velocity[:, :2] * along).sum(1),
            "speed_left": (view.velocity[:, :2] * across).sum(1),
            "speed_up": view.velocity[:, 2],
            "nose_ahead": (view.nose[:, :2] * along).sum(1),
            "nose_left": (view.nose[:, :2] * across).sum(1),
            "nose_up": view.nose[:, 2],
            "pitch_rate": -(view.nose_rate * view.belly).sum(1),
            "yaw_rate": (view.nose_rate * left).sum(1),
            "fuel": view.fuel,
            "engines": view.lit.sum(1).float(),
            "engines_left": (~view.lit & ~view.spent).sum(1).float(),
            "thrust": view.throttle.sum(1),
            "steer_pitch": -view.steering[:, 0],
            "steer_yaw": view.steering[:, 1],
            "flaps_front": view.flaps[:, 0],
            "flaps_back": view.flaps[:, 2],
        }


def _leaning(lean: Tensor) -> Tensor:
    """Attitudes of upright ships with the nose tipped by ``lean`` ([N, 2] rad, east and north)."""
    half = lean / 2
    attitude = torch.stack(
        (torch.ones(len(lean)), -half[:, 1], half[:, 0], torch.zeros(len(lean))), dim=1
    )
    return attitude / attitude.norm(dim=1, keepdim=True)


def _lying(heading: Tensor, nose_up: Tensor) -> Tensor:
    """Attitudes of ships lying belly down, with the nose this far above the horizon (rad)."""
    turn, tip = heading / 2, (math.pi / 2 - nose_up) / 2
    return torch.stack(
        (turn.cos() * tip.cos(), -turn.sin() * tip.sin(),
         turn.cos() * tip.sin(), turn.sin() * tip.cos()), dim=1,
    )  # fmt: skip
