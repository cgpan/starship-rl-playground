"""Starting, ending, judging and rewarding flights."""

import math

import pytest
import torch

from starship_rl import LandingEnv
from starship_rl.envs import all_challenges, get_challenge
from starship_rl.envs.rewards import trouble
from starship_rl.envs.view import FLEW_AWAY, FLYING, HIT_HARD, LANDED, MISSED, NO_FUEL, TIPPED
from starship_rl.sim.dynamics import nose_direction


def hover_action(env):
    """The action that makes the engine carry exactly the ship's weight."""
    mass = env.vehicle.dry_mass_kg + env.state.fuel
    share = mass * 9.80665 / env.vehicle.max_thrust
    lowest = env.vehicle.engine_min_throttle
    actions = torch.zeros(env.num_envs, env.action_dim)
    actions[:, 0] = (share - lowest) / (1 - lowest) * 2 - 1
    return actions


def one_step(falling=1.0, sideways=0.0, tilt=0.0, x=0.0, height=0.02, fuel=10_000.0, time=0.0):
    """Start one rocket in this condition, just above the pad by default, and fly 0.1 s."""
    env = LandingEnv(num_envs=1)
    state, wind = env.sample_starts(1, seed=0)
    lean = math.radians(tilt)
    state.attitude = torch.tensor([[math.cos(lean / 2), 0.0, math.sin(lean / 2), 0.0]])
    state.fuel = torch.tensor([fuel])
    state.spin = torch.zeros(1, 3)
    state.velocity = torch.tensor([[sideways, 0.0, -falling]])
    _, middle, _ = env.vehicle.mass_properties(state.fuel)
    edge = env.vehicle.radius * math.sin(lean)  # the lower edge of a tilted ship
    bottom = torch.tensor([[x, 0.0, height + edge]])
    state.position = bottom + nose_direction(state.attitude) * middle[:, None]
    env.reset((state, wind))
    env.time = env.time + time
    _, reward, done, info = env.step(hover_action(env))
    return info["final"], reward.item(), done.item()


@pytest.mark.parametrize(
    "condition, expected",
    [
        ({}, LANDED),
        ({"falling": 1.9, "sideways": 0.8, "tilt": 4, "x": 9}, LANDED),
        ({"falling": 2.5}, HIT_HARD),
        ({"sideways": 1.5}, TIPPED),
        ({"tilt": 7}, TIPPED),
        ({"x": 12}, MISSED),
        ({"falling": 9, "x": 12}, HIT_HARD),  # the limit it broke by the most
        ({"falling": 3, "fuel": 0}, NO_FUEL),
    ],
)
def test_touchdowns_are_judged_by_the_limits(condition, expected):
    final, _, done = one_step(**condition)
    assert final.touched.item() and done
    assert final.outcome.item() == expected
    assert final.landed.item() == (expected == LANDED)
    assert final.crashed.item() == (expected != LANDED)


@pytest.mark.parametrize(
    "condition, expected",
    [
        ({"height": 50}, FLYING),
        ({"height": 50, "x": 101}, FLEW_AWAY),
        ({"height": 301}, FLEW_AWAY),
        ({"height": 50, "tilt": 65}, TIPPED),
        ({"height": 50, "time": 60}, NO_FUEL),
    ],
)
def test_flights_end_when_they_leave_the_area(condition, expected):
    final, _, done = one_step(**condition)
    assert not final.touched.item()
    assert final.outcome.item() == expected
    assert done == (expected != FLYING)


def test_touchdown_is_judged_at_the_moment_of_contact():
    # Falling at 8 m/s, the ship would be 0.7 m underground at the end of the step.
    final, _, _ = one_step(falling=8.0, height=0.1)
    assert final.height.item() == pytest.approx(0, abs=0.01)


def test_finished_rockets_start_again_while_the_others_carry_on():
    env = LandingEnv(num_envs=64, seed=1)
    actions = torch.full((64, env.action_dim), -1.0)
    ended = torch.zeros(64, dtype=torch.bool)
    for _ in range(300):
        before = env.view
        obs, _, done, info = env.step(actions)
        ended |= done
        assert (env.view.time[done] == 0).all()
        assert (env.view.height[done] >= 100).all()
        going = ~done
        assert torch.allclose(env.view.time[going], before.time[going] + 0.1)
        assert torch.equal(env.view.position[going], info["final"].position[going])
        assert torch.equal(obs, env.observe(env.view))
    assert ended.all()


def test_the_same_seed_gives_the_same_flights():
    def fly(seed):
        env = LandingEnv(num_envs=16, seed=seed, wind=5)
        actions = torch.zeros(16, env.action_dim)
        return torch.stack([env.step(actions)[0] for _ in range(120)])

    assert torch.equal(fly(7), fly(7))
    assert not torch.equal(fly(7), fly(8))


def test_a_crowd_does_not_change_a_flight():
    many = LandingEnv(num_envs=256, seed=3, wind=6)
    starts = many.sample_starts(256, seed=11, wind=6)
    one = LandingEnv(num_envs=1, seed=3)
    many.wind = 0.0  # gusts are drawn per rocket, so compare without them
    many.reset(starts)
    one.reset((starts[0].rows(slice(100, 101)), starts[1][100:101]))
    for step in range(60):
        action = torch.tensor([[math.sin(step / 5), 0.1, -0.1]])
        many.step(action.expand(256, -1))
        one.step(action)
        assert torch.allclose(many.view.position[100], one.view.position[0], atol=1e-4)
        assert torch.allclose(many.view.nose[100], one.view.nose[0], atol=1e-5)


def flying(challenge, num_envs=1, **options):
    """An environment, and a dictionary that looks up its readings by name."""
    env = LandingEnv(challenge=challenge, num_envs=num_envs, **options)

    def readings():
        obs = env.observe(env.view)
        return {n: obs[:, i] * env.challenge.senses[n] for i, n in enumerate(env.senses)}

    return env, readings


def act(env, **controls):
    """One step with these controls, and the others in the middle."""
    actions = torch.zeros(env.num_envs, env.action_dim)
    for name, value in controls.items():
        actions[:, env.controls.index(name)] = value
    return env.step(actions)


@pytest.mark.parametrize("number", all_challenges())
def test_starts_stay_inside_the_ranges_of_the_challenge(number):
    env = LandingEnv(challenge=number, num_envs=1)
    start = env.challenge.start
    state, wind = env.sample_starts(20_000, seed=0, wind=9)
    view = env._look(state, torch.zeros(20_000))
    expected = [
        (view.height, start["height"]),
        (view.falling_speed, start["falling_speed"]),
        (view.fuel, start["fuel"]),
        (view.spin, (0, start["spin"])),
        (wind.norm(dim=1), (0, 9)),
    ]
    if number <= 2:
        expected += [
            (view.distance, (0, start["sideways_offset"])),
            (view.tilt, (0, start["tilt"])),
        ]
    else:  # lying on the belly, with the pad ahead of the nose
        now, off = env._readings(view), start["sideways_offset"]
        heading = torch.rad2deg(torch.atan2(view.nose[:, 1], view.nose[:, 0]))
        expected += [
            (view.tilt, (90 - start["tilt"], 90 + start["tilt"])),
            (heading, start["heading"]),
            (now["pad_ahead"], (start["pad_ahead"][0] - off, start["pad_ahead"][1] + off)),
            (now["pad_left"], (-off, off)),
        ]
        assert (view.belly[:, 2] < -0.98).all() and not view.lit.any()
    for values, (low, high) in expected:
        margin = 0.05 * (high - low)  # a spinning ship's bottom moves a little by itself
        assert values.min() >= low - margin and values.max() <= high + margin
        assert values.min() < low + 2 * margin and values.max() > high - 2 * margin  # they fill it


def test_challenges_with_the_same_readings_can_follow_each_other():
    """So that --start-from works from Challenge 1 to 2, and from 3 to 4."""
    for first, second in ((1, 2), (3, 4)):
        a, b = get_challenge(first), get_challenge(second)
        assert a.senses == b.senses and a.controls == b.controls


def test_observations_follow_the_challenge_file():
    env = LandingEnv(num_envs=32, seed=2)
    obs = env.reset()
    assert obs.shape == (32, env.obs_dim) and len(env.senses) == env.obs_dim
    column = {name: obs[:, i] * env.challenge.senses[name] for i, name in enumerate(env.senses)}
    assert torch.allclose(column["height"], env.view.height)
    assert torch.allclose(column["speed_up"], -env.view.falling_speed)
    assert torch.allclose(column["fuel"], env.view.fuel)
    lean = torch.stack((column["lean_x"], column["lean_y"])).norm(dim=0)
    assert torch.allclose(torch.rad2deg(torch.asin(lean)), env.view.tilt, atol=1e-3)


def test_steering_tips_the_nose_the_way_it_says():
    env = LandingEnv(num_envs=1)
    env.reset()
    env.state.spin = torch.zeros(1, 3)
    before = env.view.nose[0].clone()
    for _ in range(8):
        env.step(torch.tensor([[0.0, 1.0, 0.0]]))  # steer_x
    assert env.view.nose[0, 0] > before[0] + 0.01
    assert abs(env.view.nose[0, 1] - before[1]) < 0.01


def test_on_board_readings_do_not_depend_on_the_compass():
    env, readings = flying(3, num_envs=200, seed=5)
    now = readings()
    assert torch.allclose(now["height"], env.view.height)
    # "Ahead" is where the nose points, and east-north makes the same length as ahead-left.
    pad = torch.stack((now["pad_ahead"], now["pad_left"]))
    assert torch.allclose(pad.norm(dim=0), env.view.distance, rtol=1e-3)
    speed = torch.stack((now["speed_ahead"], now["speed_left"]))
    assert torch.allclose(speed.norm(dim=0), env.view.sideways_speed, atol=1e-3)
    assert (now["nose_ahead"] > 0.98).all() and now["nose_left"].abs().max() < 1e-5

    # Fly at the pad: whatever the heading, it comes closer straight ahead.
    ahead = env.view.nose[:, :2] / env.view.nose[:, :2].norm(dim=1, keepdim=True)
    env.view.position[:, :2] += 7 * ahead
    assert torch.allclose(readings()["pad_ahead"], now["pad_ahead"] - 7, atol=1e-3)


@pytest.mark.parametrize(
    "control, reading",
    [
        ({"steer_pitch": 1}, "pitch_rate"),
        ({"steer_yaw": 1}, "yaw_rate"),
        ({"flaps_front": 1, "flaps_back": -1}, "pitch_rate"),
    ],
)
def test_on_board_controls_turn_the_ship_the_way_they_say(control, reading):
    rates = []
    for sign in (1, 0, -1):
        env, readings = flying(3, seed=8)
        for _ in range(8):
            act(env, engines=0.33, **{name: sign * value for name, value in control.items()})
        rates.append(readings()[reading].item())
    more, neutral, less = rates
    assert more > neutral + 0.02 and less < neutral - 0.02


def test_engines_are_lit_one_by_one_only_once_and_not_by_a_blip():
    env, readings = flying(3)
    act(env, engines=1)
    act(env, engines=-1)
    assert not env.view.lit.any()
    seen = [(0, 3)]
    for request in [1] * 20 + [0.33] * 15 + [-0.33] * 15 + [0.33] * 15 + [-1] * 15 + [1] * 15:
        act(env, engines=request, throttle=-1)
        now = readings()
        burning_and_left = int(now["engines"].round()), int(now["engines_left"].round())
        if burning_and_left != seen[-1]:
            seen.append(burning_and_left)
    # All three were lit at first, so asking for a second one again later does nothing.
    assert seen == [(0, 3), (1, 2), (2, 1), (3, 0), (2, 0), (1, 0), (0, 0)]
    # Between 40% and full thrust each, and dying out once they are off.
    assert env.view.throttle.max() < 0.4 and env.view.throttle.min() >= 0


def test_the_flaps_can_lift_the_nose_without_any_engine():
    env, readings = flying(3, num_envs=50, seed=1)
    fuel = env.view.fuel.clone()
    for _ in range(30):
        act(env, engines=-1, flaps_front=1, flaps_back=-1)
    assert (readings()["nose_up"] > 0.4).all()
    assert torch.equal(env.view.fuel, fuel)


def stay_flat(env, now, engines):
    """One step on which the flaps keep the ship lying flat."""
    too_high = 3 * now["nose_up"] + 4 * now["pitch_rate"]
    act(env, engines=engines, flaps_front=-0.2 - too_high, flaps_back=0.4 + too_high)


def test_the_air_brakes_a_ship_that_comes_in_fast():
    env, readings = flying(4, num_envs=50, seed=1)
    assert (env.view.falling_speed > 195).all()
    for _ in range(120):
        stay_flat(env, readings(), engines=-1)
    assert (env.view.falling_speed < 135).all() and (env.view.height > 1500).all()
    assert (readings()["nose_up"].abs() < 0.2).all()
    assert not env.view.lit.any()


def test_high_up_the_engines_cannot_be_lit():
    env, readings = flying(4, num_envs=50, seed=1)
    lit_at = torch.zeros(50)
    for _ in range(400):
        before = env.view.height
        stay_flat(env, readings(), engines=1)
        lit_at = torch.where((lit_at == 0) & env.view.lit.any(1), before, lit_at)
        if (lit_at > 0).all():
            break
    assert lit_at.max() <= 1200 and lit_at.min() > 1180  # as soon as they may


def test_high_up_the_belly_has_to_face_the_air():
    env, _ = flying(4, num_envs=50, seed=1)
    for _ in range(60):
        nose_up = env.view.nose[:, 2]
        _, _, done, info = act(env, flaps_front=1, flaps_back=-1)  # lift the nose
        assert not (done & (nose_up < 0.6)).any()  # sin(45 degrees) is 0.71
        if done.any():
            break
    assert (info["final"].outcome[done] == TIPPED).all()
    assert (info["final"].tilt[done] < 45).all() and (info["final"].height[done] > 1500).all()


def test_lying_flat_is_right_up_high_and_wrong_down_low():
    env, _ = flying(3)
    tilts = {}
    for height in (1000, 800, 300):
        env.view.position[:, 2] = height
        with_tilt = trouble(env.view)
        env.view.nose[:], keep = torch.tensor([0.0, 0.0, 1.0]), env.view.nose.clone()
        tilts[height] = (trouble(env.view) - with_tilt).item()
        env.view.nose[:] = keep
    assert tilts[1000] > 7 and tilts[300] < -7 and abs(tilts[800]) < 1.5


@pytest.mark.parametrize("number", all_challenges())
def test_default_reward_adds_up_to_the_progress_made(number):
    env = LandingEnv(challenge=number, num_envs=8, seed=4)
    first = trouble(env.view)
    total, open_flight = torch.zeros(8), torch.ones(8, dtype=torch.bool)
    for _ in range(1300):
        if not open_flight.any():
            break
        _, reward, done, info = env.step(torch.zeros(8, env.action_dim))
        total += reward * open_flight
        just_ended = done & open_flight
        if just_ended.any():
            expected = first - trouble(info["final"]) - 5.0  # none of these flights lands
            assert torch.allclose(total[just_ended], expected[just_ended], atol=1e-3)
        open_flight &= ~done
    assert not open_flight.any()


def test_actions_are_clipped_and_checked():
    a, b = LandingEnv(num_envs=2, seed=0), LandingEnv(num_envs=2, seed=0)
    assert torch.equal(a.step(torch.full((2, 3), 50.0))[0], b.step(torch.ones(2, 3))[0])
    with pytest.raises(ValueError, match="throttle, steer_x, steer_y"):
        a.step(torch.zeros(2, 5))


def test_unknown_challenges_are_explained():
    with pytest.raises(ValueError, match="no challenge 9"):
        get_challenge(9)
