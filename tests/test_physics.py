"""The simulator against answers worked out by hand."""

import math

import pytest
import torch

from starship_rl.sim import Commands, RocketState, StarshipDynamics, Vehicle
from starship_rl.sim.dynamics import nose_direction, rotate, rotation_matrix
from starship_rl.sim.vehicle import GRAVITY

VEHICLE = Vehicle()


def make_state(count=1, height=1000.0, speed_up=0.0, fuel=30_000.0, thrust=0.0, spin=(0, 0, 0)):
    zeros = torch.zeros
    attitude = zeros(count, 4)
    attitude[:, 0] = 1
    return RocketState(
        position=torch.tensor([[0.0, 0.0, height]]).repeat(count, 1),
        velocity=torch.tensor([[0.0, 0.0, speed_up]]).repeat(count, 1),
        attitude=attitude,
        spin=torch.tensor([spin], dtype=torch.float32).repeat(count, 1),
        fuel=torch.full((count,), fuel),
        thrust=torch.full((count, 3), thrust),
        gimbal=zeros(count, 3, 2),
        flaps=zeros(count, 4),
    )


def make_commands(count=1, throttle=0.0, steer=0.0, flaps=0.0):
    gimbal = torch.zeros(count, 3, 2)
    gimbal[..., 0] = steer
    return Commands(
        throttle=torch.full((count, 3), throttle),
        gimbal=gimbal,
        flaps=torch.full((count, 4), flaps),
        roll=torch.zeros(count),
    )


def in_vacuum(**options):
    dynamics = StarshipDynamics(VEHICLE, **options)
    dynamics.body_drag = dynamics.body_drag * 0
    dynamics.flap_drag = dynamics.flap_drag * 0
    dynamics.spin_drag = 0.0
    return dynamics


def fly(dynamics, state, commands, seconds, wind=None):
    wind = torch.zeros(len(state.fuel), 3) if wind is None else wind
    for _ in range(round(seconds / dynamics.step_time)):
        state = dynamics.step(state, commands, wind)
    return state


def test_free_fall_matches_the_textbook():
    state = fly(in_vacuum(), make_state(), make_commands(), seconds=5)
    assert state.velocity[0, 2].item() == pytest.approx(-GRAVITY * 5, rel=1e-4)
    assert state.position[0, 2].item() == pytest.approx(1000 - GRAVITY * 25 / 2, rel=1e-4)


def test_thrust_equal_to_weight_hovers():
    mass = VEHICLE.dry_mass_kg + 30_000
    throttle = mass * GRAVITY / (3 * VEHICLE.max_thrust)
    state = make_state(thrust=throttle)
    after = fly(in_vacuum(), state, make_commands(throttle=throttle), seconds=1)
    # The ship gets about 0.3% lighter in that second, so it starts to rise very slightly.
    assert 0 <= after.velocity[0, 2].item() < 0.03


def test_fuel_use_matches_thrust_over_exhaust_speed():
    state = fly(in_vacuum(), make_state(thrust=1.0), make_commands(throttle=1.0), seconds=4)
    expected = 4 * 3 * 250_000 / 327  # seconds x engines x thrust in kgf / specific impulse
    assert 30_000 - state.fuel.item() == pytest.approx(expected, rel=1e-3)


def test_speed_gained_matches_the_rocket_equation():
    state = fly(in_vacuum(), make_state(thrust=1.0), make_commands(throttle=1.0), seconds=8)
    start, end = 150_000, 120_000 + state.fuel.item()
    expected = 327 * GRAVITY * math.log(start / end) - GRAVITY * 8
    assert state.velocity[0, 2].item() == pytest.approx(expected, rel=2e-3)


def test_engines_stop_when_the_fuel_is_gone():
    state = fly(in_vacuum(), make_state(fuel=500, thrust=1.0), make_commands(throttle=1.0), 2)
    assert state.fuel.item() == 0
    assert state.thrust.abs().max().item() == 0


def test_thrust_follows_commands_with_the_stated_delay():
    dynamics = in_vacuum()
    state = fly(dynamics, make_state(), make_commands(throttle=1.0), VEHICLE.engine_response_time)
    assert state.thrust[0, 0].item() == pytest.approx(1 - math.exp(-1), abs=1e-3)


def test_swivelled_engine_turns_the_ship_as_calculated():
    angle = math.radians(3)
    dynamics = in_vacuum(engines_on_centreline=True)
    state = make_state(thrust=0.5)
    state.gimbal[..., 0] = angle
    after = dynamics.step(state, make_commands(throttle=0.5, steer=angle), torch.zeros(1, 3))
    _, com, inertia = VEHICLE.mass_properties(state.fuel)
    force = 3 * 0.5 * VEHICLE.max_thrust * math.sin(angle)
    expected = force * (com - VEHICLE.engine_pivot_height) / inertia * 0.1
    # Pushing the tail towards +x tips the nose towards -x, which is a negative turn about y.
    assert after.spin[0, 1].item() == pytest.approx(-expected.item(), rel=5e-3)
    assert nose_direction(after.attitude)[0, 0].item() < 0


def test_one_off_centre_engine_twists_the_ship():
    dynamics = in_vacuum()
    state, commands = make_state(), make_commands()
    state.thrust[0, 0] = commands.throttle[0, 0] = 1.0
    after = dynamics.step(state, commands, torch.zeros(1, 3))
    _, _, inertia = VEHICLE.mass_properties(state.fuel)
    expected = VEHICLE.max_thrust * VEHICLE.engine_ring_radius / inertia * 0.1
    assert after.spin[0, 0].item() == pytest.approx(expected.item(), rel=5e-3)


def test_tumbling_keeps_its_angular_momentum_and_energy():
    dynamics = in_vacuum()
    state = make_state(spin=(0.3, 0.1, 0.4))
    _, _, pitch = VEHICLE.mass_properties(state.fuel)
    inertia = torch.tensor([[pitch.item(), pitch.item(), VEHICLE.roll_inertia]])
    momentum = rotate(state.attitude, inertia * state.spin)
    energy = (inertia * state.spin**2).sum()
    after = fly(dynamics, state, make_commands(), seconds=20)
    momentum_after = rotate(after.attitude, inertia * after.spin)
    assert (momentum_after - momentum).norm() / momentum.norm() < 0.01
    assert (inertia * after.spin**2).sum().item() == pytest.approx(energy.item(), rel=0.01)


def test_burning_fuel_does_not_make_the_ship_jump():
    """The centre of mass slides along the ship, but the ship itself must move smoothly."""
    dynamics = in_vacuum()
    state = make_state(thrust=1.0, spin=(0.2, 0.3, 0.0))
    commands, wind = make_commands(throttle=1.0), torch.zeros(1, 3)
    for _ in range(20):
        place, speed = dynamics.bottom(state)
        state = dynamics.step(state, commands, wind)
        new_place, new_speed = dynamics.bottom(state)
        travelled = (new_place - place) / dynamics.step_time
        assert (travelled - (speed + new_speed) / 2).abs().max().item() < 0.02


def test_belly_first_fall_settles_near_90_metres_per_second():
    dynamics = StarshipDynamics(VEHICLE)
    state = make_state(height=8000)
    # Turn a quarter circle so the belly (body +x) faces the ground.
    state.attitude = torch.tensor([[math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0]])
    belly = rotation_matrix(state.attitude)[0, :, 0]
    assert belly[2].item() == pytest.approx(-1, abs=1e-5)
    level = state.attitude.clone()

    # Flaps that balance the ship: half open in front, and enough at the back to match.
    _, com, _ = VEHICLE.mass_properties(state.fuel)
    body = VEHICLE.side_drag_coefficient * VEHICLE.side_area
    centre = (1 - VEHICLE.side_pressure_centre_from_nose) * VEHICLE.height
    front = 2 * VEHICLE.flap_drag_coefficient * VEHICLE.forward_flap_area * 0.5
    back = 2 * VEHICLE.flap_drag_coefficient * VEHICLE.aft_flap_area
    need = body * (centre - com) + front * (VEHICLE.forward_flap_height - com)
    share = (need / (back * (com - VEHICLE.aft_flap_height))).item()
    assert 0 < share < 1
    commands = make_commands()
    commands.flaps[0] = torch.tensor([0.5, 0.5, share, share])
    state.flaps = commands.flaps.clone()

    wind = torch.zeros(1, 3)
    for _ in range(600):
        state = dynamics.step(state, commands, wind)
        assert state.spin.abs().max().item() < 0.01  # balanced, so it hardly turns
        state.attitude, state.spin = level.clone(), torch.zeros(1, 3)
        state.position[0, 2] = 500.0  # stay in the air of the landing altitude
    assert -state.velocity[0, 2].item() == pytest.approx(90, abs=3)


def lying_flat(falling=90.0, height=1000):
    """A ship falling on its belly, with the nose pointing east and just enough flap to balance."""
    state = make_state(height=height)
    state.attitude = torch.tensor([[math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0]])
    state.velocity = torch.tensor([[0.0, 0.0, -falling]])
    return state


def nose_up(state):
    """How far the nose is above the horizon, in degrees."""
    return math.degrees(math.asin(nose_direction(state.attitude)[0, 2].item()))


def test_the_flaps_alone_can_stand_the_ship_up_or_put_it_on_its_nose():
    dynamics = StarshipDynamics(VEHICLE)
    for flaps, rises in ((torch.tensor([1.0, 1.0, 0, 0]), 1), (torch.tensor([0, 0, 1.0, 1.0]), -1)):
        state, commands = lying_flat(), make_commands()
        commands.flaps[0] = flaps
        state.flaps = commands.flaps.clone()
        after = fly(dynamics, state, commands, seconds=3)
        assert rises * nose_up(after) > 25
        # Left and right move together, so the ship neither rolls nor swings round.
        assert after.spin[0, 0].item() == pytest.approx(0, abs=1e-6)
        assert after.spin[0, 2].item() == pytest.approx(0, abs=1e-6)


def test_open_flaps_slow_a_turn_down_as_much_as_a_hand_calculation_says():
    dynamics = StarshipDynamics(VEHICLE)
    # Falling nose first, the flaps do not push. But a turning ship still sweeps them sideways.
    turn, speed, height = 0.3, 100.0, 1000.0
    spins = []
    for opening in (0.0, 1.0):
        state = make_state(height=height, spin=(0.0, turn, 0.0))
        state.attitude = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
        state.velocity = torch.tensor([[0.0, 0.0, -speed]])
        state.flaps = torch.full((1, 4), opening)
        commands = make_commands(flaps=opening)
        spins.append(dynamics.step(state, commands, torch.zeros(1, 3)).spin[0, 1].item())
    _, com, inertia = (x.item() for x in VEHICLE.mass_properties(torch.tensor([30_000.0])))
    air = 1.225 * math.exp(-height / 8500)
    resistance = sum(
        2 * VEHICLE.flap_drag_coefficient * area / 2 * (place - com) ** 2
        for area, place in (
            (VEHICLE.forward_flap_area, VEHICLE.forward_flap_height),
            (VEHICLE.aft_flap_area, VEHICLE.aft_flap_height),
        )
    )
    expected = air * speed * resistance * turn / inertia * dynamics.step_time
    assert spins[0] - spins[1] == pytest.approx(expected, rel=0.05)


def test_the_air_slows_a_fast_ship_far_more_when_it_lies_flat():
    dynamics = StarshipDynamics(VEHICLE)
    speeds = []
    for state in (lying_flat(falling=230, height=4500), make_state(height=4500)):
        state.velocity = torch.tensor([[0.0, 0.0, -230.0]])
        speeds.append(-dynamics.step(state, make_commands(), torch.zeros(1, 3)).velocity[0, 2])
    lying, upright = speeds
    assert lying < 230 - 1.5 and upright > 230


def test_wind_pushes_the_ship_downwind():
    dynamics = StarshipDynamics(VEHICLE)
    after = fly(dynamics, make_state(), make_commands(), 2, wind=torch.tensor([[10.0, 0.0, 0.0]]))
    assert after.velocity[0, 0].item() > 0
    assert after.velocity[0, 1].item() == pytest.approx(0, abs=1e-6)


def random_batch(count):
    generator = torch.Generator().manual_seed(1)

    def noise(*shape):
        return 2 * torch.rand(*shape, generator=generator) - 1

    state = make_state(count, spin=(0.05, -0.1, 0.02))
    state.position = state.position + 50 * noise(count, 3)
    state.velocity = 30 * noise(count, 3)
    state.attitude = state.attitude + 0.3 * noise(count, 4)
    state.attitude = state.attitude / state.attitude.norm(dim=1, keepdim=True)
    commands = Commands(
        throttle=0.7 + 0.3 * noise(count, 3),
        gimbal=0.15 * noise(count, 3, 2),
        flaps=0.5 + 0.5 * noise(count, 4),
        roll=noise(count),
    )
    return state, commands, 10 * noise(count, 3)


def test_one_rocket_flies_the_same_alone_or_in_a_crowd():
    dynamics = StarshipDynamics(VEHICLE)
    state, commands, wind = random_batch(256)
    crowd = fly(dynamics, state, commands, 3, wind)
    for i in (0, 17, 255):
        row = slice(i, i + 1)
        alone = fly(dynamics, state.rows(row), commands.rows(row), 3, wind[row])
        assert torch.allclose(alone.position, crowd.position[row], rtol=1e-4, atol=1e-3)
        assert torch.allclose(alone.attitude, crowd.attitude[row], atol=1e-4)


def test_smaller_time_steps_give_nearly_the_same_flight():
    state, commands, wind = random_batch(64)
    normal = fly(StarshipDynamics(VEHICLE), state, commands, 3, wind)
    fine = fly(StarshipDynamics(VEHICLE, substeps=100), state, commands, 3, wind)
    assert (normal.position - fine.position).norm(dim=1).max().item() < 0.25
    assert (normal.velocity - fine.velocity).norm(dim=1).max().item() < 0.25


def test_vehicle_file_labels_every_number():
    for entry in VEHICLE.entries.values():
        assert entry.label in ("published", "estimate", "assumption")
        if entry.label != "assumption":
            assert entry.source.startswith("https://"), f"{entry.name} needs a source"


def test_impossible_vehicle_is_refused(tmp_path):
    text = VEHICLE.path.read_text(encoding="utf-8").replace("value: 3.2e+7", "value: 1.0e+6")
    file = tmp_path / "bad.yaml"
    file.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="impossible"):
        Vehicle(file)
