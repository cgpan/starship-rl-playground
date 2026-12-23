"""The same work on this computer's graphics card. Skipped where PyTorch sees none."""

import pytest
import torch

from starship_rl import LandingEnv
from starship_rl.envs import all_challenges
from starship_rl.training.agent_file import Task, load_agent_file, policy
from starship_rl.training.devices import DeviceError, available_devices, check_device
from starship_rl.training.flights import fly
from starship_rl.training.runs import RunFolder
from starship_rl.training.trainer import Reflyer

from .conftest import STARTERS, train

GPUS = [device for device in available_devices() if device != "cpu"]


def fly_the_pilot(device, challenge):
    env = LandingEnv(challenge, num_envs=64, device=device)
    pilot = load_agent_file(STARTERS / "pilot.py").create(Task.of(env))
    return fly(env, policy(pilot, explore=False), env.sample_starts(64, seed=1))


@pytest.mark.parametrize("gpu", GPUS)
@pytest.mark.parametrize("challenge", all_challenges())
def test_flights_are_the_same_as_on_the_cpu(gpu, challenge):
    here, there = fly_the_pilot("cpu", challenge), fly_the_pilot(gpu, challenge)
    assert (there.outcome == here.outcome).all()
    assert there.value("fuel") == pytest.approx(here.value("fuel"), abs=0.05)
    assert there.value("x") == pytest.approx(here.value("x"), abs=0.05)


@pytest.mark.parametrize("gpu", GPUS)
def test_training_on_the_gpu_can_be_flown_again_on_the_cpu(gpu, tmp_path):
    try:
        check_device(gpu)
    except DeviceError as problem:  # GitHub's Macs, for example. test_cli.py covers this case
        pytest.skip(str(problem))
    train(tmp_path, STARTERS / "ppo.py", "--device", gpu, "--name", "gpu-1", "--wind", "5")
    run = RunFolder(tmp_path / "gpu-1")
    assert run.info()["device"] == gpu
    assert len(run.versions()) == 4
    flights = Reflyer(run, load_agent_file(run.agent_file)).fly(3, wind=0, flights=8)
    assert torch.isfinite(torch.from_numpy(flights.frames)).all()
