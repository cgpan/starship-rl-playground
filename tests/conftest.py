"""A tiny finished training run that several tests look at."""

from pathlib import Path

import pytest

from starship_rl.cli import main

STARTERS = Path(__file__).parent.parent / "starship_rl" / "agents"


@pytest.fixture(scope="session")
def small_runs(tmp_path_factory):
    """A runs folder with one run in it: small-1, with versions 0 to 3."""
    runs = tmp_path_factory.mktemp("runs")
    train(runs, STARTERS / "ppo.py", "--name", "small-1")
    return runs


def train(runs, agent, *more):
    """A training run of a second or two."""
    small = ["--device", "cpu", "--envs", "16", "--updates", "4", "--versions", "3", "--show", "8"]
    assert main(["train", str(agent), "--runs", str(runs), "--no-view", *small, *more]) == 0
