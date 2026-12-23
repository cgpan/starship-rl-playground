"""The promise of the challenges: the PPO starter learns to land in every one of them.

These train for real, with the settings a person gets who types nothing else. On a laptop's CPU
Challenge 1 takes about a minute, Challenge 2 two minutes, and Challenges 3 and 4 ten together.
"""

import re

import pytest

from starship_rl.cli import main

from .conftest import STARTERS

pytestmark = pytest.mark.slow


@pytest.fixture
def learn(tmp_path, capsys):
    """Train the starter on a challenge. Returns the share of 1,000 unseen starts that it lands."""

    def learn(challenge, *more):
        name, runs = f"challenge-{challenge}", ["--runs", str(tmp_path)]
        # Four versions instead of 24, because scoring them takes time and this only needs one.
        settings = ["--challenge", str(challenge), "--name", name, "--versions", "4", *more]
        where = ["--device", "cpu", "--no-view", *runs]
        assert main(["train", str(STARTERS / "ppo.py"), *settings, *where]) == 0
        assert main(["score", name, "--flights", "1000", *runs]) == 0
        printed = capsys.readouterr().out
        landed = re.search(r"Landed +[\d,]+ +([\d.]+)%", printed.split("new starts")[-1])
        with capsys.disabled():
            print(f"\nChallenge {challenge}: landed {landed[1]}% of 1,000 new starts")
        return float(landed[1])

    return learn


def test_challenge_1_soft_touchdown(learn):
    assert learn(1) >= 90


def test_challenge_2_tilted_and_drifting(learn):
    assert learn(2) >= 85


def test_challenges_3_and_4_belly_flop_and_then_from_high_up(learn):
    assert learn(3) >= 85
    assert learn(4, "--start-from", "challenge-3") >= 80
