"""The promise of Challenge 1: the PPO starter learns to land."""

import re

import pytest

from starship_rl.cli import main

from .conftest import STARTERS


@pytest.mark.slow
def test_ppo_lands_at_least_nine_in_ten_unseen_starts(tmp_path, capsys):
    runs = ["--runs", str(tmp_path)]
    agent = str(STARTERS / "ppo.py")
    # Four versions instead of 24, because scoring them takes time and this test only needs one.
    assert main(["train", agent, "--no-view", "--device", "cpu", "--versions", "4", *runs]) == 0
    assert main(["score", "ppo-1", "--flights", "1000", *runs]) == 0
    printed = capsys.readouterr().out
    landed = re.search(r"Landed +[\d,]+ +([\d.]+)%", printed.split("new starts")[-1])
    assert float(landed[1]) >= 90, printed
