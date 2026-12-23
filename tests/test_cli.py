"""The ``starship`` command, used the way a person would."""

import re
import shutil

import pytest
import torch

from starship_rl import cli
from starship_rl.cli import main
from starship_rl.envs import all_challenges, get_challenge
from starship_rl.training import devices
from starship_rl.training.runs import RunFolder
from starship_rl.training.trainer import Trial

from .conftest import STARTERS, train


def test_new_writes_a_starter_and_never_overwrites(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["new", "my_agent"]) == 0
    assert (tmp_path / "my_agent.py").read_bytes() == (STARTERS / "ppo.py").read_bytes()
    assert "starship train my_agent.py" in capsys.readouterr().out
    assert main(["new", "my_agent.py", "--from", "random"]) == 1
    assert "already exists" in capsys.readouterr().err
    assert (tmp_path / "my_agent.py").read_bytes() == (STARTERS / "ppo.py").read_bytes()


def test_challenges_lists_them_all_and_explains_one(capsys):
    assert main(["challenges"]) == 0
    text = capsys.readouterr().out
    for number, challenge in all_challenges().items():
        assert f"Challenge {number}: {challenge.name}" in text
    assert "starship challenges 3" in text

    for number, challenge in all_challenges().items():
        assert main(["challenges", str(number)]) == 0
        text = capsys.readouterr().out
        assert "2 m/s down" in text
        for name in (*challenge.controls, *challenge.senses):
            assert re.search(rf"^ +\d+  {name} +\S.*\w", text, re.MULTILINE), name
        assert max(len(line) for line in text.splitlines()) <= 100


@pytest.mark.parametrize("number, at_least", [(1, 99), (2, 85), (3, 95), (4, 95)])
def test_the_hand_written_pilot_lands(number, at_least, tmp_path, capsys):
    pilot, challenge = str(STARTERS / "pilot.py"), ["--challenge", str(number)]
    folder = ["--runs", str(tmp_path)]
    assert main(["fly", pilot, *challenge, "--no-view", "--show", "64", *folder]) == 0
    landed = re.search(r"^ +0 +0 +(\d+)%", capsys.readouterr().out, re.MULTILINE)
    assert int(landed[1]) >= at_least - 5
    assert main(["score", pilot, *challenge, "--flights", "300"]) == 0
    landed = re.search(r"Landed +\d+ +([\d.]+)%", capsys.readouterr().out)
    assert float(landed[1]) >= at_least


def test_score_reports_every_flight(small_runs, capsys):
    assert main(["score", "small-1:1", "--runs", str(small_runs), "--flights", "50"]) == 0
    text = capsys.readouterr().out
    assert "small-1, version 1: 50 new starts" in text
    assert sum(int(n) for n in re.findall(r"^  [A-Z][\w ]+? +(\d+) +[\d.]+%", text, re.M)) == 50


def test_training_can_start_from_a_saved_version(small_runs, tmp_path):
    runs = tmp_path / "runs"  # a copy, so that other tests don't see the second run
    shutil.copytree(small_runs, runs)
    train(runs, STARTERS / "ppo.py", "--start-from", "small-1:3", "--name", "small-2")
    old, new = RunFolder(runs / "small-1"), RunFolder(runs / "small-2")
    assert new.info()["started_from"] == "small-1:3"
    assert new.versions()[0]["score"] == old.versions()[3]["score"]
    assert new.versions()[3]["score"] != old.versions()[3]["score"]  # and it learned on from there


def test_what_was_learned_can_move_on_to_a_challenge_that_fits(small_runs, tmp_path, capsys):
    runs = tmp_path / "runs"
    shutil.copytree(small_runs, runs)
    ppo, start = STARTERS / "ppo.py", ("--start-from", "small-1")
    train(runs, ppo, *start, "--challenge", "2", "--name", "second")
    train(runs, ppo, "--start-from", "second", "--name", "third")  # stays on its challenge
    assert [RunFolder(runs / name).info()["challenge"] for name in ("second", "third")] == [2, 2]

    command = ["train", str(ppo), *start, "--challenge", "3", "--no-view", "--runs", str(runs)]
    assert main(command) == 1
    problem = capsys.readouterr().err
    assert "learned Challenge 1, with 14 readings and 3 controls" in problem
    assert "from a run of Challenge 3 or 4" in problem


def test_a_good_run_leads_to_the_next_challenge(tmp_path, monkeypatch, capsys):
    def after(number):
        return cli._next_challenge("my.py", get_challenge(number), "run-1")

    assert after(1) == "starship train my.py --challenge 2 --start-from run-1"
    assert after(2) == "starship train my.py --challenge 3"
    assert after(3) == "starship train my.py --challenge 4 --start-from run-1"
    assert after(4) is None

    train(tmp_path, STARTERS / "ppo.py", "--name", "bad")
    assert "next challenge" not in capsys.readouterr().out
    monkeypatch.setattr(cli, "READY_FOR_MORE", 0)
    train(tmp_path, STARTERS / "ppo.py", "--name", "good")
    assert "--challenge 2 --start-from good" in capsys.readouterr().out


def test_challenge_4_says_what_to_learn_first(tmp_path, capsys):
    ppo = STARTERS / "ppo.py"
    train(tmp_path, ppo, "--challenge", "4")
    assert "Train on Challenge 3 first" in capsys.readouterr().out
    train(tmp_path, ppo, "--challenge", "3", "--name", "flop")
    train(tmp_path, ppo, "--challenge", "4", "--start-from", "flop")
    assert "Tip:" not in capsys.readouterr().out


def test_each_challenge_brings_its_own_training_size(tmp_path, monkeypatch):
    sizes = {}

    class NoTraining:
        def __init__(self, file, settings, run, vehicle):
            sizes[settings.challenge] = (settings.envs, settings.updates)
            raise KeyboardInterrupt

    monkeypatch.setattr(cli, "Trainer", NoTraining)
    common = ["train", str(STARTERS / "ppo.py"), "--device", "cpu", "--no-view"]
    for number in all_challenges():
        main([*common, "--runs", str(tmp_path / str(number)), "--challenge", str(number)])
    wanted = {n: (c.training["envs"], c.training["updates"]) for n, c in all_challenges().items()}
    assert sizes == wanted
    main([*common, "--runs", str(tmp_path / "x"), "--envs", "32", "--updates", "7"])
    assert sizes[1] == (32, 7)


@pytest.mark.parametrize(
    "command, message",
    [
        ("train missing.py", "starship new missing.py"),
        ("train {ppo} --challenge 7", "no challenge 7"),
        ("train {ppo} --device tpu", "no usable tpu"),
        ("train {ppo} --vram-budget 4", "needs a GPU"),
        ("train {ppo} --start-from nobody", "no run called nobody"),
        ("train {ppo} --name small-1 --runs {runs}", "already a run called small-1"),
        ("score small-1:9 --runs {runs}", "versions 0 to 3"),
        ("watch", "no runs in"),
    ],
)
def test_mistakes_get_one_clear_line(command, message, small_runs, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "available_devices", lambda: ["cpu"])
    places = {"ppo": STARTERS / "ppo.py", "runs": small_runs}
    words = [word.format(**places) for word in command.split()]
    assert main([*words, *(["--no-view"] if words[0] == "train" else [])]) == 1
    error = capsys.readouterr().err
    assert message in error and "Traceback" not in error


def test_mistakes_in_your_own_code_keep_their_traceback(tmp_path):
    file = tmp_path / "broken.py"
    file.write_text("class MyAgent:\n    def act(self, obs):\n        return int('five')\n")
    with pytest.raises(ValueError, match="five"):
        main(["fly", str(file), "--no-view", "--runs", str(tmp_path)])


def test_the_memory_budget_picks_the_number_of_rockets(monkeypatch, capsys):
    """With a pretend GPU that needs 1 GB plus 1 MB per rocket."""

    def pretend(file, settings, vehicle, timing):
        if settings.envs > 6000:
            raise torch.OutOfMemoryError
        return Trial(settings.device, settings.envs, 1e5, int(1e9 + 1e6 * settings.envs))

    monkeypatch.setattr(cli, "available_devices", lambda: ["cpu", "cuda"])
    monkeypatch.setattr(cli, "device_name", lambda device: "Pretend GPU")
    monkeypatch.setattr(cli, "try_device", pretend)
    choose = cli._rockets_within
    assert choose(2.5, cli.Settings(device="cuda"), None, None) == 1024
    assert choose(100, cli.Settings(device="cuda"), None, None) == 4096
    with pytest.raises(ValueError, match="Even 64 rockets"):
        choose(1.0, cli.Settings(device="cuda"), None, None)


def test_the_fastest_device_is_chosen(monkeypatch):
    speeds = {"cpu": 9e4, "cuda": 5e4}
    monkeypatch.setattr(cli, "available_devices", lambda: ["cpu", "cuda"])
    monkeypatch.setattr(cli, "device_name", str)
    monkeypatch.setattr(
        cli, "try_device", lambda f, s, v: Trial(s.device, s.envs, speeds[s.device], None)
    )
    options = cli._parser().parse_args(["train", "x.py"])
    settings = cli.Settings()
    cli._choose_device_and_size(options, settings, None, None)
    assert settings.device == "cpu"
    speeds["cuda"] = 2e5
    cli._choose_device_and_size(options, settings, None, None)
    assert settings.device == "cuda"


def test_a_graphics_card_that_cannot_run_the_agent_is_left_out(monkeypatch, capsys):
    def pretend(file, settings, vehicle):
        if settings.device == "mps":
            raise NotImplementedError("this operation is missing\nand a long explanation")
        return Trial(settings.device, settings.envs, 9e4, None)

    monkeypatch.setattr(cli, "available_devices", lambda: ["cpu", "mps"])
    monkeypatch.setattr(cli, "try_device", pretend)
    settings = cli.Settings()
    options = cli._parser().parse_args(["train", "x.py"])
    cli._choose_device_and_size(options, settings, None, None)
    assert settings.device == "cpu"
    assert "Apple GPU: left out, because this operation is missing\n" in capsys.readouterr().out


def test_a_graphics_card_that_gets_sums_wrong_is_not_used(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(devices, "_layer_on", lambda device: torch.ones(1) * (device == "mps"))
    monkeypatch.setattr(cli, "available_devices", lambda: ["cpu", "mps"])
    ppo = str(STARTERS / "ppo.py")
    assert main(["train", ppo, "--device", "mps", "--runs", str(tmp_path / "runs")]) == 1
    assert "gets neural networks wrong on this Apple GPU" in capsys.readouterr().err
    train(tmp_path / "runs", ppo, "--device", "auto")
    printed = capsys.readouterr().out
    assert "Apple GPU: left out, because PyTorch" in printed and "rockets on the CPU" in printed
    assert main(["benchmark", "--envs", "4", "8"]) == 0
    assert capsys.readouterr().out.count("gets neural networks wrong") == 1


def test_a_missing_graphics_card_is_explained(monkeypatch):
    def explain(platform, cuda, mac=False):
        monkeypatch.setattr(devices.sys, "platform", platform)
        monkeypatch.setattr(torch.version, "cuda", cuda)
        monkeypatch.setattr(torch.backends.mps, "is_built", lambda: mac)
        return devices.why_no_gpu()

    assert "CPUs only" in explain("win32", None) and "install.bat" in explain("win32", None)
    assert "pip install torch" in explain("linux", None)
    assert "update its driver" in explain("win32", "13.2")
    assert "no Apple GPU" in explain("darwin", None, mac=True)


def test_benchmark_prints_a_row_per_size(monkeypatch, capsys):
    monkeypatch.setattr(cli, "available_devices", lambda: ["cpu"])
    assert main(["benchmark", "--envs", "4", "8"]) == 0
    text = capsys.readouterr().out
    assert len(re.findall(r"^CPU +\d+ ", text, re.MULTILINE)) == 2 and devices.why_no_gpu() in text
