"""Loading agents, training them, saving versions and flying them again."""

import filecmp
import json
import shutil

import numpy as np
import pytest
import torch

from starship_rl import LandingEnv
from starship_rl.sim import Vehicle
from starship_rl.training.agent_file import AgentError, Task, load_agent_file, policy
from starship_rl.training.flights import CHANNELS, fly
from starship_rl.training.replay import pack, unpack
from starship_rl.training.runs import RunFolder, new_name
from starship_rl.training.trainer import (
    Reflyer,
    Settings,
    Trainer,
    best_version,
    version_schedule,
)

from .conftest import STARTERS

SMALL = {"envs": 8, "updates": 2, "versions": 2, "flights": 4}


def write(folder, text, name="agent.py"):
    file = folder / name
    file.write_text(text, encoding="utf-8")
    return file


def make_trainer(folder, agent, **settings):
    file, vehicle = load_agent_file(agent), Vehicle()
    settings = Settings(**{**SMALL, **settings})
    run = RunFolder.create(folder, "test", file.path, vehicle.path, {"challenge": 1, "flights": 4})
    return Trainer(file, settings, run, vehicle)


# ---------------------------------------------------------------- Agent files


CONSTANT = """
import torch
class MyAgent:
    rollout_steps = 4
    def act(self, obs):
        return torch.zeros(len(obs), 3)
"""


@pytest.mark.parametrize(
    "text, message",
    [
        ("x = 1", "one class with an act"),
        ("class A:\n  def act(self, o): ...\nclass B:\n  def act(self, o): ...", "found: A, B"),
        (CONSTANT + "reward = 5", "reward should be a function"),
    ],
)
def test_unusable_agent_files_are_explained(tmp_path, text, message):
    with pytest.raises(AgentError, match=message):
        load_agent_file(write(tmp_path, text))


def test_a_missing_agent_file_says_how_to_make_one(tmp_path):
    with pytest.raises(AgentError, match="starship new agent.py"):
        load_agent_file(tmp_path / "agent.py")


def test_agents_can_be_imported_from_elsewhere(tmp_path):
    write(tmp_path, "def bonus(): return 7", "my_helpers.py")
    text = "from my_helpers import bonus\nfrom starship_rl.agents.ppo import MyAgent\n"
    file = load_agent_file(write(tmp_path, text + "def reward(state): return bonus()"))
    assert file.can_learn and file.reward(None) == 7
    # Loading a file leaves nothing behind, so run folders and your own folder stay tidy.
    assert not list(tmp_path.glob("**/agent*.pyc"))


@pytest.mark.parametrize(
    "body, message",
    [
        ("def act(self, obs): return torch.full((len(obs), 3), float('nan'))", "not finite"),
        ("def act(self, obs): return torch.zeros(len(obs), 2)", "one column each"),
        ("def act(self, obs): return obs[:, :3]\ndef reward(s): return s.fuel / 0", "infinity for"),
    ],
)
def test_broken_numbers_are_explained(tmp_path, body, message):
    text = f"import torch\nclass MyAgent:\n  {body}\n"
    trainer = make_trainer(tmp_path, write(tmp_path, text))
    with pytest.raises((AgentError, ValueError), match=message):
        trainer.train()


def test_training_that_blows_up_is_explained(tmp_path):
    text = CONSTANT.replace("torch.zeros(len(obs), 3)", "torch.full((len(obs), 3), self.size)")
    text += "    size = 0.0\n    def learn(self, rollout): self.size = float('inf')\n"
    with pytest.raises(AgentError, match="blown up"):
        make_trainer(tmp_path, write(tmp_path, text), updates=3, versions=1).train()


def test_learn_must_return_plain_numbers(tmp_path):
    text = CONSTANT + "    def learn(self, rollout): return {'loss': 'high'}\n"
    with pytest.raises(AgentError, match="single numbers"):
        make_trainer(tmp_path, write(tmp_path, text)).train()


# ---------------------------------------------------------------- What learn() receives


def test_rollouts_line_up(tmp_path):
    """Each action, reward and ending must sit beside the observation it belongs to."""
    text = """
import torch
class MyAgent:
    rollout_steps = 100
    seen = []
    def act(self, obs):
        return obs[:, :3] / 2  # so that every action can be traced back to its observation
    def learn(self, rollout):
        self.seen.append(rollout)
def reward(state):
    return state.height - state.previous.height
"""
    trainer = make_trainer(tmp_path, write(tmp_path, text), updates=2)
    trainer.train()
    first, second = trainer.agent.seen
    height = 100 * first.observations[..., 2]
    assert first.observations.shape == (100, 8, 14)
    assert torch.equal(first.actions, first.observations[..., :3] / 2)
    assert torch.equal(first.last_observation, second.observations[0])
    assert torch.equal(first.next_observations[:-1], first.observations[1:])
    height_after = 100 * first.next_observations[..., 2]
    going = ~first.dones
    assert torch.allclose(first.rewards[going], (height_after - height)[going], atol=1e-3)
    assert first.dones.any()
    fresh = height_after[first.dones]  # after an ending comes the start of another flight
    assert (fresh >= 100).all() and (fresh <= 200).all()
    assert (first.progress, second.progress) == (0.0, 0.5)


# ---------------------------------------------------------------- Runs


def test_a_run_folder_holds_everything(small_runs):
    run = RunFolder(small_runs / "small-1")
    info = run.info()
    assert info["status"] == "finished" and info["updates_done"] == 4
    assert filecmp.cmp(run.agent_file, STARTERS / "ppo.py", shallow=False)
    assert [v["version"] for v in run.versions()] == [0, 1, 2, 3]
    assert [v["update"] for v in run.versions()] == [0, 1, 2, 4]
    assert run.versions()[-1]["decisions"] == 4 * 64 * 16
    assert [u["update"] for u in run.updates()] == [1, 2, 3, 4]
    assert not list(run.path.glob("**/__pycache__"))


def test_replays_hold_what_was_flown():
    env = LandingEnv(num_envs=5)
    flights = fly(env, lambda obs: torch.zeros(5, 3), env.sample_starts(5, seed=1))
    header, numbers = unpack(pack(flights, version=3))
    assert header["version"] == 3 and header["score"] == flights.score()
    assert header["end_frame"] == flights.end_frame.tolist()
    # Whole numbers with 15 bits lose at most half a step of each channel's largest value.
    half_step = np.abs(flights.frames).max(axis=(1, 2)) / 32767 / 2
    assert (np.abs(numbers - flights.frames).max(axis=(1, 2)) <= 1.02 * half_step + 1e-6).all()


def test_saved_versions_fly_the_same_again(small_runs):
    run = RunFolder(small_runs / "small-1")
    reflyer = Reflyer(run, load_agent_file(run.agent_file))
    for version in (0, 3):
        header, saved = unpack(run.replay_file(version).read_bytes())
        again = reflyer.fly(version, wind=0.0, flights=8)
        score = again.score()
        assert score["outcomes"] == header["score"]["outcomes"]
        assert score["reward"] == pytest.approx(header["score"]["reward"], abs=1e-3)
        height = CHANNELS.index("height")
        assert np.allclose(saved[height], again.frames[height], atol=0.02)
    windy = reflyer.fly(3, wind=10.0, flights=8)
    assert (windy.wind == [-10.0, 0.0, 0.0]).all()
    assert windy.value("x").mean() < again.value("x").mean() - 1  # blown to the west


def test_training_repeats_with_the_same_seed(tmp_path):
    def rewards(name, seed):
        trainer = make_trainer(tmp_path / name, STARTERS / "ppo.py", seed=seed)
        trainer.train()
        return [v["score"]["reward"] for v in trainer.saved]

    assert rewards("a", 1) == rewards("b", 1)
    assert rewards("a2", 1) != rewards("c", 2)


def test_versions_are_spread_over_the_training():
    schedule = sorted(version_schedule(updates=150, versions=24))
    assert len(schedule) == 24 and schedule[0] == 1 and schedule[-1] == 150
    gaps = np.diff(schedule)
    assert gaps[:8].mean() < gaps[-8:].mean()  # closer together early on
    assert version_schedule(updates=3, versions=24) == {1, 2, 3}


def test_the_best_version_lands_most_and_then_earns_most():
    def version(number, landed, reward):
        return {"version": number, "score": {"landed": landed, "reward": reward}}

    versions = [version(0, 0.1, 9), version(1, 0.9, 4), version(2, 0.9, 5), version(3, 0.8, 6)]
    assert best_version(versions)["version"] == 2


def test_agents_come_back_with_everything_they_learned(tmp_path):
    trainer = make_trainer(tmp_path, STARTERS / "ppo.py")
    trainer.train()
    saved = trainer.run.load_policy(trainer.saved[-1]["version"])
    twin = trainer.file.create(trainer.task)
    obs = torch.randn(5, trainer.task.obs_dim)
    before = policy(twin, explore=False)(obs)
    trainer2 = Trainer(trainer.file, trainer.settings, trainer.run, Vehicle())
    trainer2.start_from(saved)
    after = policy(trainer2.agent, explore=False)(obs)
    assert torch.equal(after, policy(trainer.agent, explore=False)(obs))
    assert not torch.equal(after, before)
    # The optimiser came back too, and still points at the restored network.
    steps = trainer2.agent.optimizer.state_dict()["state"][0]["step"]
    assert steps == trainer.agent.optimizer.state_dict()["state"][0]["step"]
    trainer2.agent.log_spread.grad = torch.ones(3)
    trainer2.agent.optimizer.step()
    assert not torch.equal(trainer2.agent.log_spread, trainer.agent.log_spread)


def test_a_run_that_carries_on_explores_again(tmp_path):
    trainer = make_trainer(tmp_path, STARTERS / "ppo.py")
    noise = trainer.agent.log_spread
    noise.data.fill_(-3.0)  # what an earlier run may leave behind
    trainer.agent.learn(trainer.collector.collect(progress=0.0)[0])
    assert torch.allclose(noise.exp(), torch.tensor(0.6))
    trainer.agent.learn(trainer.collector.collect(progress=0.9)[0])
    assert (noise.exp() < 0.2).all()


def test_a_policy_that_cannot_be_saved_is_reported(tmp_path):
    text = """
import torch
class MyAgent:
    rollout_steps = 4
    def __init__(self):
        self.memory = [0.0]  # a plain list, which the playground does not save
    def act(self, obs):
        return torch.full((len(obs), 3), self.memory[0])
    def learn(self, rollout):
        self.memory[0] += 0.5
"""
    trainer = make_trainer(tmp_path, write(tmp_path, text))
    trainer.train()
    trainer.finish("finished")
    reflyer = Reflyer(trainer.run, trainer.file)
    reflyer.fly(0, wind=0.0, flights=2)
    with pytest.raises(AgentError, match="memory"):
        reflyer.fly(2, wind=0.0, flights=2)


def test_agents_without_learn_fly_once(tmp_path):
    trainer = make_trainer(tmp_path, write(tmp_path, CONSTANT))
    trainer.train()
    assert [v["version"] for v in trainer.saved] == [0]


def test_your_own_reward_replaces_the_default(tmp_path):
    text = CONSTANT + "def reward(state): return state.time * 0 + 2.0\n"
    trainer = make_trainer(tmp_path, write(tmp_path, text))
    score = trainer.save_version()["score"]
    assert score["reward"] == pytest.approx(2 * 10 * score["flight_time"])


def test_new_runs_get_a_free_name(tmp_path):
    assert new_name(tmp_path, "my agent!") == "my_agent-1"
    (tmp_path / "my_agent-1").mkdir()
    assert new_name(tmp_path, "my agent!") == "my_agent-2"


def test_a_half_written_line_is_left_for_later(small_runs, tmp_path):
    copy = RunFolder(shutil.copytree(small_runs / "small-1", tmp_path / "copy"))
    with open(copy.path / "versions.jsonl", "a", encoding="utf-8") as file:
        file.write(json.dumps({"version": 4})[:-3])
    assert [v["version"] for v in copy.versions()] == [0, 1, 2, 3]


def test_runs_from_before_there_were_challenges_still_open(small_runs, tmp_path):
    old = tmp_path / "old"
    shutil.copytree(small_runs / "small-1", old)
    text = (old / "run.json").read_text(encoding="utf-8")
    (old / "run.json").write_text(text.replace('"challenge": 1', '"level": 1'), encoding="utf-8")
    run = RunFolder(old)
    assert run.info()["challenge"] == 1 and "level" not in run.info()
    assert Reflyer(run, load_agent_file(run.agent_file)).fly(3, wind=0, flights=4).score()


def test_a_task_describes_the_challenge():
    task = Task.of(LandingEnv(num_envs=2))
    assert (task.obs_dim, task.action_dim) == (len(task.senses), len(task.controls)) == (14, 3)


def test_the_example_is_the_starter_agent():
    example = STARTERS.parent.parent / "examples" / "my_agent.py"
    assert filecmp.cmp(example, STARTERS / "ppo.py", shallow=False)
