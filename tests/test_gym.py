"""The wrapper for other RL libraries."""

import numpy as np
import pytest
import torch

pytest.importorskip("gymnasium")

from gymnasium.wrappers.vector import RecordEpisodeStatistics  # noqa: E402

from starship_rl.gym import StarshipVectorEnv  # noqa: E402


@pytest.mark.parametrize("challenge", [1, 3])
def test_it_works_with_gymnasiums_own_tools(challenge):
    envs = RecordEpisodeStatistics(StarshipVectorEnv(num_envs=16, challenge=challenge))
    envs.action_space.seed(0)
    obs, info = envs.reset(seed=0)
    assert envs.observation_space.contains(obs) and info == {}
    lengths, total = [], np.zeros(16)
    for _ in range(300):
        obs, reward, terminated, truncated, info = envs.step(envs.action_space.sample())
        assert obs.dtype == np.float32 and envs.observation_space.contains(obs)
        assert reward.shape == terminated.shape == truncated.shape == (16,)
        assert np.array_equal(info["_final_obs"], terminated)
        total += reward
        if terminated.any():
            assert np.allclose(info["episode"]["r"][terminated], total[terminated], atol=1e-3)
            assert (info["outcome"][terminated] > 0).all()
            # The last thing seen was near the ground or far away, never a fresh start.
            assert not np.allclose(info["final_obs"][terminated], obs[terminated])
            lengths += info["episode"]["l"][terminated].tolist()
        total[terminated] = 0
    assert len(lengths) >= 16


def test_seeds_repeat_and_tensors_stay_tensors():
    envs = StarshipVectorEnv(num_envs=4, as_numpy=False, wind=5.0)
    first, _ = envs.reset(seed=9)
    again, _ = envs.reset(seed=9)
    assert isinstance(first, torch.Tensor) and torch.equal(first, again)
    assert not torch.equal(first, envs.reset(seed=10)[0])
