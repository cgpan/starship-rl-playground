"""The landing task behind Gymnasium's standard vector interface, for use with other RL libraries.

>>> from starship_rl.gym import StarshipVectorEnv
>>> envs = StarshipVectorEnv(num_envs=256)
>>> obs, info = envs.reset(seed=0)
>>> obs, reward, terminated, truncated, info = envs.step(envs.action_space.sample())

A rocket whose flight ended starts its next one within the same step, which Gymnasium calls
``SAME_STEP``. So ``obs`` already belongs to the new flight there, and ``info["final_obs"]`` holds
the last thing the rocket saw. ``info["_final_obs"]`` says which rows that applies to.

This needs one more package: pip install gymnasium
"""

from __future__ import annotations

import numpy as np
import torch
from gymnasium.spaces import Box
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space

from .envs import LandingEnv


class StarshipVectorEnv(VectorEnv):
    """``num_envs`` rockets. Takes the same options as :class:`~starship_rl.LandingEnv`.

    It speaks NumPy, as most libraries expect. With ``as_numpy=False`` everything stays a PyTorch
    tensor on ``device``, which saves copying to and from a GPU.
    """

    metadata = {"render_modes": [], "autoreset_mode": AutoresetMode.SAME_STEP}

    def __init__(self, num_envs: int = 256, *, as_numpy: bool = True, **options):
        self.landing = LandingEnv(num_envs=num_envs, **options)
        self.num_envs = num_envs
        self.as_numpy = as_numpy
        self.single_observation_space = Box(-np.inf, np.inf, (self.landing.obs_dim,), np.float32)
        self.single_action_space = Box(-1.0, 1.0, (self.landing.action_dim,), np.float32)
        self.observation_space = batch_space(self.single_observation_space, num_envs)
        self.action_space = batch_space(self.single_action_space, num_envs)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.landing.seed(seed)
        return self._out(self.landing.reset()), {}

    def step(self, actions):
        actions = torch.as_tensor(actions, dtype=torch.float32, device=self.landing.device)
        obs, reward, done, details = self.landing.step(actions)
        final = details["final"]
        info = {
            "outcome": self._out(final.outcome),  # a key of starship_rl.envs.OUTCOMES, 0 = flying
            "landed": self._out(final.landed),
            "final_obs": self._out(self.landing.observe(final)),
            "_final_obs": self._out(done),
        }
        # Every way a flight can end is part of the task, so nothing is ever cut short.
        never = torch.zeros_like(done)
        return self._out(obs), self._out(reward), self._out(done), self._out(never), info

    def _out(self, values: torch.Tensor):
        return values.cpu().numpy() if self.as_numpy else values
