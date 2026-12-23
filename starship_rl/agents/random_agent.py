"""Presses random buttons. The floor any real agent should beat.

Run it with:  starship fly random_agent.py
"""

import torch


class MyAgent:
    def __init__(self, env):
        self.controls = env.action_dim

    def act(self, obs):
        return 2 * torch.rand(len(obs), self.controls, device=obs.device) - 1
