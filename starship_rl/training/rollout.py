"""What ``learn()`` receives: a slice of experience from every rocket."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class Rollout:
    """``steps`` decisions from each of ``rockets`` rockets, in the order they happened.

    ``dones[t]`` is True where action ``t`` ended that rocket's flight. The next row then belongs
    to a new flight.
    """

    observations: Tensor  # [steps, rockets, readings] what the agent saw
    actions: Tensor  # [steps, rockets, controls] exactly what act() returned
    rewards: Tensor  # [steps, rockets]
    dones: Tensor  # [steps, rockets] True or False
    last_observation: Tensor  # [rockets, readings] what comes after the last step
    progress: float = 0.0  # how much of the training is done, 0 to 1

    @property
    def next_observations(self) -> Tensor:
        """[steps, rockets, readings] what followed each action. Ignore rows where dones is True."""
        return torch.cat((self.observations[1:], self.last_observation[None]))
