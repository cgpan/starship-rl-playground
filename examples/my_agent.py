"""PPO (proximal policy optimisation) in one file. Copy it, change it, break it.

The playground asks two things of an agent:

    act(obs)        obs is [rockets, readings]. Return [rockets, controls], each from -1 to 1.
    learn(rollout)  Called every ``rollout_steps`` decisions with everything that just happened.

Run it with:  starship train my_agent.py
"""

import math

import torch
from torch import nn


class MyAgent:
    rollout_steps = 64  # decisions each rocket makes between two calls to learn()

    # Things worth playing with
    learning_rate = 1e-3  # for the policy: where it starts, it adapts from there
    fastest_learning_rate = 1e-2
    critic_learning_rate = 3e-3
    discount = 0.995  # how much a reward one decision later is worth now
    trace = 0.98  # GAE lambda: 0 trusts the critic, 1 trusts what really happened
    clip = 0.2  # how far one update may move the policy
    first_noise = 0.6  # exploration: try many things at first ...
    last_noise = 0.15  # ... and fly precisely towards the end of training
    passes = 5  # times each batch of experience is reused
    minibatches = 4
    target_change = 0.01  # aim for about this much policy change (KL) per pass

    def __init__(self, env):
        # The actor suggests an action. The critic guesses how well the rest of the flight will go.
        self.actor = network(env.obs_dim, env.action_dim, last_layer_scale=0.01)
        self.critic = network(env.obs_dim, 1, last_layer_scale=1.0)
        # How far act() strays from that suggestion to explore, as a logarithm for each control.
        self.log_spread = nn.Parameter(torch.full((env.action_dim,), math.log(self.first_noise)))
        for part in (self.actor, self.critic):
            part.to(env.device)
        self.log_spread.data = self.log_spread.data.to(env.device)
        self.policy_parameters = [*self.actor.parameters(), self.log_spread]
        self.critic_parameters = list(self.critic.parameters())
        self.optimizer = torch.optim.Adam(
            [
                {"params": self.policy_parameters, "lr": self.learning_rate},
                {"params": self.critic_parameters, "lr": self.critic_learning_rate},
            ]
        )

    def act(self, obs, explore=True):
        """Pick actions. The playground passes explore=False when it scores the policy."""
        best = self.actor(obs)
        if not explore:
            return best
        return best + self.log_spread.exp() * torch.randn_like(best)

    def learn(self, rollout):
        obs, actions = rollout.observations, rollout.actions  # [steps, rockets, ...]
        with torch.no_grad():
            values = self.critic(torch.cat((obs, rollout.last_observation[None]))).squeeze(-1)
            advantages = self.advantages(rollout.rewards, rollout.dones, values)
            old_log_prob = self.log_prob(obs, actions)
        returns = advantages + values[:-1]
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Forget which rocket and step each row came from, then learn from shuffled pieces.
        batch = [x.flatten(0, 1) for x in (obs, actions, old_log_prob, advantages, returns)]
        count = len(batch[0])
        for _ in range(self.passes):
            changes = []
            for rows in torch.randperm(count, device=obs.device).chunk(self.minibatches):
                o, a, old, advantage, target = (x[rows] for x in batch)
                change = self.log_prob(o, a) - old
                ratio = change.exp()
                clipped = ratio.clamp(1 - self.clip, 1 + self.clip)
                policy_loss = -torch.min(ratio * advantage, clipped * advantage).mean()
                value_loss = (self.critic(o).squeeze(-1) - target).pow(2).mean()

                self.optimizer.zero_grad()
                (policy_loss + value_loss).backward()
                nn.utils.clip_grad_norm_(self.policy_parameters, 1.0)
                nn.utils.clip_grad_norm_(self.critic_parameters, 1.0)
                self.optimizer.step()
                changes.append((ratio - 1 - change).mean().detach())
            self.adjust_learning_rate(torch.stack(changes).mean().item(), rollout.progress)

        # Explore a lot when a run starts, even if it carries on from an older one that had settled
        # down, and less and less towards its end.
        most = self.first_noise + (self.last_noise - self.first_noise) * rollout.progress
        self.log_spread.data.clamp_(max=math.log(most))
        if rollout.progress == 0:
            self.log_spread.data.fill_(math.log(most))

        # Anything returned here is saved with the run and printed as training goes on.
        return {
            "value_loss": value_loss.item(),
            "exploration": self.log_spread.exp().mean().item(),
            "learning_rate": self.optimizer.param_groups[0]["lr"],
        }

    def advantages(self, rewards, dones, values):
        """How much better each action turned out than the critic expected (GAE)."""
        advantages = torch.zeros_like(rewards)
        running = torch.zeros_like(rewards[0])
        for t in reversed(range(len(rewards))):
            going = (~dones[t]).float()  # after the end of a flight there is nothing left to earn
            surprise = rewards[t] + self.discount * going * values[t + 1] - values[t]
            running = surprise + self.discount * self.trace * going * running
            advantages[t] = running
        return advantages

    def log_prob(self, obs, actions):
        """Log-probability of the actions under the current policy, up to a constant."""
        distance = (actions - self.actor(obs)) / self.log_spread.exp()
        return (-0.5 * distance.pow(2) - self.log_spread).sum(-1)

    def adjust_learning_rate(self, change, progress):
        """Speed up when updates barely move the policy, slow down when they move it a lot."""
        target = self.target_change * (1.1 - progress)  # settle down towards the end of training
        group = self.optimizer.param_groups[0]
        if change > 2 * target:
            group["lr"] = max(group["lr"] / 1.5, 1e-5)
        elif change < target / 2:
            group["lr"] = min(group["lr"] * 1.5, self.fastest_learning_rate)


def network(inputs, outputs, last_layer_scale):
    """Two hidden layers of 64."""
    layers = nn.Sequential(
        nn.Linear(inputs, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, outputs)
    )
    with torch.no_grad():
        layers[-1].weight *= last_layer_scale
        layers[-1].bias *= 0
    return layers
