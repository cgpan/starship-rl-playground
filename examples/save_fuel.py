"""The PPO starter with a reward of your own: land, and bring home as much fuel as you can.

Run it with:  starship train examples/save_fuel.py
"""

from starship_rl import default_reward
from starship_rl.agents.ppo import MyAgent  # noqa: F401  (the agent stays the same)


def reward(state):
    """One number per rocket, ten times a second. Higher is better.

    ``state`` holds readings such as height, falling_speed, tilt and fuel, with one value per
    rocket. ``state.previous`` holds the same readings one decision earlier.
    """
    # state.landed is True on the one step where a rocket lands, so this pays 0.5 per tonne left.
    fuel_bonus = 0.5 * state.landed * state.fuel
    return default_reward(state) + fuel_bonus
