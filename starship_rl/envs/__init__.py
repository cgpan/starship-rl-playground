"""The landing task and its challenges."""

from .challenge import Challenge, all_challenges, get_challenge
from .landing import DECISION_TIME, LandingEnv
from .rewards import default_reward
from .view import FLYING, LANDED, OUTCOMES, View

__all__ = [
    "DECISION_TIME", "FLYING", "LANDED", "OUTCOMES", "LandingEnv", "Challenge", "View",
    "all_challenges", "default_reward", "get_challenge",
]  # fmt: skip
