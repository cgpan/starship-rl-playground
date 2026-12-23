"""A hand-written controller for Level 1. It learns nothing: these are the rules a person might try.

Useful as a yardstick for your agent, and to see what each reading and control does.
Run it with:  starship fly pilot.py
"""

import torch


class MyAgent:
    def __init__(self, env):
        self.senses = env.senses

    def act(self, obs):
        # Undo the scaling of levels.yaml, so the rules below read in metres and seconds.
        scale = {
            "x": 20, "y": 20, "height": 100,
            "speed_x": 5, "speed_y": 5, "speed_up": 20,
            "lean_x": 0.2, "lean_y": 0.2, "lean_rate_x": 0.2, "lean_rate_y": 0.2,
            "fuel": 16,
        }  # fmt: skip
        now = {name: obs[:, i] * scale.get(name, 1) for i, name in enumerate(self.senses)}

        # Height: brake steadily at 1.5 m/s^2 from high up, then ease down to 1 m/s at the pad.
        height = now["height"].clamp(min=0)
        target_speed = -1.0 - torch.minimum((2 * 1.5 * height).sqrt(), 0.4 * height)
        push = 9.81 + 1.5 + 2.0 * (target_speed - now["speed_up"])  # m/s^2 the engine should give
        mass = 120 + now["fuel"]  # t
        thrust = mass * push / 2452  # as a share of one engine's full 2,452 kN
        throttle = (thrust - 0.4) / 0.6 * 2 - 1  # the engine runs from 40% to 100%

        # Sideways: lean towards the pad, but never by more than about 6 degrees. The readings are
        # for the bottom of the ship, which swings out as the ship tips, so steer by its middle.
        middle = 18  # m above the bottom, about where the centre of mass is
        steer = []
        for axis in ("x", "y"):
            lean, lean_rate = now[f"lean_{axis}"], now[f"lean_rate_{axis}"]
            place = now[axis] + middle * lean
            speed = now[f"speed_{axis}"] + middle * lean_rate
            wanted = (-0.015 * place - 0.05 * speed).clamp(-0.1, 0.1)
            steer.append(12 * (wanted - lean) - 14 * lean_rate)
        return torch.stack((throttle, *steer), dim=1).clamp(-1, 1)
