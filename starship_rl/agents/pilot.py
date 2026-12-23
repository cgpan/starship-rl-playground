"""Hand-written rules for every challenge. They learn nothing: a person might try them.

Useful as a yardstick for your agent, and to see what each reading and control does.
Run it with:  starship fly pilot.py --challenge 4
"""

import torch

GRAVITY = 9.81  # m/s^2
FULL_THRUST = 2452  # kN, of one engine
MIDDLE = 18  # m above the bottom, about where the centre of mass is
FLIP = 4.0  # m/s^2. When stopping at the pad takes this much braking, it is time to flip.
QUICKNESS = 1.1  # 1/s, how briskly the ship corrects where its nose points


class MyAgent:
    def __init__(self, env):
        self.senses, self.scales = env.senses, env.scales
        self.starts_upright = "flaps_front" not in env.controls

    def act(self, obs):
        # Undo the scaling of challenges.yaml, so the rules below read in metres and seconds.
        now = {name: obs[:, i] * self.scales[name] for i, name in enumerate(self.senses)}
        controls = self.land(now) if self.starts_upright else self.come_down(now)
        return torch.stack(controls, dim=1).clamp(-1, 1)

    # ------------------------------------------------------------ Challenges 1 and 2

    def land(self, now):
        thrust, steer_x, steer_y = self.fly_upright(
            now,
            place=(now["x"], now["y"]),
            speed=(now["speed_x"], now["speed_y"]),
            lean=(now["lean_x"], now["lean_y"]),
            lean_rate=(now["lean_rate_x"], now["lean_rate_y"]),
        )
        return throttle_for(thrust), steer_x, steer_y

    # ------------------------------------------------------------ Challenges 3 and 4

    def come_down(self, now):
        """Fall belly first, let the flaps lift the nose, then land on the engines."""
        nose = torch.atan2(now["nose_up"], now["nose_ahead"])  # rad: 0 lying flat, pi/2 upright
        flip_now = (braking_needed(now) > FLIP) & (now["height"] < 1200)
        burning = (now["engines"] > 0) | (flip_now & (nose > 0.6))

        # Gliding: the nose goes down a little to move ahead, and up to move back. Arrive short of
        # the pad, because the flip carries the ship on.
        time_left = (now["height"] - 900) / -now["speed_up"].clamp(max=-30)
        push = sideways_push(75 - now["pad_ahead"], now["speed_ahead"], time_left.clamp(min=6))
        glide = turn_needed((-push / GRAVITY).clamp(-0.25, 0.25), nose, now["pitch_rate"])

        thrust, tip_ahead, tip_left = self.fly_upright(
            now,
            place=(-now["pad_ahead"], -now["pad_left"]),
            speed=(now["speed_ahead"], now["speed_left"]),
            lean=(now["nose_ahead"], now["nose_left"]),
            lean_rate=(-now["pitch_rate"] * now["nose_up"], now["yaw_rate"] * now["nose_up"]),
        )
        # All three engines for the flip, because they turn the ship best together. After that, as
        # many as can share the thrust it needs, each at 40% or more. So 3, then 2, then 1.
        engines = torch.where(nose < 1.2, 3.0, (thrust / 0.4 - 0.5).clamp(1, 3))
        # The flaps near the nose lift it and those near the engines lift the tail. These shares
        # balance while the ship lies flat.
        lift = torch.where(burning, -tip_ahead, torch.where(flip_now, 1.0, glide))
        return (
            throttle_for(thrust / now["engines"].clamp(min=1)),
            torch.where(burning, engines / 1.5 - 1, -1.0),
            torch.where(burning, -tip_ahead, 0.0),
            torch.where(burning, tip_left, 0.0),
            0.0 + 2 * lift,
            0.4 - 2 * lift,
        )

    # ------------------------------------------------------------ The same for everybody

    def fly_upright(self, now, place, speed, lean, lean_rate):
        """How much thrust the ship needs, in engines, and which way to tip its nose."""
        height, falling = now["height"].clamp(min=0), -now["speed_up"]
        mass = 120 + now["fuel"]  # t
        too_slow = ((1.2 + 1.6 * height).sqrt() - falling).clamp(min=0)  # hovering wastes fuel
        push = GRAVITY + braking_needed(now) - 2 * too_slow
        upright = (1 - lean[0] ** 2 - lean[1] ** 2).clamp(min=0.1).sqrt()
        thrust = (mass * push / upright.clamp(min=0.5) / FULL_THRUST).clamp(0.4, 3)

        time_left = (0.8 * 2 * height / (falling + 1).clamp(min=1)).clamp(min=9)
        steepest = (0.08 + height / 400).clamp(max=0.5)  # rad, hardly any lean near the ground
        tips = []
        for axis in (0, 1):
            # The readings are for the bottom, which swings out as the ship tips. Steer the middle.
            middle_place = place[axis] + MIDDLE * lean[axis]
            middle_speed = speed[axis] + MIDDLE * lean_rate[axis]
            sideways = sideways_push(middle_place, middle_speed, time_left)
            wanted = (sideways / (FULL_THRUST * thrust / mass)).clamp(-steepest, steepest)
            tips.append(turn_needed(wanted, lean[axis], lean_rate[axis]) / (0.237 * thrust))
        return thrust, *tips


def braking_needed(now):
    """m/s^2 that would bring the ship down to 1 m/s at the pad, if kept up all the way."""
    return (now["speed_up"] ** 2 - 1).clamp(min=0) / (2 * now["height"].clamp(min=0.5))


def sideways_push(place, speed, time_left):
    """m/s^2 that would bring the ship over the pad and stop it there in ``time_left`` seconds."""
    return -6 * place / time_left**2 - 4 * speed / time_left


def turn_needed(wanted, angle, rate):
    """rad/s^2 that brings an angle to where it should be, without swinging past it."""
    return QUICKNESS**2 * (wanted - angle) - 2 * QUICKNESS * rate


def throttle_for(share):
    """The control runs from -1 for 40% thrust to 1 for 100%."""
    return (share - 0.4) / 0.6 * 2 - 1
