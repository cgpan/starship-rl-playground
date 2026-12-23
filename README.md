# Starship landing playground

Practice reinforcement learning by writing the Python code that lands a simulated Starship.
Hundreds of rockets fly at once, and a 3D page in your browser shows your policy getting better.
Four [challenges](#challenges) lead from a gentle touchdown to a fall from 5 km, flat on the belly.

![An early version crashing on the left, and a trained version landing on the right](docs/compare.jpg)

This is a learning environment, not a validated model of Starship. SpaceX has published only 3 of
the 30 numbers it uses. [How real is it?](#how-real-is-it) says where the others come from.

## Install

You need [Python](https://www.python.org/downloads/) 3.11 or newer, [Git](https://git-scm.com/downloads),
and a current Chrome, Edge, Firefox or Safari.

**Windows.** In Command Prompt:

```bat
git clone https://github.com/cgpan/starship-rl-playground
cd starship-rl-playground
install
```

`install` gives the playground a Python of its own, in the folder `.venv`, and leaves the rest of your
computer alone. If you have an NVIDIA card, it picks the PyTorch that can use it, which is a download
of a few GB. After that, all `starship` commands below work in this folder. In PowerShell, write
`.\install` and `.\starship`.

**Mac with Apple silicon, or Linux.** In a terminal:

```bash
git clone https://github.com/cgpan/starship-rl-playground
cd starship-rl-playground
python3 -m venv .venv
source .venv/bin/activate    # again in every new terminal, before you use starship
pip install torch
pip install -e .
```

Then run `starship benchmark`. It lists the devices PyTorch can use here, how fast each one trains,
and how much graphics memory that takes. If your graphics card is missing, the line below the table
says why.

On some Macs, PyTorch [gets neural networks wrong](https://github.com/pytorch/pytorch/issues/188438) on
the Apple GPU. The playground checks for this and trains on the CPU instead.

## Your first landing

```bash
starship new my_agent.py      # writes a complete PPO agent for you to change
starship train my_agent.py    # trains it, and opens the 3D page in your browser
starship score my_agent-1     # flies 1,000 starts it has never seen
```

The starter usually lands more than 95% of its flights after 150 updates, which takes about a
minute. To see what good flying looks like first, watch the hand-written controller. It can fly
every challenge:

```bash
starship new pilot.py --from pilot
starship fly pilot.py
starship fly pilot.py --challenge 4
```

## Challenges

| | Challenge | How it starts | What is new |
|---|---|---|---|
| 1 | Soft touchdown | Upright, 100 to 200 m up, coming down at 10 to 20 m/s | Throttle |
| 2 | Tilted and drifting | Tilted by up to 30° and sliding sideways, 300 to 500 m up | Steering: the engine has power and direction |
| 3 | Belly flop | Flat on the belly, about 1,000 m up, falling at 80 to 95 m/s | Flaps, three engines, and the flip upright |
| 4 | From high up | Flat on the belly, 4 to 5 km up, falling at 200 to 250 m/s | The air as a brake, and a glide to the pad |

The same agent file works for all of them, because it asks the playground how many readings and
controls there are. What it learned in Challenge 1 helps in Challenge 2, and what it learned in 3
helps in 4:

```bash
starship train my_agent.py --challenge 2 --start-from my_agent-1
starship train my_agent.py --challenge 3 --name flop
starship train my_agent.py --challenge 4 --start-from flop
```

`starship challenges 3` explains every reading and control of Challenge 3.

**The last two follow a real landing.** The ship falls on its belly, so the air slows it down without
using any fuel, and its four flaps hold it flat. Then the front flaps open, the back ones fold, and
the nose comes up. The engines light and swing the ship upright. Each one gives 40 to 100% of its
thrust and swivels by up to 10°.

![A trained agent falls flat, lifts its nose with the flaps, turns upright on its engines and touches down](docs/flip.jpg)

A few rules keep agents from landing in ways the real ship would not. Each engine can be lit only
once per flight. In Challenge 4 the belly has to face the air down to 1,500 m, because on the real
ship that is the side with the heat shield, and the engines only work below 1,200 m.

**How well the PPO starter does.** It was trained three times on every challenge, each time with a
different random seed. Then it flew 1,000 starts it had never seen. The times are for one core of a
cloud computer's CPU:

| Challenge | Training | Landed | Hand-written pilot |
|---|---|---|---|
| 1 | 2.5 million decisions, about 1 minute | 98.6%, 99.2% and 99.6% | 100% |
| 2, starting from 1 | 8.2 million, about 2 minutes | 94.3%, 97.7% and 99.2% | 94% |
| 3 | 8.2 million, about 2 minutes | 99.4%, 100% and 100% | 99.8% |
| 4, starting from 3 | 16.4 million, about 5 minutes | 97.8%, 98.6% and 99.6% | 100% |

Results vary from one training to the next. On GitHub's computers, the same starter also landed
97.8% in Challenge 1 and 93.0% in Challenge 4.

The head start matters. Twice, the starter trained on Challenge 4 from nothing, for just as long. One
of those agents landed 22% of its flights, and the other none.

The pilot's landing burn takes about 17 s in Challenge 3, on three, then two, then one engine. SpaceX
gives about 18 s and the same order for
[Flight 16](https://www.spacex.com/launches/starship-flight-16).

## Writing your own agent

Your file needs one class with two methods:

```python
class MyAgent:
    def __init__(self, env):  # env.obs_dim, env.action_dim, env.device, env.num_envs
        ...

    def act(self, obs):  # obs: [rockets, readings]
        return actions  # [rockets, controls], each from -1 to 1

    def learn(self, rollout):  # called after every 64 decisions
        rollout.observations  # [steps, rockets, readings]
        rollout.actions  # [steps, rockets, controls]
        rollout.rewards  # [steps, rockets]
        rollout.dones  # [steps, rockets], True where a flight ended
        rollout.last_observation  # [rockets, readings], what comes after the last step
        return {"loss": 0.1}  # optional numbers to keep with the run
```

Everything is a PyTorch tensor on `env.device`. Challenges 1 and 2 have 14 readings and 3 controls,
Challenges 3 and 4 have 19 and 6. `starship challenges 1` explains each of them.

- For more or fewer steps between calls to `learn`, set `rollout_steps = 128` on the class.
- `act(self, obs, explore=True)` gets `explore=False` when the policy is being scored, so you can
  switch off random exploration there.
- Keep the agent in one file. Every run stores a copy, so that you can always fly it again.

**Your own reward.** Add a function called `reward` to the same file. It gets the
[state of every rocket](starship_rl/envs/view.py) and returns one number for each:

```python
from starship_rl import default_reward


def reward(state):
    return default_reward(state) + 0.5 * state.landed * state.fuel
```

[examples/save_fuel.py](examples/save_fuel.py) is this idea in full.
[rewards.py](starship_rl/envs/rewards.py) shows how the default reward works.

## The 3D page

![Following one rocket as it turns upright, while hundreds of others do the same](docs/follow.jpg)

- **Learning** moves through the saved versions of your policy. **Play all versions** shows them one
  after another. **Compare** puts two side by side, flying from the same starts.
- **Click a rocket** to follow it and read its speed, tilt, fuel, engines and flaps.
- **Click a chart** to jump to that moment in training.
- **Wind** flies the version again in a steady wind, to see how much it can cope with.
- Space pauses. The left and right arrow keys change the version.

Each version flies the same 256 test starts, and the page plays the recordings at normal speed while
training carries on. It is served by your own computer, to your own computer only.

Runs are kept in the `runs` folder. One takes about 20 MB for Challenge 1 and 100 MB for Challenge 4.
`starship watch` opens them again. Only open runs you made yourself or trust, because a run contains
Python code that the page can run.

## Commands

| Command | What it does |
|---|---|
| `starship train FILE` | Train an agent and watch it learn |
| `starship fly FILE` | Watch an agent as it is, without training |
| `starship watch [RUN]` | Open the page on runs you already have |
| `starship score RUN` or `FILE` | Test an agent on 1,000 new starts |
| `starship new FILE` | Write a starter agent: PPO, `--from pilot` or `--from random` |
| `starship challenges [NUMBER]` | List the challenges, or show what the agent sees and controls in one |
| `starship benchmark` | Measure training speed and graphics memory |

Useful options for `train`, and `--help` lists the rest:

| Option | Meaning |
|---|---|
| `--challenge 3` | Which challenge to fly (1 if you don't say) |
| `--envs 1024` | Rockets that train at once. Each challenge has its own default |
| `--vram-budget 4` | Use as many rockets as fit in 4 GB of graphics memory |
| `--updates 300` | Learn for longer or shorter than the challenge's default |
| `--device cpu` | Choose `cpu`, `cuda` or `mps` yourself. Otherwise the fastest is picked |
| `--wind 8` | Train in random winds of up to 8 m/s |
| `--start-from my_agent-1` | Continue from what an earlier run learned |

With fewer rockets, train for longer. In Challenge 1, 64 rockets need about 300 updates to land as
reliably as 256 do after 150.

Don't be surprised if the CPU is picked. One rocket needs very little calculation, so it takes
thousands of rockets, or a bigger network, to keep a graphics card busy. This is what
`starship benchmark` measured on a Windows PC with an RTX 4070 Super, in decisions per second:

| Rockets | CPU | RTX 4070 Super | Graphics memory, of 12 GB |
|---|---|---|---|
| 64 | 17,600 | 6,280 | 0.03 GB |
| 256 | 53,300 | 11,700 | 0.03 GB |
| 1,024 | 124,000 | 48,700 | 0.07 GB |
| 4,096 | 207,000 | 358,000 | 0.22 GB |

These are rough numbers. A few minutes later, the same card managed 27,700 with 256 rockets. The
memory is what the rockets, the network and its training take. PyTorch and the driver need some more.

## How real is it?

The simulator moves each ship as one rigid body in 3D. Its mass, centre of mass and inertia change
as fuel burns. Engines take time to respond and to swivel. Drag depends on how the ship meets the
air, and wind pushes it around.

Some things are simpler than on the real ship. The engines push along the centre line, although the
real ones sit about 1 m off it. The flaps move in pairs, so the ship never rolls. Drag does not
change near the speed of sound. Not simulated yet: the catch by the tower.

Every number is in [starship_v3.yaml](starship_rl/sim/starship_v3.yaml), labelled `published` (SpaceX
states it), `estimate` (someone outside SpaceX does) or `assumption`. SpaceX publishes the ship's size
and engine thrust, but not its landing mass, centre of mass or fuel left. **About the numbers** on
the 3D page shows the whole list. To try other values, copy the file, edit it and train with
`--vehicle my_ship.yaml`.

## Other RL libraries

The same task is available as a [Gymnasium](https://gymnasium.farama.org) vector environment:

```python
from starship_rl.gym import StarshipVectorEnv  # needs: pip install gymnasium

envs = StarshipVectorEnv(num_envs=256, challenge=1)
obs, info = envs.reset(seed=0)
obs, reward, terminated, truncated, info = envs.step(envs.action_space.sample())
```

## Changing the playground itself

```bash
pip install -e ".[dev]"
python -m pytest -m "not slow"    # about two minutes; the slow tests train PPO for real
ruff check . && ruff format .
```

| Folder | What is in it |
|---|---|
| `starship_rl/sim` | Physics and the rocket's numbers |
| `starship_rl/envs` | Challenges, rewards, and the rules for a landing |
| `starship_rl/agents` | The starter agents |
| `starship_rl/training` | The training loop, saved versions and recordings |
| `starship_rl/server`, `starship_rl/viewer` | The 3D page and the small server behind it |

The 3D page uses [three.js](https://threejs.org), which is included with its licence. Its tests need
Google Chrome.

## Licence

This project is under the [MIT licence](LICENSE), so you may use, change and share it. The included
three.js has [its own MIT licence](starship_rl/viewer/vendor/three-LICENSE.txt).
