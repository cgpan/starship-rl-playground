"""The ``starship`` command."""

from __future__ import annotations

import argparse
import shutil
import sys
import textwrap
import webbrowser
from pathlib import Path

import torch

from . import __version__
from .envs import OUTCOMES, Challenge, all_challenges, get_challenge
from .server import ViewerServer
from .sim import Vehicle
from .training.agent_file import AgentError, AgentFile, Task, load_agent_file, policy
from .training.devices import (
    DeviceError,
    available_devices,
    check_device,
    device_name,
    why_no_gpu,
)
from .training.flights import fly
from .training.runs import RunFolder, list_runs, new_name
from .training.trainer import (
    SCORE_SEED,
    Reflyer,
    Settings,
    Trainer,
    Trial,
    make_env,
    try_device,
)

STARTERS = {
    "ppo": ("ppo.py", "a complete PPO agent to change"),
    "pilot": ("pilot.py", "hand-written rules, no learning"),
    "random": ("random_agent.py", "random actions, the floor to beat"),
}
MOST_ROCKETS = 16384
READY_FOR_MORE = 0.9  # share of landings that earns a hint about the next challenge


def main(arguments: list[str] | None = None) -> int:
    options = _parser().parse_args(arguments)
    try:
        return options.run(options) or 0
    except (AgentError, DeviceError) as problem:
        print(f"\n{problem}", file=sys.stderr)
        return 1
    except (FileNotFoundError, ValueError) as problem:
        # Mistakes in the user's own file deserve the full traceback. Ours get one line.
        if _came_from_user_code(problem):
            raise
        print(f"\n{problem}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nBye.")
        return 0


# ---------------------------------------------------------------- starship train


def train(options) -> None:
    file = load_agent_file(options.agent)
    vehicle = Vehicle(options.vehicle)
    starting_point = _find_version(options.runs, options.start_from) if options.start_from else None
    learned = starting_point[0].info()["challenge"] if starting_point else 1
    challenge = get_challenge(options.challenge or learned)
    if starting_point:
        _check_it_fits(options.start_from, get_challenge(learned), challenge)
    settings = Settings(
        challenge=challenge.number,
        envs=options.envs or challenge.training["envs"],
        updates=challenge.training["updates"] if options.updates is None else options.updates,
        versions=options.versions,
        flights=options.show,
        seed=options.seed,
        wind=options.wind,
    )
    _choose_device_and_size(options, settings, file, vehicle)

    name = options.name or new_name(options.runs, file.path.stem)
    if (options.runs / name).exists():
        raise ValueError(f"There is already a run called {name}. Choose another --name.")
    run = RunFolder.create(options.runs, name, file.path, vehicle.path, _describe(settings, file))
    trainer = Trainer(file, settings, run, vehicle)
    if starting_point:
        source, version = starting_point
        trainer.start_from(source.load_policy(version, settings.device))
        run.update_info(started_from=f"{source.name}:{version}")

    print(f"\nChallenge {challenge.number}: {challenge.name}")
    print(_wrapped(challenge.goal) + "\n")
    if settings.updates and not file.can_learn:
        print(f"{file.path.name} has no learn() method, so it flies once without training.")
    training = settings.updates and file.can_learn
    size = f"{settings.envs:,} rockets" if training else f"{settings.flights:,} flights"
    print(f"{size} on the {device_name(settings.device)}. Saving to {run.path}")
    if training and not starting_point and "after" in challenge.training:
        print(
            f"Tip: this one is hard to learn from nothing. Train on Challenge "
            f"{challenge.training['after']} first, then add --start-from and the name of that run."
        )
    server = _serve(options, current=name, training=name)

    def show(version: dict) -> None:
        print(_version_row(version), flush=True)

    print("\n" + VERSION_HEADINGS)
    status = "finished"
    try:
        trainer.train(on_version=show, between_updates=server.work if server else lambda: None)
    except KeyboardInterrupt:
        status = "stopped"
        print("\nStopping here and saving where it got to.")
    except BaseException:
        run.update_info(status="failed")
        raise
    info = trainer.finish(status)
    if server:
        server.training = None
    if info["updates_done"]:
        best = next(v for v in run.versions() if v["version"] == info["best_version"])
        landed = f"{best['score']['landed']:.1%} of its {best['score']['flights']} flights"
        print(
            f"\nTrained for {_duration(info['training_seconds'])}. "
            f"Best version: {best['version']}, which landed {landed}."
        )
    print(f"To check it on new starts:  starship score {name}")
    if info["updates_done"] and best["score"]["landed"] >= READY_FOR_MORE:
        if command := _next_challenge(options.agent, challenge, name):
            print(f"For the next challenge:     {command}")
    _keep_serving(server)


def fly_once(options) -> None:
    """Show how an agent flies as it is, with no training."""
    options.updates, options.versions, options.start_from = 0, 1, None
    options.envs, options.vram_budget, options.device = 1, None, "cpu"
    train(options)


VERSION_HEADINGS = "version  decisions   landed  touchdown  fuel left   reward"


def _version_row(version: dict) -> str:
    score = version["score"]
    speed, fuel = score["touchdown_speed"], score["fuel_left"]
    return (
        f"{version['version']:7d}  {_short(version['decisions']):>9}  {score['landed']:7.0%}  "
        + (f"{speed:5.1f} m/s  " if speed is not None else "        -  ")
        + (f"{fuel:7.1f} t  " if fuel is not None else "        -  ")
        + f"{score['reward']:7.1f}"
    )


def _next_challenge(agent: str, challenge: Challenge, run: str) -> str | None:
    """The command that carries on from this run, if there is a harder challenge."""
    following = all_challenges().get(challenge.number + 1)
    if following is None:
        return None
    carry_on = f" --start-from {run}" if _interface(following) == _interface(challenge) else ""
    return f"starship train {agent} --challenge {following.number}{carry_on}"


def _interface(challenge: Challenge) -> tuple:
    """What a policy depends on: the readings, their scales and the controls."""
    return list(challenge.senses.items()), list(challenge.controls)


def _check_it_fits(name: str, before: Challenge, now: Challenge) -> None:
    """A policy can only move on to a challenge with the same readings and controls."""
    if _interface(before) == _interface(now):
        return
    fits = [c for c in all_challenges().values() if _interface(c) == _interface(now)]
    raise ValueError(
        f"{name} learned Challenge {before.number}, with {len(before.senses)} readings and "
        f"{len(before.controls)} controls. Challenge {now.number} has {len(now.senses)} and "
        f"{len(now.controls)}, so what it learned does not fit. Leave out --start-from, or start "
        f"from a run of Challenge {' or '.join(str(c.number) for c in fits)}."
    )


def _choose_device_and_size(options, settings: Settings, file: AgentFile, vehicle) -> None:
    """Settle on a device, and on a number of rockets if a memory budget was given."""
    devices = [options.device] if options.device != "auto" else available_devices()
    unknown = [d for d in devices if d.split(":")[0] not in available_devices()]
    if unknown:
        raise ValueError(
            f"PyTorch has no usable {unknown[0]} device here, only: "
            f"{', '.join(available_devices())}. {why_no_gpu()}"
        )
    if options.vram_budget is not None:
        if options.envs:
            raise ValueError("Use either --envs or --vram-budget, not both.")
        gpus = [d for d in devices if d != "cpu"]
        if not gpus:
            raise ValueError(f"--vram-budget needs a GPU. {why_no_gpu()}")
        settings.device = gpus[0]
        settings.envs = _rockets_within(options.vram_budget, settings, file, vehicle)
        return
    if len(devices) == 1:
        settings.device = devices[0]
        check_device(settings.device)
        return
    print(f"Trying your agent with {settings.envs:,} rockets on each device ...")
    trials = []
    for device in devices:
        settings.device = device
        try:
            trials.append(try_device(file, settings, vehicle))
        except (DeviceError, RuntimeError, TypeError) as problem:
            if device == "cpu":  # so it is not about the device
                raise
            # For example out of memory, or an operation that Apple GPUs do not have.
            print(f"  {device_name(device)}: left out, because {str(problem).splitlines()[0]}")
            continue
        print("  " + _trial_row(trials[-1]))
    settings.device = max(trials, key=lambda t: t.decisions_per_second).device


def _rockets_within(budget: float, settings: Settings, file: AgentFile, vehicle) -> int:
    """The largest power of two whose training fits in ``budget`` GB."""
    print(f"Looking for the most rockets that fit in {budget:g} GB ...")
    fits = None
    count = 64
    while count <= MOST_ROCKETS:
        settings.envs = count
        try:
            trial = try_device(file, settings, vehicle, timing=0)  # only the memory matters
        except torch.OutOfMemoryError:
            break
        print("  " + _trial_row(trial))
        if trial.memory is not None and trial.memory > budget * 1e9:
            break
        fits = count
        count *= 2
    if fits is None:
        raise ValueError(f"Even 64 rockets need more than {budget:g} GB. Try a larger budget.")
    return fits


def _trial_row(trial: Trial) -> str:
    memory = f", {trial.memory / 1e9:.2f} GB" if trial.memory else ""
    return (
        f"{device_name(trial.device)}, {trial.envs:,} rockets: "
        f"{_short(trial.decisions_per_second)} decisions per second{memory}"
    )


def _describe(settings: Settings, file: AgentFile) -> dict:
    return {
        "agent": file.path.name,
        "challenge": settings.challenge,
        "envs": settings.envs,
        "updates": settings.updates if file.can_learn else 0,
        "flights": settings.flights,
        "seed": settings.seed,
        "wind": settings.wind,
        "device": settings.device,
        "device_name": device_name(settings.device),
        "custom_reward": file.reward is not None,
        "made_with": __version__,
    }


# ---------------------------------------------------------------- starship watch


def watch(options) -> None:
    if options.name:
        current = _find_run(options.runs, options.name).name
    else:
        runs = list_runs(options.runs)
        if not runs:
            raise ValueError(
                f"There are no runs in {options.runs} yet. Start one with: "
                "starship train my_agent.py"
            )
        current = runs[0].name
    options.no_view = False
    _keep_serving(_serve(options, current=current))


def _serve(options, current: str, training: str | None = None) -> ViewerServer | None:
    if options.no_view:
        return None
    server = ViewerServer(options.runs, current=current, port=options.port)
    server.training = training
    server.start()
    print(f"Watch it at {server.url}")
    if not options.no_browser:
        webbrowser.open(server.url)
    return server


def _keep_serving(server: ViewerServer | None) -> None:
    if server is None:
        return
    print(f"\nThe viewer stays open at {server.url}. Press Ctrl+C to close it.")
    while True:
        server.work(wait=0.5)


# ---------------------------------------------------------------- starship score


def score(options) -> None:
    """Fly many starts that were never used for training or for the scores in the viewer."""
    if options.agent.endswith(".py"):
        file, settings = load_agent_file(options.agent), Settings(challenge=options.challenge)
        env = make_env(file, settings, options.flights, Vehicle(), seed=0)
        starts = env.sample_starts(options.flights, SCORE_SEED + 1 + options.seed)
        flights = fly(env, policy(file.create(Task.of(env)), explore=False), starts)
        title = options.agent
    else:
        run, version = _find_version(options.runs, options.agent)
        reflyer = Reflyer(run, load_agent_file(run.agent_file))
        seed = SCORE_SEED + 1 + options.seed
        flights = reflyer.fly(version, options.wind, options.flights, seed=seed)
        title = f"{run.name}, version {version}"
    result = flights.score()
    wind = f", {options.wind:g} m/s wind" if options.wind else ""
    print(f"\n{title}: {options.flights:,} new starts{wind}")
    for name, count in result["outcomes"].items():
        if count or name == OUTCOMES[1]:
            print(f"  {name:<20} {count:6,}  {count / options.flights:6.1%}")
    if result["touchdown_speed"] is not None:
        print(f"  Average touchdown speed {result['touchdown_speed']:.1f} m/s")
    if result["fuel_left"] is not None:
        print(f"  Average fuel left after landing {result['fuel_left']:.1f} t")


# ---------------------------------------------------------------- The small commands


def new(options) -> None:
    target = Path(options.file)
    if target.suffix != ".py":
        target = target.with_name(target.name + ".py")
    if target.exists():
        raise ValueError(f"{target} already exists, so I left it alone. Pick another name.")
    source = Path(__file__).parent / "agents" / STARTERS[options.starter][0]
    shutil.copyfile(source, target)
    command = "train" if options.starter == "ppo" else "fly"
    print(f"Wrote {target}: {STARTERS[options.starter][1]}.")
    print(f"Next: starship {command} {target}")


def challenges(options) -> None:
    """The list of challenges, or everything about one of them."""
    chosen = [get_challenge(options.number)] if options.number else all_challenges().values()
    for challenge in chosen:
        print(f"\nChallenge {challenge.number}: {challenge.name}")
        print(_wrapped(challenge.goal))
        print(f"  Teaches: {challenge.teaches}")
        print(f"  Agent: {len(challenge.senses)} readings, {len(challenge.controls)} controls")
    if not options.number:
        print("\nTo see the readings and controls of one, add its number:  starship challenges 3")
        return
    print(_wrapped(f"Simpler than the real ship: {challenge.simplified}"))
    print("\n  act() returns one column for each control, from -1 to 1:")
    for i, (name, meaning) in enumerate(challenge.controls.items()):
        print(f"    {i:2d}  {name:<12} {meaning}")
    print("\n  obs has one column for each reading, divided by the number shown:")
    for i, (name, scale) in enumerate(challenge.senses.items()):
        print(f"    {i:2d}  {name:<12} / {scale:<5g} {challenge.sense_notes[name]}")
    limits = challenge.landing_limits
    print()
    print(
        _wrapped(
            f"A landing: at most {limits['falling_speed']:g} m/s down, "
            f"{limits['sideways_speed']:g} m/s sideways, {limits['tilt']:g} degrees of tilt, "
            f"{limits['spin']:g} degrees/s of spin and {limits['distance']:g} m from the centre."
        )
    )


def benchmark(options) -> None:
    """How fast this computer trains the PPO starter, and how much GPU memory that takes."""
    file = load_agent_file(Path(__file__).parent / "agents" / STARTERS["ppo"][0])
    vehicle = Vehicle()
    print("Training speed with the PPO starter on Challenge 1\n")
    print(f"{'device':<34}{'rockets':>8}{'decisions/s':>14}{'x real time':>13}{'GPU memory':>12}")
    for device in available_devices():
        for envs in options.envs:
            try:
                trial = try_device(file, Settings(envs=envs, device=device), vehicle)
            except (DeviceError, torch.OutOfMemoryError) as problem:
                print(f"{device_name(device):<34}{envs:>8,}  {str(problem).splitlines()[0]}")
                break
            memory = f"{trial.memory / 1e9:.2f} GB" if trial.memory else "-"
            print(
                f"{device_name(device):<34}{envs:>8,}{_short(trial.decisions_per_second):>14}"
                f"{trial.decisions_per_second / 10:>13,.0f}{memory:>12}",
                flush=True,
            )
    if available_devices() == ["cpu"]:
        print(f"\n{why_no_gpu()}")


# ---------------------------------------------------------------- Helpers


def _find_run(root: Path, name: str) -> RunFolder:
    """A run by its name, or by the path to its folder."""
    for run in list_runs(root):
        if run.name == Path(name).name:
            return run
    names = ", ".join(run.name for run in list_runs(root)[:8]) or "none yet"
    raise ValueError(f"There is no run called {name} in {root}. Runs: {names}")


def _find_version(root: Path, text: str) -> tuple[RunFolder, int]:
    """Read ``my_agent-1`` (its best version) or ``my_agent-1:7``."""
    name, _, number = text.partition(":")
    run = _find_run(root, name)
    versions = [v["version"] for v in run.versions()]
    if not number:
        return run, run.info().get("best_version", versions[-1])
    if not number.isdigit() or int(number) not in versions:
        raise ValueError(f"{run.name} has versions {versions[0]} to {versions[-1]}, not {number}.")
    return run, int(number)


def _came_from_user_code(problem: BaseException) -> bool:
    """True if any step of the traceback is in an agent file rather than in this package."""
    here = Path(__file__).resolve().parent
    step = problem.__traceback__
    while step:
        if step.tb_frame.f_globals.get("__name__", "").startswith("starship_agent_"):
            return not Path(step.tb_frame.f_code.co_filename).resolve().is_relative_to(here)
        step = step.tb_next
    return False


def _wrapped(text: str) -> str:
    return textwrap.fill(text, 100, initial_indent="  ", subsequent_indent="  ")


def _short(number: float) -> str:
    """1234567 as 1.23M."""
    for size, letter in ((1e6, "M"), (1e3, "K")):
        if number >= size:
            return f"{number / size:.3g}{letter}"
    return f"{number:.0f}"


def _duration(seconds: float) -> str:
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes} min {seconds} s" if minutes else f"{seconds} s"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="starship",
        description="Practice reinforcement learning by landing a simulated Starship.",
    )
    parser.add_argument("--version", action="version", version=f"starship {__version__}")
    commands = parser.add_subparsers(required=True, metavar="command")

    def command(name, function, text):
        sub = commands.add_parser(name, help=text, description=text)
        sub.set_defaults(run=function)
        return sub

    def number(low, kind=int):
        def read(text):
            value = kind(text)
            if not value >= low:
                raise argparse.ArgumentTypeError(f"should be at least {low}")
            return value

        read.__name__ = "number"
        return read

    def shared(sub, viewing=True):
        sub.add_argument("--runs", type=Path, default=Path("runs"), help="where runs are kept")
        if viewing:
            sub.add_argument("--port", type=int, help="port for the viewer (default: a free one)")
            sub.add_argument("--no-browser", action="store_true", help="don't open the browser")

    def flying(sub):
        sub.add_argument("agent", help="your Python file")
        sub.add_argument("--challenge", type=int, help="which one, 1 to 4 (default: 1)")
        sub.add_argument("--seed", type=int, default=0, help="change it for different luck")
        sub.add_argument("--wind", type=number(0, float), default=0.0, help="strongest wind, m/s")
        sub.add_argument("--show", type=number(1), default=256, help="rockets to score and show")
        sub.add_argument("--name", help="name of the run (default: the file's name and a number)")
        sub.add_argument("--vehicle", type=Path, help="your own copy of starship_v3.yaml")
        sub.add_argument("--no-view", action="store_true", help="train without the 3D viewer")
        shared(sub)

    sub = command("train", train, "Train the agent in your Python file and watch it learn.")
    flying(sub)
    enough = "(default: what the challenge needs)"
    sub.add_argument("--envs", type=number(1), help=f"rockets training at once {enough}")
    sub.add_argument("--updates", type=number(1), help=f"times your agent learns {enough}")
    sub.add_argument("--versions", type=number(1), default=24, help="versions to save on the way")
    sub.add_argument("--device", default="auto", help="auto, cpu, cuda or mps (default: fastest)")
    sub.add_argument(
        "--vram-budget", type=number(0, float), metavar="GB",
        help="use as many rockets as fit in this much GPU memory",
    )  # fmt: skip
    sub.add_argument("--start-from", metavar="RUN[:VERSION]", help="continue from a saved version")

    flying(command("fly", fly_once, "Watch an agent fly as it is, without training."))

    sub = command("watch", watch, "Open the viewer on runs you already have.")
    sub.add_argument("name", nargs="?", help="run to open (default: the newest)")
    shared(sub)

    sub = command("score", score, "Test a trained run, or an agent file, on new starts.")
    sub.add_argument("agent", metavar="RUN[:VERSION] or FILE", help="default version: the best one")
    sub.add_argument("--flights", type=number(1), default=1000)
    sub.add_argument("--wind", type=number(0, float), default=0.0, help="steady wind, m/s")
    sub.add_argument("--seed", type=int, default=0, help="change it for other starts")
    sub.add_argument("--challenge", type=int, default=1, help="for agent files")
    shared(sub, viewing=False)

    sub = command("new", new, "Write a starter agent file for you to change.")
    sub.add_argument("file", help="for example my_agent.py")
    sub.add_argument(
        "--from", dest="starter", choices=STARTERS, default="ppo",
        help="; ".join(f"{name}: {text}" for name, (_, text) in STARTERS.items()),
    )  # fmt: skip

    sub = command("challenges", challenges, "List the challenges, or explain one of them.")
    sub.add_argument("number", type=int, nargs="?", help="show what your agent sees and controls")

    sub = command("benchmark", benchmark, "Measure training speed and GPU memory here.")
    sub.add_argument("--envs", type=number(1), nargs="+", default=[64, 256, 1024, 4096])
    return parser
