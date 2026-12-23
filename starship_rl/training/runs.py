"""The folder each training run is kept in.

runs/my_agent-1/
    run.json          settings and status
    agent.py          a copy of your file as it was when training started
    vehicle.yaml      a copy of the rocket's numbers
    updates.jsonl     one line each time your agent learned
    versions.jsonl    one line per saved version of the policy, with its score
    policies/0007.pt  what version 7 knew
    replays/0007.bin.gz   how version 7 flew
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from collections.abc import Callable
from pathlib import Path

import torch


class RunFolder:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    @classmethod
    def create(cls, root: Path, name: str, agent_file: Path, vehicle_file: Path, settings: dict):
        run = cls(root / name)
        run.path.mkdir(parents=True)
        (run.path / "policies").mkdir()
        (run.path / "replays").mkdir()
        shutil.copyfile(agent_file, run.agent_file)
        shutil.copyfile(vehicle_file, run.vehicle_file)
        run.update_info(name=name, started=time.time(), status="training", **settings)
        return run

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def agent_file(self) -> Path:
        return self.path / "agent.py"

    @property
    def vehicle_file(self) -> Path:
        return self.path / "vehicle.yaml"

    # ------------------------------------------------------------ run.json

    def info(self) -> dict:
        file = self.path / "run.json"
        info = json.loads(_patiently(lambda: file.read_text(encoding="utf-8")))
        if "level" in info:  # what the first runs called it
            info["challenge"] = info.pop("level")
        return info

    def update_info(self, **changes) -> dict:
        file = self.path / "run.json"
        info = self.info() if file.exists() else {}
        info.update(changes)
        _write_whole(file, json.dumps(info, indent=2).encode())
        return info

    # ------------------------------------------------------------ versions

    def add_version(self, number: int, line: dict, replay: bytes, policy: dict) -> None:
        torch.save(policy, self.policy_file(number))
        _write_whole(self.replay_file(number), replay)
        # Written last, so a version is only listed once its files are complete.
        _append_line(self.path / "versions.jsonl", {"version": number, **line})

    def add_update(self, line: dict) -> None:
        _append_line(self.path / "updates.jsonl", line)

    def versions(self) -> list[dict]:
        return _read_lines(self.path / "versions.jsonl")

    def updates(self) -> list[dict]:
        return _read_lines(self.path / "updates.jsonl")

    def policy_file(self, number: int) -> Path:
        return self.path / "policies" / f"{number:04d}.pt"

    def replay_file(self, number: int, wind: float | None = None) -> Path:
        extra = "" if wind is None else f"-wind{wind:g}"
        return self.path / "replays" / f"{number:04d}{extra}.bin.gz"

    def load_policy(self, number: int, device="cpu") -> dict:
        return torch.load(self.policy_file(number), map_location=device, weights_only=True)

    def save_replay(self, number: int, wind: float, replay: bytes) -> None:
        _write_whole(self.replay_file(number, wind), replay)


def list_runs(root: Path) -> list[RunFolder]:
    """Every run under ``root``, newest first."""
    runs = [RunFolder(p.parent) for p in Path(root).glob("*/run.json")]
    return sorted(runs, key=lambda run: run.info().get("started", 0), reverse=True)


def new_name(root: Path, stem: str) -> str:
    """The first free name of the form my_agent-1, my_agent-2, ..."""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_") or "agent"
    taken = {p.name for p in Path(root).glob(f"{stem}-*")}
    number = 1
    while f"{stem}-{number}" in taken:
        number += 1
    return f"{stem}-{number}"


def _write_whole(file: Path, data: bytes) -> None:
    """Write a file so that readers see the old one or the new one, never half of it."""
    partial = file.with_name(file.name + ".part")
    partial.write_bytes(data)
    _patiently(lambda: os.replace(partial, file))


def _patiently(action: Callable):
    """Windows refuses for a moment while somebody else has the file open, so try for a second."""
    for _ in range(20):
        try:
            return action()
        except PermissionError:
            time.sleep(0.05)
    return action()


def _append_line(file: Path, line: dict) -> None:
    with open(file, "a", encoding="utf-8") as out:
        out.write(json.dumps(line) + "\n")


def _read_lines(file: Path) -> list[dict]:
    if not file.exists():
        return []
    lines = file.read_text(encoding="utf-8").splitlines(keepends=True)
    # The last line may still be on its way to disk.
    return [json.loads(line) for line in lines if line.endswith("\n")]
