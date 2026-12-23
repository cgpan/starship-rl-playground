"""What this computer can train on: its processor (CPU) and perhaps a graphics card (GPU)."""

from __future__ import annotations

import sys

import torch
from torch import Tensor


def available_devices() -> list[str]:
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    if torch.backends.mps.is_available():
        devices.append("mps")
    return devices


def device_name(device: str) -> str:
    if device.startswith("cuda"):
        return torch.cuda.get_device_name(device)
    return "Apple GPU" if device == "mps" else "CPU"


def why_no_gpu() -> str:
    """What keeps PyTorch from using a graphics card here, and what to do about it."""
    if torch.backends.mps.is_built():
        return "PyTorch finds no Apple GPU that it can use here."
    if torch.version.cuda is None:
        fix = (
            "run install.bat in the playground's folder. It sets up the right one"
            if sys.platform == "win32"
            else "run: pip uninstall -y torch && pip install torch"
        )
        return (
            f"This PyTorch ({torch.__version__}) was made for CPUs only. If this computer has an "
            f"NVIDIA card, {fix}."
        )
    return (
        f"This PyTorch ({torch.__version__}) works with NVIDIA cards but finds none. If this "
        "computer has one, update its driver: https://www.nvidia.com/drivers"
    )


class DeviceError(Exception):
    """A graphics card that cannot be trusted with a neural network."""


def check_device(device: str) -> None:
    """Make sure that one neural network layer gives the same numbers as on the CPU.

    PyTorch 2.16 leaves out the bias on some Macs with macOS 26, and agents would then learn
    nonsense without any error. See https://github.com/pytorch/pytorch/issues/188438
    """
    if not torch.allclose(_layer_on(device), _layer_on("cpu"), atol=1e-3):
        raise DeviceError(
            f"PyTorch {torch.__version__} gets neural networks wrong on this "
            f"{device_name(device)}. Another version of PyTorch may work. The CPU does."
        )


def _layer_on(device: str) -> Tensor:
    generator = torch.Generator().manual_seed(0)
    sizes = {"input": (8, 14), "weight": (64, 14), "bias": (64,)}
    numbers = {name: torch.randn(size, generator=generator) for name, size in sizes.items()}
    layer = torch.nn.functional.linear(**{name: n.to(device) for name, n in numbers.items()})
    return layer.cpu()


def wait_for(device: str) -> None:
    """Wait until the device has done everything it was asked to."""
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def forget_memory_used(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def memory_used(device: str) -> int | None:
    """Bytes at the busiest moment since forget_memory_used(), or None if it can't be measured."""
    if device.startswith("cuda"):
        return torch.cuda.max_memory_reserved()
    if device == "mps":
        return torch.mps.driver_allocated_memory()
    return None
