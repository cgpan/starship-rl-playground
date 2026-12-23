"""Packs recorded flights into a small file the 3D viewer can read.

Layout, before gzip: a 4-byte header length, a JSON header, padding to an even length, then every
number as a 16-bit integer. Multiply an integer by its channel's scale to get the value back.
"""

from __future__ import annotations

import gzip
import json
import struct

import numpy as np

from .flights import CHANNELS, Flights


def pack(flights: Flights, **extra) -> bytes:
    """Turn flights into a gzipped replay. ``extra`` goes into the header as it is."""
    largest = np.abs(flights.frames).max(axis=(1, 2))
    scales = np.maximum(largest, 1e-6) / 32767
    numbers = np.rint(flights.frames / scales[:, None, None]).astype("<i2")
    header = {
        "channels": [{"name": n, "scale": float(s)} for n, s in zip(CHANNELS, scales, strict=True)],
        "rockets": int(numbers.shape[1]),
        "frames": int(numbers.shape[2]),
        "step_time": flights.step_time,
        "end_frame": flights.end_frame.tolist(),
        "outcome": flights.outcome.tolist(),
        "touched": flights.touched.tolist(),
        "wind": np.round(flights.wind, 2).tolist(),
        "score": flights.score(),
        **extra,
    }
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 4)
    return gzip.compress(struct.pack("<I", len(text)) + text + numbers.tobytes(), compresslevel=5)


def unpack(data: bytes) -> tuple[dict, np.ndarray]:
    """The header, and [channels, rockets, frames] values."""
    raw = gzip.decompress(data)
    (length,) = struct.unpack_from("<I", raw)
    header = json.loads(raw[4 : 4 + length])
    shape = (len(header["channels"]), header["rockets"], header["frames"])
    numbers = np.frombuffer(raw, dtype="<i2", offset=4 + length).reshape(shape)
    scales = np.array([c["scale"] for c in header["channels"]])
    return header, numbers * scales[:, None, None]
