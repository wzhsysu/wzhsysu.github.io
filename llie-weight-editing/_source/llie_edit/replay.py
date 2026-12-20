"""Apply the recorded, per-input weight edits to a user-supplied PyTorch model."""

from contextlib import contextmanager
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def digest(array):
    """Hash a contiguous tensor in its native dtype and row-major order."""
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def make_delta(before, after):
    """Return a lossless difference, without including the original checkpoint."""
    if before.shape != after.shape or before.dtype != after.dtype:
        raise ValueError("Tensor shape or dtype changed")
    delta = after.astype(np.float64) - before.astype(np.float64)
    if not np.array_equal((before + delta).astype(before.dtype), after):
        raise ValueError("Cannot encode this difference exactly")
    return delta


def reconstruct(start, delta, metadata):
    """Fail closed on a different checkpoint or a damaged delta."""
    if start.shape != delta.shape or digest(start) != metadata["start"]:
        raise ValueError("Parameter does not match the original checkpoint")
    edited = (start.astype(np.float64) + delta).astype(start.dtype)
    if digest(edited) != metadata["edited"]:
        raise ValueError("Edited parameter checksum failed")
    return edited


class Replay:
    """Read a model archive. No pickle, training, or network access is needed."""

    def __init__(self, archive):
        self.path = Path(archive)
        with ZipFile(self.path) as z:
            self.index = json.loads(z.read("index.json"))
        if self.index["format"] != 1:
            raise ValueError("Unknown edit archive")

    @contextmanager
    def apply(self, network, rgb):
        """Temporarily edit a checkpoint for this exact RGB input and restore it on exit."""
        import torch

        if network.training:
            raise ValueError("Call network.eval() first")
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError("Expected an H x W x 3 uint8 RGB array")
        key = digest(rgb)
        record = self.index["images"].get(key)
        if record is None or list(rgb.shape) != record["shape"]:
            raise ValueError("This input was not part of the benchmark")
        pending = []
        with ZipFile(self.path) as z:
            for name, meta in record["parameters"].items():
                p = network.get_parameter(name)
                delta = np.load(io.BytesIO(z.read(meta["entry"])), allow_pickle=False)
                edited = reconstruct(p.detach().cpu().numpy(), delta, meta)
                pending.append((p, p.detach().clone(), torch.from_numpy(edited)))
        with torch.inference_mode():
            try:
                for param, _, value in pending:
                    param.copy_(value)
                yield record["output"]
            finally:
                for param, saved, _ in pending:
                    param.copy_(saved)
