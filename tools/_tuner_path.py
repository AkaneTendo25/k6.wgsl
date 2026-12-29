"""Locate the optional local PyTorch reference repository for parity checks."""
import os
from pathlib import Path


def tuner_root() -> Path:
    env = os.environ.get("K6_TUNER_DIR")
    if env:
        p = Path(env).expanduser().resolve()
        if p.is_dir():
            return p
        raise RuntimeError(f"K6_TUNER_DIR does not exist: {p}")
    sibling = Path(__file__).resolve().parents[2] / "kandinsky6-tuner"
    if sibling.is_dir():
        return sibling
    raise RuntimeError(
        "PyTorch parity oracle requires a local kandinsky6-tuner checkout. "
        "Set K6_TUNER_DIR=/path/to/kandinsky6-tuner."
    )
