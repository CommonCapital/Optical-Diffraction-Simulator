"""Configuration loading, result files and run provenance."""

from __future__ import annotations

import csv
import json
import os
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np
import yaml

from .grid import Grid
from .propagation import Field

_NUM = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")


def _coerce_numbers(obj):
    """PyYAML (YAML 1.1) reads ``532e-9`` as a string; convert such strings."""
    if isinstance(obj, dict):
        return {k: _coerce_numbers(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_coerce_numbers(v) for v in obj]
    if isinstance(obj, str) and _NUM.match(obj.strip()):
        return float(obj)
    return obj


def load_config(path: str | os.PathLike) -> dict:
    """Read a YAML config, converting numeric strings such as ``532e-9``."""
    with open(path) as fh:
        return _coerce_numbers(yaml.safe_load(fh))


def git_commit(path: str | os.PathLike = ".") -> str:
    """Current Git commit hash, ``+dirty`` if modified, or ``"unversioned"``."""
    try:
        h = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=path, capture_output=True, text=True, check=True
        ).stdout.strip()
        return h + ("+dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unversioned"


def run_metadata(config: dict, seed: int | None = None) -> dict:
    """Provenance record: config, commit, seed, versions, hardware, timestamp."""
    import matplotlib
    import scipy

    return {
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(Path(__file__).resolve().parent),
        "seed": seed,
        "config": config,
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "h5py": h5py.__version__,
        },
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
        },
    }


def save_field_h5(
    path: str | os.PathLike,
    field: Field,
    input_field: np.ndarray | None = None,
    input_grid: Grid | None = None,
    attrs: dict | None = None,
) -> None:
    """Write a field (and optionally the input) to HDF5 with SI coordinate axes."""
    with h5py.File(path, "w") as f:
        g = f.create_group("output")
        g.create_dataset("U", data=field.U, compression="gzip")
        g.create_dataset("x", data=field.grid.x)
        g.create_dataset("y", data=field.grid.y)
        g.attrs.update(
            {
                "wavelength_m": field.wavelength,
                "z_m": field.z,
                "method": field.method,
                "units": "SI; arrays indexed [y, x]",
            }
        )
        if input_field is not None and input_grid is not None:
            gi = f.create_group("input")
            gi.create_dataset("U", data=input_field, compression="gzip")
            gi.create_dataset("x", data=input_grid.x)
            gi.create_dataset("y", data=input_grid.y)
        for k, v in (attrs or {}).items():
            f.attrs[k] = v if isinstance(v, (int, float, str)) else json.dumps(v)


def load_field_h5(path: str | os.PathLike) -> dict:
    """Read the arrays written by :func:`save_field_h5`."""
    with h5py.File(path, "r") as f:
        out = {
            "U": f["output/U"][()],
            "x": f["output/x"][()],
            "y": f["output/y"][()],
            **dict(f["output"].attrs),
        }
        if "input" in f:
            out["input_U"] = f["input/U"][()]
    return out


def save_metrics_csv(path: str | os.PathLike, rows: list[dict]) -> None:
    """Write a list of flat dictionaries as CSV (union of keys as header)."""
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def save_json(path: str | os.PathLike, data: dict) -> None:
    """Write JSON, converting numpy scalars."""

    def default(o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, Grid):
            return o.__dict__
        return str(o)

    with open(path, "w") as fh:
        json.dump(data, fh, indent=2, default=default)
