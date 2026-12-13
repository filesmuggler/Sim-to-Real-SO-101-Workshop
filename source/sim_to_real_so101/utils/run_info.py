# SPDX-License-Identifier: Apache-2.0
"""What a run needs to be reproducible: the code version, package versions and GPU, and the exact command.

Used by the scripts that write datasets (lerobot_eval.py, ik_pick_place_agent.py) to record each invocation in
the dataset's ``meta/``.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path


def code_version():
    """`git describe --dirty` of this repo, else $SIM2REAL_CODE_VERSION, else None.

    The Isaac container mounts only source/, outputs/ and datasets/, so there is no .git inside it. Pass the
    version from the host instead: docker exec -e SIM2REAL_CODE_VERSION=$(git describe --always --dirty) ...
    """
    repo = Path(__file__).resolve().parents[3]
    try:
        out = subprocess.run(
            ["git", "-c", f"safe.directory={repo}", "-C", str(repo), "describe", "--always", "--dirty", "--abbrev=12"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return os.environ.get("SIM2REAL_CODE_VERSION")


def package_versions():
    versions = {"python": sys.version.split()[0]}
    for name in ("isaaclab", "isaacsim", "lerobot", "torch"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def gpu_name():
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001 (only informative)
        return None


def run_record(args, **resolved) -> dict:
    """One JSON-able record of this invocation: command, every argument value, ``resolved`` values, versions."""
    return {
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": shlex.join(["python", *sys.argv]),
        "args": {k: v for k, v in sorted(vars(args).items()) if isinstance(v, (str, int, float, bool, list, type(None)))},
        "resolved": resolved,
        "code_version": code_version(),
        "packages": package_versions(),
        "gpu": gpu_name(),
    }
