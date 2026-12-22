# SPDX-License-Identifier: Apache-2.0
"""Check a real dataset against the dataset standard and a sim dataset before merging or training on it.

- ``meta/info.json`` follows ``dataset_spec`` and can be merged with the reference dataset under LeRobot's merge rule
  (``dataset_spec.merge_problems``); for a finalized dataset LeRobot's own ``validate_all_metadata`` must accept the
  pair too. A raw session dataset still has LeRobot 0.6.1's metadata (``robot_type: so_follower``, its feature form);
  it is compared as ``finalize`` will write it.
- ``meta/scene_labels.jsonl`` has one line per episode, and each episode's task is its label's instruction.
- Every run record says both arms recorded in range units (``use_degrees`` false).
- Train and validation episodes never use a held-out cell; no episode is from the test split.
- A finalized dataset (no ``_raw`` suffix) has only kept episodes.
"""
from __future__ import annotations

import glob
import json
from collections import Counter
from pathlib import Path

from sim_to_real_so101.utils import dataset_spec as spec

from .grid import Grid
from .record import CONFIGS, LABELS, RUNS, read_labels

RAW_ROBOT_TYPE = "so_follower"  # what LeRobot 0.6.1's lerobot-record writes for the SO-101


def reference_info(ref: str) -> dict:
    """info.json of a local dataset folder or of a Hub dataset repo."""
    p = Path(ref)
    if (p / "meta" / "info.json").is_file():
        return json.loads((p / "meta" / "info.json").read_text())
    from huggingface_hub import hf_hub_download
    return json.loads(Path(hf_hub_download(ref, "meta/info.json", repo_type="dataset")).read_text())


def lerobot_merge_problem(root: Path, reference: str) -> str | None:
    """LeRobot's own merge check (``validate_all_metadata``) on this dataset and the reference, or None if it passes."""
    from lerobot.datasets.aggregate import validate_all_metadata
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    ref = Path(reference)
    ref_meta = (LeRobotDatasetMetadata(f"local/{ref.name}", root=ref) if (ref / "meta" / "info.json").is_file()
                else LeRobotDatasetMetadata(reference))
    try:
        validate_all_metadata([ref_meta, LeRobotDatasetMetadata(f"local/{root.name}", root=root)])
    except ValueError as e:
        return str(e)[:300]
    return None


def episode_tasks(root: Path) -> dict[int, list[str]]:
    import pyarrow.parquet as pq
    out = {}
    for f in sorted(glob.glob(str(root / "meta" / "episodes" / "*" / "*.parquet"))):
        for r in pq.read_table(f, columns=["episode_index", "tasks"]).to_pylist():
            out[int(r["episode_index"])] = list(r["tasks"])
    return out


def check_dataset(root, reference: str | None = None) -> tuple[list[str], dict]:
    root = Path(root)
    raw = root.name.endswith("_raw")
    problems = []
    info = json.loads((root / "meta" / "info.json").read_text())
    if raw:  # compare it as finalize will write it
        info = dict(info, robot_type=spec.ROBOT_TYPE if info.get("robot_type") == RAW_ROBOT_TYPE
                    else info.get("robot_type"), features=spec.standard_features(info.get("features") or {}))
    ref = reference_info(reference) if reference else None
    problems += spec.info_problems(info, ref)
    if reference and not raw:
        problem = lerobot_merge_problem(root, reference)
        if problem:
            problems.append(f"LeRobot refuses to merge it with {reference}: {problem}")

    labels = read_labels(root)
    n = info.get("total_episodes", 0)
    idx = [x["episode_index"] for x in labels]
    if sorted(idx) != list(range(n)):
        problems.append(f"{LABELS}: episode indices {sorted(idx)[:5]}... don't match the {n} episodes")
    tasks = episode_tasks(root)
    for x in labels:
        t = tasks.get(x["episode_index"])
        if t is not None and t != [x["instruction"]]:
            problems.append(f"episode {x['episode_index']}: task {t}, label says {x['instruction']!r}")
    if not raw and any(not x.get("keep") for x in labels):
        problems.append("finalized dataset still has episodes marked keep: false")

    runs_path = root / "meta" / RUNS
    runs = [json.loads(x) for x in runs_path.read_text().splitlines() if x.strip()] if runs_path.is_file() else []
    runs = [r for r in runs if "finalize" not in r]
    if not runs:
        problems.append(f"no run record in meta/{RUNS}")
    for r in runs:
        units = (r.get("resolved") or {}).get("use_degrees") or {}
        if units != {"follower": False, "leader": False}:
            problems.append(f"run {r.get('time_utc')}: use_degrees {units}, expected false for both arms")

    grids = {}
    for x in labels:
        if x.get("split") == "test":
            problems.append(f"episode {x['episode_index']} is from the test split")
        gname = x["layout_start"].get("grid")
        if gname not in grids:
            grids[gname] = {c.id for c in Grid.load(CONFIGS / f"{gname}.yaml").cells(held_out=True)}
        cells = [v["cell"] for v in x["layout_start"]["vials"] if v.get("cell")]
        bad = [c for c in cells if c in grids[gname]]
        if bad and x.get("split") in ("train", "val"):
            problems.append(f"episode {x['episode_index']} ({x['split']}) uses held-out cells {bad}")

    kept = [x for x in labels if x.get("keep")]
    report = {
        "root": str(root),
        "episodes": n,
        "kept": len(kept),
        "splits": dict(Counter(x.get("split") for x in labels)),
        "per_task": dict(Counter(x["task_id"] for x in kept)),
        "per_vial_count": dict(Counter(x["vials_off_rack"] for x in kept)),
        "plans": sorted({x.get("plan_hash") for x in labels}),
        "code_versions": sorted({str(r.get("code_version")) for r in runs}),
    }
    return problems, report
