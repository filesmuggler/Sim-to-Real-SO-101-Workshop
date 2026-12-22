# SPDX-License-Identifier: Apache-2.0
"""Turn a raw session dataset into the one to push: kept episodes only, labels renumbered, the standard robot_type.

- Episodes marked ``keep: false`` are dropped with LeRobot's ``delete_episodes``, which writes a new dataset.
- ``meta/scene_labels.jsonl`` is rewritten with the new episode indices (``raw_episode_index`` keeps the old one).
- The run records, the calibration copies and the split's plan are copied into ``meta/``.
- ``meta/info.json`` gets the sim datasets' metadata, which LeRobot's merge compares exactly; the data is untouched:
  - ``robot_type`` becomes ``so101_follower``. LeRobot 0.6.1 records ``so_follower`` for the SO-101, and the merge
    refuses a different robot_type ("Same robot_type is expected").
  - the features take the sim form (``dataset_spec.standard_features``: ``fps`` in state and action, the legacy
    ``video.is_depth_map``). Without it the merge refuses them ("Same features is expected").
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from sim_to_real_so101.utils import dataset_spec as spec

from .record import LABELS, RUNS, read_labels


def finalize(raw_root, out_root=None, repo_id: str | None = None) -> Path:
    raw_root = Path(raw_root)
    if not raw_root.name.endswith("_raw"):
        raise SystemExit(f"{raw_root} is not a raw session dataset (its name ends in _raw)")
    out_root = Path(out_root) if out_root else raw_root.with_name(raw_root.name[: -len("_raw")])
    if out_root.exists():
        raise SystemExit(f"{out_root} exists: remove it to finalize again")
    labels = read_labels(raw_root)
    info = json.loads((raw_root / "meta" / "info.json").read_text())
    if len(labels) != info["total_episodes"]:
        raise SystemExit(f"{raw_root}: {len(labels)} label lines for {info['total_episodes']} episodes")
    drop = sorted(x["episode_index"] for x in labels if not x.get("keep"))
    if not [x for x in labels if x.get("keep")]:
        raise SystemExit(f"{raw_root}: no kept episodes")
    runs = [json.loads(x) for x in (raw_root / "meta" / RUNS).read_text().splitlines() if x.strip()]
    repo_id = repo_id or runs[-1]["resolved"]["repo_id"]

    if drop:
        from lerobot.datasets.dataset_tools import delete_episodes
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        src = LeRobotDataset(repo_id, root=raw_root)
        delete_episodes(src, drop, output_dir=out_root, repo_id=repo_id)
    else:
        shutil.copytree(raw_root, out_root, ignore=shutil.ignore_patterns(LABELS, RUNS, "calibration"))

    meta = out_root / "meta"
    kept = [x for x in sorted(labels, key=lambda x: x["episode_index"]) if x.get("keep")]
    with open(meta / LABELS, "w") as fh:
        for new, x in enumerate(kept):
            fh.write(json.dumps({**x, "episode_index": new, "raw_episode_index": x["episode_index"]}) + "\n")
    if (raw_root / "meta" / "calibration").is_dir():
        shutil.copytree(raw_root / "meta" / "calibration", meta / "calibration")
    for plan in raw_root.parent.glob(f"{out_root.name.rsplit('_s', 1)[0]}_plan.json"):
        shutil.copy2(plan, meta / plan.name)

    info_path = meta / "info.json"
    info = json.loads(info_path.read_text())
    old_type = info.get("robot_type")
    info["robot_type"] = spec.ROBOT_TYPE
    info["features"] = spec.standard_features(info["features"])
    info_path.write_text(json.dumps(info, indent=4))
    with open(meta / RUNS, "w") as fh:
        for r in runs:
            fh.write(json.dumps(r) + "\n")
        fh.write(json.dumps({"finalize": {
            "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "raw_root": raw_root.name, "dropped_raw_episodes": drop, "kept": len(kept),
            "robot_type": {"recorded": old_type, "written": spec.ROBOT_TYPE},
            "features": "dataset_spec.standard_features (fps in state/action, video.is_depth_map)"}}) + "\n")
    return out_root
