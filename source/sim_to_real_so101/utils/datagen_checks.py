# SPDX-License-Identifier: Apache-2.0
"""Automatic checks of a generated dataset (scripts/generate_dataset.py): the "Done when" list of SIM2R-68.

Each check returns ``{"ok": bool, "detail": str}``. Needs LeRobot (decodes a few frames per episode) and pandas.
"""
from __future__ import annotations

import glob
import json
import math
from pathlib import Path

import numpy as np

from .datagen import MATRIX, RunConfig, quotas
from .vial_instructions import InstructionLabeler

HOME_TOL = 2.0  # dataset units (about 2 degrees) on every arm joint
LEAK_MIN = 12.0  # mean |frame 0 - frame 2| (0..255) above which frame 0 is suspicious...
LEAK_RATIO = 3.0  # ...if it is also this many times |frame 2 - frame 4|


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()] if path.exists() else []


def _states(root: Path):
    import pandas as pd

    t = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(root / "data" / "*" / "*.parquet")))])
    return {int(e): np.stack(g.sort_values("frame_index")["observation.state"].values) for e, g in t.groupby("episode_index")}


def check_home(root: Path) -> dict:
    states = _states(root)
    home = np.median(np.stack([s[0] for s in states.values()]), 0)
    bad, worst = [], 0.0
    for e, s in states.items():
        d0, d1 = float(np.abs(s[0] - home)[:5].max()), float(np.abs(s[-1] - home)[:5].max())
        worst = max(worst, d0, d1)
        if max(d0, d1) > HOME_TOL:
            bad.append((e, round(d0, 2), round(d1, 2)))
    return {"ok": not bad, "detail": f"{len(states)} episodes, worst {worst:.2f} units from home (tolerance "
                                     f"{HOME_TOL}); outside: {bad[:10]}", "home": home.round(2).tolist()}


def _close_video_decoders():
    """LeRobot keeps one open decoder (and file) per mp4 it has read. With one file per episode and camera, a
    dataset of 660 episodes needs 1,320, more than the container's 1,024 open files ("Too many open files")."""
    try:
        from lerobot.datasets.video_utils import _default_decoder_cache
    except ImportError:  # other LeRobot versions: nothing cached here
        return
    _default_decoder_cache.clear()


def check_leakage(root: Path, camera: str = "observation.images.external_D455") -> dict:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    try:  # torchcodec in the sim container; LeRobot's "pyav" path needs torchvision's VideoReader
        import torchcodec  # noqa: F401

        backend = "torchcodec"
    except ImportError:
        backend = "pyav"
    ds = LeRobotDataset("local/check", root=root, video_backend=backend)
    eps = ds.meta.episodes
    bad, worst = [], 0.0
    for e in range(ds.meta.total_episodes):
        lo = int(eps["dataset_from_index"][e])
        f = [ds[lo + k][camera].float() * 255 for k in (0, 2, 4)]
        d02, d24 = float((f[0] - f[1]).abs().mean()), float((f[1] - f[2]).abs().mean())
        worst = max(worst, d02)
        _close_video_decoders()
        if d02 > LEAK_MIN and d02 > LEAK_RATIO * max(d24, 1.0):
            bad.append((e, round(d02, 1), round(d24, 1)))
    return {"ok": not bad, "detail": f"{ds.meta.total_episodes} episodes, largest frame 0 -> 2 change {worst:.1f}/255; "
                                     f"suspicious first frames: {bad[:10]}"}


def check_instructions(rows: list[dict]) -> dict:
    lab = InstructionLabeler(instructions="scene", generic_prob=0.0)
    bad = []
    for r in rows:
        req = r.get("request") or {}
        rid = req.get("task_id")
        seg = (r.get("segments") or [{}])[0]
        scene, text = seg.get("scene"), r.get("instruction")
        why = None
        if rid not in MATRIX:
            why = "no task row"
        elif text != MATRIX[rid]["instruction"]:
            why = f"instruction {text!r} is not its row's"
        elif not r.get("request_ok"):
            why = "requested reference not valid"
        elif scene is None:
            why = "no scene snapshot"
        else:
            refs = lab.all_references(scene)
            words = text.removeprefix("Put ").removesuffix(" in the rack")
            names = [v for v, rr in refs.items() if words in rr.values()]
            if names != [r["vial"]]:
                why = f"{words!r} fits {names}, target {r['vial']}"
        if why:
            bad.append((r["episode_index"], why))
    return {"ok": not bad, "detail": f"{len(rows)} episodes; problems: {bad[:10]}"}


def check_quotas(cfg: RunConfig, rows_by_split: dict) -> dict:
    q = quotas(cfg)
    lines, ok = [], True
    for split, rows in rows_by_split.items():
        want = q[split]
        got = {}
        got_c = {}
        for r in rows:
            req = r.get("request") or {}
            got[req.get("task_id")] = got.get(req.get("task_id"), 0) + 1
            got_c[req.get("vials_on_table")] = got_c.get(req.get("vials_on_table"), 0) + 1
        n = max(len(rows), 1)
        for rid, k in want["rows"].items():
            share_err = abs(got.get(rid, 0) - k) / n
            ok &= got.get(rid, 0) == k
            if got.get(rid, 0) != k:
                lines.append(f"{split} {rid}: {got.get(rid, 0)}/{k} ({100 * share_err:.1f}% of the split off)")
        for c, k in want["counts"].items():
            ok &= got_c.get(c, 0) == k
            if got_c.get(c, 0) != k:
                lines.append(f"{split} {c} vial(s): {got_c.get(c, 0)}/{k}")
        extra = set(got) - set(want["rows"])
        if extra:
            ok = False
            lines.append(f"{split}: episodes of rows not in the config {sorted(map(str, extra))}")
    return {"ok": ok, "detail": "every task and vial count exactly at its quota" if ok else "; ".join(lines[:12])}


def check_seeds(cfg: RunConfig, rows_by_split: dict) -> dict:
    base, off = cfg.seed, cfg.seed_offsets
    ranges = {s: (base + o, base + o + 999_999) for s, o in off.items()}
    bad = []
    seen = {}
    for split, rows in rows_by_split.items():
        lo, hi = ranges[split]
        for r in rows:
            s = r.get("scene_seed")
            if s is None or not lo <= s <= hi:
                bad.append((split, r["episode_index"], s))
            tlo, thi = ranges["test"]
            if s is not None and tlo <= s <= thi:
                bad.append(("TEST RANGE", r["episode_index"], s))
            seen.setdefault(split, set()).add(s)
    shared = seen.get("train", set()) & seen.get("val", set())

    def key(r):  # start layout of a scene's first pick, rounded to 1 mm
        lay = r.get("layout_start") or {}
        rack = (lay.get("rack") or {}).get("xy")
        return (tuple(rack or ()), tuple(tuple(v["xy"]) for v in lay.get("vials", [])))

    first = {s: {key(r) for r in rows if r.get("pick_index") == 0} for s, rows in rows_by_split.items()}
    same_layout = first.get("train", set()) & first.get("val", set())
    ok = not bad and not shared and not same_layout
    return {"ok": ok, "detail": f"train seeds {ranges['train']}, val {ranges['val']}, test {ranges['test']} unused; "
                                f"out of range: {bad[:5]}; shared scene seeds: {sorted(shared)[:5]}; identical start "
                                f"layouts across splits: {len(same_layout)}"}


def check_eval_split(final_rows: list[dict], n_train: int, eval_split: float) -> dict:
    by_task = {}
    for r in sorted(final_rows, key=lambda r: r["episode_index"]):
        by_task.setdefault(r["instruction"], []).append(r["episode_index"])
    bad = []
    for task, eps in by_task.items():
        val = [e for e in eps if e >= n_train]
        held = eps[len(eps) - math.ceil(len(eps) * eval_split):] if eval_split else []
        if held != val:
            bad.append((task, len(eps), len(val), len(held)))
    return {"ok": not bad, "detail": f"{len(by_task)} tasks; eval_split {eval_split:.6f} holds out exactly the "
                                     f"validation copy" + (f" except {bad[:5]}" if bad else "")}


def check_video_files(root: Path) -> dict:
    """Every episode in its own video file (per camera): no viewer can then play into a neighbouring episode."""
    import pandas as pd

    ep = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(root / "meta" / "episodes" / "*" / "*.parquet")))])
    shared = {}
    for key in [c[: -len("/file_index")] for c in ep.columns if c.startswith("videos/") and c.endswith("/file_index")]:
        files = ep.groupby([f"{key}/chunk_index", f"{key}/file_index"]).size()
        if (files > 1).any():
            shared[key.removeprefix("videos/")] = int((files > 1).sum())
    return {"ok": not shared, "detail": f"{len(ep)} episodes; video files holding more than one episode: {shared or 'none'}"}


def check_metadata(rows: list[dict], runs: list[dict], root: Path) -> dict:
    missing = [r["episode_index"] for r in rows
               if not r.get("layout_start") or not r.get("layout_end") or "error" in r["layout_start"]
               or "error" in r["layout_end"] or r.get("attempts") is None]
    versions = {r.get("code_version") for r in runs}
    ok = not missing and None not in versions and bool(versions) and (root / "meta" / "datagen_config.yaml").exists()
    return {"ok": ok, "detail": f"layouts and attempts on every episode (missing: {missing[:10]}); code version(s) "
                                f"{sorted(map(str, versions))}; run config saved: "
                                f"{(root / 'meta' / 'datagen_config.yaml').exists()}"}


def run_checks(cfg: RunConfig, final_root: Path, val_root: Path, n_train: int) -> dict:
    final_rows = _jsonl(final_root / "meta" / "scene_labels.jsonl")
    by_split = {"train": [r for r in final_rows if r.get("split") == "train"],
                "val": [r for r in final_rows if r.get("split") == "val"]}
    q = quotas(cfg)
    checks = {
        "home_to_home": check_home(final_root),
        "no_first_frame_leakage": check_leakage(final_root),
        "instruction_names_one_vial": check_instructions(final_rows),
        "quotas": check_quotas(cfg, by_split),
        "seed_ranges": check_seeds(cfg, by_split),
        "eval_split_holds_out_validation": check_eval_split(final_rows, n_train, q["eval_split"]),
        "one_video_file_per_episode": check_video_files(final_root),
        "metadata": check_metadata(final_rows, _jsonl(final_root / "meta" / "recording_runs.jsonl"), final_root),
    }
    retried = sum((r.get("attempts") or 1) > 1 for r in final_rows)
    return {"ok": all(c["ok"] for c in checks.values()), "checks": checks,
            "retried_episodes": {"count": retried, "share": retried / max(len(final_rows), 1)}}
