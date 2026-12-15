# SPDX-License-Identifier: Apache-2.0
"""Generate a balanced training + validation dataset from a run config (SIM2R-68).

Runs inside the sim container (it starts the IK agent for each split):

    python -m sim_to_real_so101.scripts.generate_dataset --config sim_to_real_so101/configs/datagen/so101_vials_lang_v1.yaml

1. Records the training split, then the validation split, with ``ik_pick_place_agent.py --plan``: every episode
   starts and ends at home, names its vial with the instruction of its task row, and the rows fill exact quotas.
   Scene seeds come from the config's ranges: train ``seed + i``, validation ``seed + 1_000_000 + i``. The test
   range (``seed + 2_000_000 + i``) is never used here: it is only for the final closed-loop eval.
2. Writes ``<output_root>/<run_name>`` = the training episodes followed by a copy of the validation episodes
   (LeRobot ``aggregate_datasets``), and keeps ``<run_name>_val`` (validation alone). Training with
   ``--dataset.eval_split`` = the printed value holds out exactly the copied validation episodes, per task.
3. Checks both datasets (``meta/datagen_checks.json``) and prints PASS / FAIL per check.

Crashes: Isaac Sim can segfault after hours (exit code -11, or 139 when its crash reporter exits itself). A split
whose recording crashes is resumed automatically, up to ``--retries`` times: its saved episodes are kept, the quotas count them, and the
scenes continue after the last saved one. Starting the same config again resumes too; a split folder that has
``meta/datagen_report.json`` is finished and is not recorded again. Resuming refuses if the config changed.

Overrides for a quick test: ``--episodes 20 --validation_fraction 0.15 --num_envs 4 --run_name test``.
Push and the dataset cards: ``scripts/datagen_push.py`` on the host.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
OVERRIDABLE = ("episodes", "validation_fraction", "run_name", "output_root", "num_envs")


def _log(msg):
    print(f"[DATAGEN] {msg}", flush=True)


def _crash_signal(rc: int) -> int | None:
    """The signal a sim crash died from, or None for an ordinary error exit.

    A process killed by a signal has exit code -N. Isaac Sim's crash reporter catches SIGSEGV, SIGABRT and SIGBUS,
    writes its report and exits itself with 128 + N (139, 134, 135), so those count as crashes too.
    """
    if rc < 0:
        return -rc
    return rc - 128 if rc in (134, 135, 139) else None


def run_split(cfg_path: Path, split: str, repo_id: str, root: Path, num_envs: int, log: Path, extra: list[str],
              retries: int = 5) -> None:
    """Record one split; if the sim crashes (see ``_crash_signal``), resume it up to ``retries`` times."""
    cmd = [sys.executable, "-m", "sim_to_real_so101.scripts.ik_pick_place_agent", "--plan", str(cfg_path),
           "--split", split, "--num_envs", str(num_envs), "--repo_id", repo_id, "--repo_root", str(root),
           "--rgb_only", "--camera_hz", "30", *extra]
    for attempt in range(retries + 1):
        if root.exists():
            _log(f"{split}: {root} has episodes from an interrupted recording; resuming it")
        path = log if attempt == 0 else log.with_name(f"{log.stem}.retry{attempt}{log.suffix}")
        if attempt == 0 and path.exists():  # an earlier start of this run: keep its log
            path.rename(path.with_name(f"{path.stem}.{time.strftime('%Y%m%d_%H%M%S', time.localtime(path.stat().st_mtime))}"
                                       f"{path.suffix}"))
        _log(f"{split}: {' '.join(cmd)} > {path}")
        t0 = time.time()
        with open(path, "w") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=REPO).returncode
        _log(f"{split}: finished in {(time.time() - t0) / 60:.1f} min, exit code {rc}")
        if rc == 0:
            return
        sig = _crash_signal(rc)
        if sig is None or attempt == retries:  # an error in our code or the config: rerunning won't help
            raise SystemExit(f"[DATAGEN] {split} recording failed (exit code {rc}), see {path}")
        _log(f"{split}: the sim crashed (signal {sig}, exit code {rc}); resuming ({attempt + 1} of {retries})")


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()] if path.exists() else []


def merge(cfg, train_root: Path, val_root: Path, out_root: Path) -> int:
    """Training episodes followed by the validation episodes, with our meta/ files merged too. Returns n_train."""
    from lerobot.datasets.aggregate import aggregate_datasets

    if out_root.exists():
        shutil.rmtree(out_root)
    # one video file per episode, as recorded: packed into a few long mp4s, the Hub's viewer plays past an
    # episode's end into the next one (another env's scene), which looks like data leaking between episodes
    aggregate_datasets([f"{cfg.repo_id}_train_only", cfg.val_repo_id], cfg.repo_id, roots=[train_root, val_root],
                       aggr_root=out_root, video_files_size_in_mb=1e-3)
    n_train = len(_jsonl(train_root / "meta" / "scene_labels.jsonl"))
    meta = out_root / "meta"
    with open(meta / "scene_labels.jsonl", "w") as f:
        for split, root, offset in (("train", train_root, 0), ("val", val_root, n_train)):
            for row in _jsonl(root / "meta" / "scene_labels.jsonl"):
                f.write(json.dumps({**row, "episode_index": row["episode_index"] + offset, "split": split}) + "\n")
    with open(meta / "recording_runs.jsonl", "w") as f:
        for split, root in (("train", train_root), ("val", val_root)):
            for row in _jsonl(root / "meta" / "recording_runs.jsonl"):
                f.write(json.dumps({**row, "split": split}) + "\n")
    reports = {s: json.load(open(r / "meta" / "datagen_report.json")) for s, r in (("train", train_root), ("val", val_root))}
    json.dump(reports, open(meta / "datagen_report.json", "w"), indent=1)
    info = json.load(open(meta / "info.json"))  # document the episode ranges (LeRobot's trainer doesn't read them)
    info["splits"] = {"train": f"0:{n_train}", "validation_copy": f"{n_train}:{info['total_episodes']}"}
    json.dump(info, open(meta / "info.json", "w"), indent=4)
    return n_train


def write_split_meta(cfg, cfg_text: str, roots: dict, n_train: int, n_val: int, eval_split: float):
    for name, root in roots.items():
        meta = root / "meta"
        (meta / "datagen_config.yaml").write_text(cfg_text)
        info = {
            "run_name": cfg.run_name, "dataset": name, "training_repo_id": cfg.repo_id, "val_repo_id": cfg.val_repo_id,
            "seed": cfg.seed, "seed_ranges": {s: [cfg.seed + o, cfg.seed + o + 999_999] for s, o in cfg.seed_offsets.items()},
            "test_range_note": "test scene seeds are reserved for the final closed-loop sim eval; no demos use them",
            "train_episodes": n_train, "val_episodes": n_val,
        }
        if name == "training":
            info.update(episodes={"train": [0, n_train - 1], "val_copy": [n_train, n_train + n_val - 1]},
                        eval_split=eval_split,
                        eval_split_note="--dataset.eval_split holds out the last ceil(n x split) episodes of each "
                                        "task: exactly the validation copy")
        json.dump(info, open(meta / "datagen_split.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--num_envs", type=int, default=None, help="Default: the config's num_envs.")
    ap.add_argument("--episodes", type=int, default=None, help="Override the training episodes (for a test run).")
    ap.add_argument("--validation_fraction", type=float, default=None)
    ap.add_argument("--run_name", default=None, help="Override the run name (and the dataset folders).")
    ap.add_argument("--output_root", default=None)
    ap.add_argument("--skip_recording", action="store_true", help="Only merge and check existing split folders.")
    ap.add_argument("--retries", type=int, default=5, help="Resume a split this many times after a sim crash.")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="More ik_pick_place_agent arguments.")
    args = ap.parse_args()

    sys.path.insert(0, str(REPO / "source"))
    from sim_to_real_so101.utils.datagen import RunConfig, quotas, set_settings
    from sim_to_real_so101.utils.datagen_checks import run_checks

    raw = yaml.safe_load(open(args.config))
    for k in OVERRIDABLE:
        if getattr(args, k) is not None:
            raw[k] = getattr(args, k)
    out_dir = (REPO / raw.get("output_root", "datasets")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # the effective config (with the overrides) is what the agent reads and what the datasets record
    original = open(args.config).read()
    overrides = {k: getattr(args, k) for k in OVERRIDABLE if getattr(args, k) is not None}
    eff_text = original
    if overrides:
        eff_text = f"# overrides: {json.dumps(overrides)}\n" + set_settings(original, overrides)
    run = raw["run_name"]
    cfg_path = out_dir / f"{run}.config.yaml"
    train_root, val_root, final_root = out_dir / f"{run}_train_only", out_dir / f"{run}_val", out_dir / run
    started = [r for r in (train_root, val_root) if r.exists()]
    if started and not args.skip_recording and cfg_path.exists() and cfg_path.read_text() != eff_text:
        raise SystemExit(f"[DATAGEN] {', '.join(map(str, started))} were recorded with a different config "
                         f"({cfg_path}); a resumed run must use the same one. Restore it, or move the folders away "
                         f"to start over.")
    cfg_path.write_text(eff_text)
    cfg = RunConfig.load(cfg_path)
    q = quotas(cfg)
    _log(f"run {run}: {cfg.episodes} train + {cfg.val_episodes} validation episodes, "
         f"eval_split {q['eval_split']:.6f} ({'exact per task' if q['exact_eval_split'] else 'approximate per task'})")
    for split in ("train", "val"):
        _log(f"{split} quotas: {q[split]['rows']} | by vials on the table {q[split]['counts']}")
    if not args.skip_recording:
        for split, repo, root in (("train", f"{cfg.repo_id}_train_only", train_root), ("val", cfg.val_repo_id, val_root)):
            if (root / "meta" / "datagen_report.json").exists():
                _log(f"{split}: {root} is already recorded (meta/datagen_report.json), skipping it")
                continue
            run_split(cfg_path, split, repo, root, cfg.num_envs, out_dir / f"{run}_{split}.log", args.extra,
                      args.retries)
    n_train = merge(cfg, train_root, val_root, final_root)
    n_val = len(_jsonl(val_root / "meta" / "scene_labels.jsonl"))
    write_split_meta(cfg, eff_text, {"training": final_root, "validation": val_root}, n_train, n_val, q["eval_split"])
    results = run_checks(cfg, final_root, val_root, n_train)
    json.dump(results, open(final_root / "meta" / "datagen_checks.json", "w"), indent=1)
    shutil.copy(final_root / "meta" / "datagen_checks.json", val_root / "meta" / "datagen_checks.json")
    for name, r in results["checks"].items():
        _log(f"{'PASS' if r['ok'] else 'FAIL'} {name}: {r['detail']}")
    _log(f"training dataset: {final_root} ({n_train} train + {n_val} validation copy); validation: {val_root}")
    _log(f"train with --dataset.eval_split={q['eval_split']:.6f}")
    _log("ALL CHECKS PASS" if results["ok"] else "SOME CHECKS FAILED")
    sys.exit(0 if results["ok"] else 1)


if __name__ == "__main__":
    main()
