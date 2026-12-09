"""Relabel the task strings of a LeRobot v3.0 vials dataset recorded by ik_pick_place_agent.py.

Writes a copy (the source is not changed); only the task metadata changes, the videos are copied as they are.

    python -m sim_to_real_so101.scripts.relabel_dataset datasets/so101_vials_ik datasets/so101_vials_ik_phase
    python -m sim_to_real_so101.scripts.relabel_dataset SRC DST --mode single --task "Put the vial in the rack"
    python -m sim_to_real_so101.scripts.relabel_dataset datasets/so101_vials_ik --mode order   # in place
    python -m sim_to_real_so101.scripts.relabel_dataset datasets/so101_vials_scene datasets/so101_vials_scene_v2 --mode scene

--mode phase (default) gives the frames of an episode's regrasp (tilted pick and set-down, when the vial couldn't be
picked straight down) --reorient_task and the other frames --task, as ``ik_pick_place_agent.py --label_mode phase``
does while recording. --mode single gives every frame --task. --mode order keeps every frame's task and only
lists each episode's tasks (meta/episodes) in the order they first appear: LeRobot's writer stores them in
``set`` order, so run it after recording with --label_mode phase. Without DST, --mode order fixes SRC in place
(it only rewrites meta/episodes).

--mode scene rebuilds the instructions of a dataset recorded with --instructions scene from its
meta/scene_labels.jsonl (the scene snapshot of each phase), with the current rules of utils/vial_instructions.py,
keeping each episode's reference type and counting side where they are still unambiguous. Use it after those rules
change (e.g. left/right counted from the robot instead of the external camera). The label mode (phase or single)
is the one the dataset was recorded with.

The regrasp is found from the gripper action alone: only its set-down opens the jaw wide (JAW_WIDE, ~37.7 in the
leader-arm units the datasets use; the pre-grasp and the release in the rack open it to JAW_OPEN, ~29.9). A regrasp
runs from the jaw opening before the tilted grasp (or the episode start, for a first attempt) to the end of that
wide opening. An episode whose earlier attempts failed keeps them labelled --task; the recorder knows whether those
were regrasps too, this script doesn't.

Needs numpy, pandas and pyarrow (no Isaac Sim).
"""

import argparse
import glob
import json
import os
import shutil

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

QUANTILES = [0.01, 0.10, 0.50, 0.90, 0.99]  # lerobot.datasets.compute_stats.DEFAULT_QUANTILES


def gripper_runs(g, closed_max, wide_min):
    """Runs of the gripper action: list of (level, first, last) with level 'C' (closed), 'O' (open) or 'W' (wide)."""
    lv = np.where(g < closed_max, "C", np.where(g > wide_min, "W", "O"))
    runs, start = [], 0
    for t in range(1, len(lv) + 1):
        if t == len(lv) or lv[t] != lv[start]:
            runs.append((str(lv[start]), start, t - 1))
            start = t
    return runs


def reorient_mask(g, closed_max, wide_min):
    """Boolean per frame: part of a regrasp. Returns (mask, note); note is set when a wide opening isn't preceded
    by the expected open -> closed (tilted grasp) runs, and that opening is left unlabelled."""
    runs = gripper_runs(g, closed_max, wide_min)
    levels = "".join(r[0] for r in runs)
    mask = np.zeros(len(g), dtype=bool)
    note = None
    for k, (level, _, last) in enumerate(runs):
        if level != "W":
            continue
        # open (pre-grasp) -> closed (tilted grasp) -> open (the ramp to wide passes the open band) -> wide (set-down)
        if levels[max(0, k - 3) : k] != "OCO" or k < 3:
            note = f"unexpected gripper runs {levels}"
            continue
        if set(levels[: k - 3]) <= {"C"}:  # first attempt of the episode: from the episode start
            first = 0
        else:  # from where the jaw starts opening for the tilted grasp (the ramp up to the pre-grasp run)
            first = runs[k - 3][1]
            while first > 0 and g[first - 1] > g.min() + 0.5:
                first -= 1
        mask[first : last + 1] = True
    return mask, note


def task_index_stats(ti):
    ti = np.asarray(ti, dtype=np.int64)
    f = ti.astype(np.float64)
    st = {"min": [int(ti.min())], "max": [int(ti.max())], "mean": [float(f.mean())], "std": [float(f.std())],
          "count": [int(len(ti))]}
    for q in QUANTILES:
        st[f"q{int(q * 100):02d}"] = [float(np.quantile(f, q))]
    return st


def replace_column(table, name, values, type_=None):
    i = table.schema.get_field_index(name)
    return table.set_column(i, table.schema.field(i), pa.array(values, type=type_ or table.schema.field(i).type))


def _vial_instructions():
    """utils/vial_instructions.py, loaded by path (this script also runs outside the package, without Isaac)."""
    import importlib.util

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "utils", "vial_instructions.py")
    spec = importlib.util.spec_from_file_location("vial_instructions", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def scene_relabel(src, data_files, old_names):
    """--mode scene: per data file, the new task index of each row, the task names, and the new scene_labels rows."""
    vi = _vial_instructions()
    rows = [json.loads(line) for line in open(os.path.join(src, "meta", "scene_labels.jsonl")) if line.strip()]
    phase = any(sg["phase"] == "reorient" and sg["task"].startswith("Reorient") for r in rows for sg in r["segments"])
    lab = vi.InstructionLabeler(mode="phase" if phase else "single", instructions="scene")
    new_rows, starts, changed = [], {}, []
    for r in rows:
        ep = lab.episode()
        ep.side = r.get("side", ep.side)
        ep.ref_type = r["segments"][0]["ref"] if r["segments"] else None  # keep the type while it's unambiguous
        for sg in r["segments"]:
            ep.on_phase(sg["phase"], sg["scene"], sg["frame"])
        new_rows.append({**r, **ep.meta()})
        starts[r["episode_index"]] = [(sg["frame"], sg["task"]) for sg in ep.segments]
        old = [sg["task"] for sg in r["segments"]]
        new = [sg["task"] for sg in ep.segments]
        if old != new:
            changed.append((r["episode_index"], old, new))
    print(f"[INFO]: {len(rows)} episodes in scene_labels.jsonl (label mode {'phase' if phase else 'single'}); "
          f"{len(changed)} with new instructions")
    for e, old, new in changed:
        print(f"        episode {e}: {old} -> {new}")

    names, labels = [], {}

    def idx(task):
        if task not in names:
            names.append(task)
        return names.index(task)

    for f in data_files:
        t = pq.read_table(f, columns=["episode_index", "frame_index", "task_index"])
        ep, fr, ti = (t.column(c).to_numpy() for c in ("episode_index", "frame_index", "task_index"))
        out = np.empty(len(ep), dtype=np.int64)
        for k in range(len(ep)):
            seg = starts.get(int(ep[k]))
            if not seg:  # no scene labels for this episode: keep its task
                out[k] = idx(old_names[int(ti[k])])
                continue
            task = seg[0][1]
            for first, tk in seg:
                if fr[k] >= first:
                    task = tk
            out[k] = idx(task)
        labels[f] = out
    return labels, names, new_rows


def fix_episode_task_order(root):
    """In place, as --mode order: list each episode's tasks in the order they first appear (used after recording)."""
    root = os.path.abspath(root)
    info = json.load(open(os.path.join(root, "meta", "info.json")))
    tasks = pd.read_parquet(os.path.join(root, "meta", "tasks.parquet"))
    names = {int(i): t for t, i in zip(tasks.index, tasks["task_index"])}
    reorder_episode_tasks(root, root, info, names, False)


def reorder_episode_tasks(src, dst, info, names, dry_run):
    """--mode order: keep every frame's task_index, list each episode's tasks in the order they first appear."""
    first = {}  # episode -> task indices in order of appearance
    for f in sorted(glob.glob(os.path.join(src, "data", "*", "*.parquet"))):
        t = pq.read_table(f, columns=["episode_index", "frame_index", "task_index"]).to_pandas()
        for e, g in t.sort_values(["episode_index", "frame_index"]).groupby("episode_index", sort=False):
            first.setdefault(int(e), {}).update(dict.fromkeys(g["task_index"].tolist()))
    ep_files = sorted(glob.glob(os.path.join(src, "meta", "episodes", "*", "*.parquet")))
    changed = []
    for f in ep_files:
        t = pq.read_table(f, columns=["episode_index", "tasks"])
        for e, tasks in zip(t.column("episode_index").to_pylist(), t.column("tasks").to_pylist()):
            if [names[i] for i in first[e]] != tasks:
                changed.append((f, e))
    files = sorted({f for f, _ in changed})
    print(f"[INFO]: {info['total_episodes']} episodes; {len(changed)} with their tasks out of order, in {len(files)} "
          f"file(s)" + (f": episodes {[e for _, e in changed][:20]}" if changed else ""))
    if dry_run:
        return
    if dst != src:
        if os.path.exists(dst):
            raise SystemExit(f"[ERROR]: {dst} exists")
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".cache", "images"))
    for f in files:
        g = os.path.join(dst, os.path.relpath(f, src))
        t = pq.read_table(g)
        eps = t.column("episode_index").to_pylist()
        t = replace_column(t, "tasks", [[names[i] for i in first[e]] for e in eps])
        pq.write_table(t, g, compression="snappy")
    print(f"[INFO]: {'fixed in place' if dst == src else 'written'}: {dst}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("src", help="Source dataset folder (LeRobot v3.0).")
    p.add_argument("dst", nargs="?", default=None,
                   help="Output dataset folder (must not exist). Only --mode order may leave it out (in place).")
    p.add_argument("--mode", choices=["phase", "single", "order", "scene"], default="phase")
    p.add_argument("--task", default=None,
                   help="Task of the non-regrasp frames (phase) or of every frame (single). Default: the source's "
                        "task, if it has exactly one.")
    p.add_argument("--reorient_task", default="Reorient the vial", help="Task of the regrasp frames (--mode phase).")
    p.add_argument("--closed_max", type=float, default=15.0, help="Gripper action below this: closed.")
    p.add_argument("--wide_min", type=float, default=33.8,
                   help="Gripper action above this: wide open (the regrasp set-down). Between JAW_OPEN and JAW_WIDE.")
    p.add_argument("--dry_run", action="store_true", help="Only print what would be labelled.")
    args = p.parse_args()

    if args.dst is None and args.mode != "order":
        raise SystemExit("[ERROR]: DST is needed (only --mode order works in place)")
    src = os.path.abspath(args.src)
    dst = src if args.dst is None else os.path.abspath(args.dst)
    info = json.load(open(os.path.join(src, "meta", "info.json")))
    if info.get("codebase_version") != "v3.0":
        raise SystemExit(f"[ERROR]: {src} is LeRobot {info.get('codebase_version')}, this script handles v3.0")
    old_tasks = pd.read_parquet(os.path.join(src, "meta", "tasks.parquet"))
    old_names = {int(i): t for t, i in zip(old_tasks.index, old_tasks["task_index"])}
    if args.mode == "order":
        return reorder_episode_tasks(src, dst, info, old_names, args.dry_run)
    data_files = sorted(glob.glob(os.path.join(src, "data", "*", "*.parquet")))
    scene_rows = None
    if args.mode == "scene":
        labels, names, scene_rows = scene_relabel(src, data_files, old_names)
        print(f"[INFO]: {len(names)} tasks (was {len(old_names)})")
        if args.dry_run:
            return
        return write_labels(src, dst, data_files, labels, names, info, scene_rows)
    task = args.task
    if task is None:
        if len(old_names) != 1:
            raise SystemExit(f"[ERROR]: the source has {len(old_names)} tasks, pass --task")
        task = next(iter(old_names.values()))
    names = [task] if args.mode == "single" else [task, args.reorient_task]
    if len(set(names)) != len(names):
        raise SystemExit("[ERROR]: --task and --reorient_task must differ")

    # per-frame task index of every episode
    labels, n_reorient = {}, {}
    for f in data_files:
        t = pq.read_table(f, columns=["episode_index", "action"])
        ep = t.column("episode_index").to_numpy()
        grip = np.stack(t.column("action").to_numpy(zero_copy_only=False))[:, 5]
        out = np.zeros(len(ep), dtype=np.int64)
        for e in np.unique(ep):
            rows = np.flatnonzero(ep == e)
            if args.mode == "phase":
                mask, note = reorient_mask(grip[rows], args.closed_max, args.wide_min)
                if note:
                    print(f"[WARN]: episode {e}: {note}; its wide opening is left labelled {task!r}")
                out[rows[mask]] = 1
                n_reorient[int(e)] = n_reorient.get(int(e), 0) + int(mask.sum())
        labels[f] = out

    n_eps = len(set(n_reorient)) if args.mode == "phase" else info["total_episodes"]
    with_re = sorted(e for e, n in n_reorient.items() if n)
    print(f"[INFO]: {info['total_episodes']} episodes, {info['total_frames']} frames; source tasks {list(old_names.values())}")
    if args.mode == "phase":
        frames = sum(n_reorient.values())
        print(f"[INFO]: {len(with_re)}/{n_eps} episodes with a regrasp, {frames} frames ({frames / info['fps']:.0f} s) "
              f"labelled {args.reorient_task!r}, the rest {task!r}")
        for e in with_re[:5]:
            print(f"        episode {e}: {n_reorient[e]} reorient frames")
    else:
        print(f"[INFO]: every frame labelled {task!r}")
    if args.dry_run:
        return
    write_labels(src, dst, data_files, labels, names, info)


def write_labels(src, dst, data_files, labels, names, info, scene_rows=None):
    """Copy src to dst with each data file's task_index replaced by ``labels[file]`` (indices into ``names``),
    and the task metadata (tasks.parquet, meta/episodes, stats, info, scene_labels.jsonl) to match."""
    if os.path.exists(dst):
        raise SystemExit(f"[ERROR]: {dst} exists")

    # copy everything but the hub upload cache and leftover per-frame images, then rewrite the task metadata
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".cache", "images"))
    ep_tasks, ep_ti = {}, {}
    for f in data_files:
        g = os.path.join(dst, os.path.relpath(f, src))
        t = pq.read_table(g)
        t = replace_column(t, "task_index", labels[f])
        pq.write_table(t, g, compression="snappy")
        ep = t.column("episode_index").to_numpy()
        for e in np.unique(ep):
            ti = labels[f][ep == e]
            ep_ti.setdefault(int(e), []).append(ti)
    for e, parts in ep_ti.items():
        ti = np.concatenate(parts)
        ep_ti[e] = ti
        ep_tasks[e] = [names[i] for i in dict.fromkeys(ti.tolist())]  # in the order they first appear

    for g in sorted(glob.glob(os.path.join(dst, "meta", "episodes", "*", "*.parquet"))):
        t = pq.read_table(g)
        eps = t.column("episode_index").to_pylist()
        t = replace_column(t, "tasks", [ep_tasks[e] for e in eps])
        stats = [task_index_stats(ep_ti[e]) for e in eps]
        for k in stats[0]:
            col = f"stats/task_index/{k}"
            if col in t.schema.names:
                t = replace_column(t, col, [s[k] for s in stats])
        pq.write_table(t, g, compression="snappy")

    tasks = pd.DataFrame({"task_index": np.arange(len(names), dtype=np.int64)}, index=pd.Index(names, name="task"))
    tasks.to_parquet(os.path.join(dst, "meta", "tasks.parquet"))

    all_ti = np.concatenate([ep_ti[e] for e in sorted(ep_ti)])
    stats_path = os.path.join(dst, "meta", "stats.json")
    if os.path.exists(stats_path):
        st = json.load(open(stats_path))
        if "task_index" in st:
            st["task_index"] = task_index_stats(all_ti)
            json.dump(st, open(stats_path, "w"), indent=4)
    info["total_tasks"] = len(names)
    json.dump(info, open(os.path.join(dst, "meta", "info.json"), "w"), indent=4)
    if scene_rows is not None:
        with open(os.path.join(dst, "meta", "scene_labels.jsonl"), "w") as f:
            for r in scene_rows:
                f.write(json.dumps(r) + "\n")
    print(f"[INFO]: written {dst} ({len(names)} tasks: {names})")


if __name__ == "__main__":
    main()
