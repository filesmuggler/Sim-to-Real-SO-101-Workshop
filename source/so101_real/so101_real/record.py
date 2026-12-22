# SPDX-License-Identifier: Apache-2.0
"""Record one session of real episodes, one ``lerobot-record`` run per episode, following the split's plan.

For each planned episode not yet kept in an earlier session of the split:

1. Show the setup: the rack cell, each vial's cell and cap direction, the vials that start in the rack, and the
   instruction. The operator arranges the table and presses Enter.
2. Run ``lerobot-record`` for one episode with that instruction as ``--dataset.single_task``, in range units on both
   arms (``use_degrees=false``), the standard camera names and sizes, the AV1 codec, no Hub push, no repo stamp.
   Keys inside LeRobot: right arrow ends the episode, left arrow re-records it, Esc stops.
3. Ask whether the demo is good. A good one is kept; a bad one stays in the raw dataset marked ``keep: false``
   (``finalize`` drops it) and the same planned episode is recorded again.
4. Append the episode's line to ``meta/scene_labels.jsonl``: the plan entry (layout, request, instruction), the
   keep flag, the attempt and the operator.

The first recorded episode creates the session's raw dataset; later runs resume it. Each invocation appends a run
record to ``meta/so101_real_runs.jsonl`` (command, versions, code version, unit mode of both arms, plan hash) and the
follower and leader calibration files are copied into ``meta/calibration/``.
"""
from __future__ import annotations

import json
import shlex
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import yaml

from sim_to_real_so101.utils import dataset_spec as spec
from sim_to_real_so101.utils.datagen import RunConfig
from sim_to_real_so101.utils.run_info import run_record

from .grid import DEFAULT_GRID, Grid
from .schedule import SIM_CONFIGS, Vial, plan_split

CONFIGS = Path(__file__).parent / "configs"
DEFAULT_SESSION_CONFIG = CONFIGS / "real_v1.yaml"
DEFAULT_LOCAL_CONFIG = Path(".local/so101_real.yaml")
LABELS = "scene_labels.jsonl"
RUNS = "so101_real_runs.jsonl"
CAMERA_PLUGIN = "so101_real.cameras"  # registers the opencv_resized camera type with LeRobot


# ------------------------------------------------------------------------------------------------ configs
def load_session(path=DEFAULT_SESSION_CONFIG) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    cfg["_path"] = str(path)
    return cfg


def load_local(path=DEFAULT_LOCAL_CONFIG) -> dict:
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"no local config at {path}: copy {CONFIGS / 'local.example.yaml'} there and fill it in")
    local = yaml.safe_load(path.read_text())
    missing = [k for k in ("operator", "datasets_root", "follower", "leader", "cameras") if k not in local]
    if missing:
        raise SystemExit(f"{path}: missing {missing}")
    if set(local["cameras"]) != set(spec.CAMERAS):
        raise SystemExit(f"{path}: cameras must be exactly {sorted(spec.CAMERAS)}, not {sorted(local['cameras'])}")
    return local


def datagen_config(session: dict) -> RunConfig:
    return RunConfig.load(SIM_CONFIGS / "datagen" / session["datagen_config"])


def grid_of(session: dict) -> Grid:
    return Grid.load(CONFIGS / session["grid"] if session.get("grid") else DEFAULT_GRID)


def make_plan(session: dict, split: str) -> dict:
    vials = [Vial(**v) for v in session["vials"]]
    return plan_split(datagen_config(session), grid_of(session), vials, split, session["episodes"][split],
                      session["seed"], prefixes=tuple(session.get("prefixes", (20, 50))))


def session_name(session: dict, split: str, number: int) -> str:
    return f"{session['name']}_{split}_s{number:02d}"


# ----------------------------------------------------------------------------------------- lerobot-record
def camera_arg(local: dict) -> str:
    cams = {}
    for name, c in local["cameras"].items():
        size = spec.CAMERAS[name]
        cams[name] = {**c, "width": size["width"], "height": size["height"], "fps": spec.FPS}
    return json.dumps(cams)


def lerobot_command(local: dict, repo_id: str, root: Path, task: str, episode_time_s: float, resume: bool) -> list:
    """The ``lerobot-record`` call for one episode (LeRobot 0.6.1)."""
    follower, leader = local["follower"], local["leader"]
    cmd = [
        "lerobot-record",
        "--robot.type=so101_follower", f"--robot.port={follower['port']}", f"--robot.id={follower['id']}",
        f"--robot.use_degrees={str(spec.USE_DEGREES).lower()}",
        f"--robot.cameras={camera_arg(local)}",
        "--teleop.type=so101_leader", f"--teleop.port={leader['port']}", f"--teleop.id={leader['id']}",
        f"--teleop.use_degrees={str(spec.USE_DEGREES).lower()}",
        f"--dataset.repo_id={repo_id}", f"--dataset.root={root}", f"--dataset.single_task={task}",
        f"--dataset.fps={spec.FPS}", "--dataset.num_episodes=1", f"--dataset.episode_time_s={episode_time_s}",
        "--dataset.reset_time_s=0", "--dataset.push_to_hub=false", "--dataset.no_stamp=true",
        f"--dataset.rgb_encoder.vcodec={spec.VCODEC}",
        f"--display_data={str(bool(local.get('display_data', False))).lower()}", "--play_sounds=false",
        f"--resume={str(resume).lower()}",
    ]
    if any(c.get("type") == "opencv_resized" for c in local["cameras"].values()):
        cmd.append(f"--robot.discover_packages_path={CAMERA_PLUGIN}")
    if local.get("follower_calibration_dir"):
        cmd.insert(4, f"--robot.calibration_dir={Path(local['follower_calibration_dir']).expanduser()}")
    if local.get("leader_calibration_dir"):
        cmd.insert(cmd.index("--teleop.type=so101_leader") + 1,
                   f"--teleop.calibration_dir={Path(local['leader_calibration_dir']).expanduser()}")
    return cmd


# ------------------------------------------------------------------------------------------------ labels
def read_labels(root: Path) -> list[dict]:
    p = Path(root) / "meta" / LABELS
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.is_file() else []


def total_episodes(root: Path) -> int:
    p = Path(root) / "meta" / "info.json"
    return json.loads(p.read_text())["total_episodes"] if p.is_file() else 0


def kept_in_split(datasets_root: Path, session: dict, split: str) -> set[int]:
    """Plan indices already kept in any raw session dataset of this split."""
    done = set()
    for d in sorted(Path(datasets_root).glob(f"{session['name']}_{split}_s*_raw")):
        done |= {x["schedule_index"] for x in read_labels(d) if x.get("keep")}
    return done


def setup_card(e: dict, grid: Grid) -> str:
    lay = e["layout_start"]
    rack = lay["rack"]
    lines = [f"--- planned episode {e['schedule_index']} (scene seed {e['scene_seed']}) " + "-" * 30,
             f"rack: cell {rack['cell']}, turned {rack['yaw_deg']:+.0f} deg"]
    for v in lay["vials"]:
        if v["state"] == "in_rack":
            lines.append(f"  {v['name']} ({v['cap']} cap): standing in the rack")
        else:
            c = grid.cell(v["cell"])
            lines.append(f"  {v['name']} ({v['cap']} cap): lying on {v['cell']} (x {c.xy[0] * 100:.1f} cm, "
                         f"y {c.xy[1] * 100:+.1f} cm), cap towards {v['cap_deg']:.0f} deg")
    lines.append(f"instruction: {e['instruction']}   (target: {e['vial']})")
    return "\n".join(lines)


def _copy_calibration(local: dict, meta: Path):
    out = meta / "calibration"
    for role in ("follower", "leader"):
        d = local.get(f"{role}_calibration_dir")
        if not d:
            continue
        src = Path(d).expanduser() / f"{local[role]['id']}.json"
        if src.is_file():
            out.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out / f"{role}_{src.name}")


def record_session(args) -> int:
    if args.split == "test":
        raise SystemExit("the test split is never recorded as demos: it is the so101_eval rollouts on held-out cells "
                         "(print its plan with `so101-real schedule --split test`)")
    session, local = load_session(args.config), load_local(args.local)
    grid = grid_of(session)
    plan = make_plan(session, args.split)
    datasets_root = Path(local["datasets_root"])
    datasets_root.mkdir(parents=True, exist_ok=True)
    plan_file = datasets_root / f"{session['name']}_{args.split}_plan.json"
    if plan_file.is_file() and json.loads(plan_file.read_text())["plan_hash"] != plan["plan_hash"]:
        raise SystemExit(f"{plan_file} has another plan: the session config, grid or datagen config changed since "
                         "the split started. Use a new dataset name.")
    plan_file.write_text(json.dumps(plan, indent=1))
    name = session_name(session, args.split, args.session)
    root = datasets_root / f"{name}_raw"
    repo_id = f"{session['repo_owner']}/{name}"
    done = kept_in_split(datasets_root, session, args.split)
    todo = [e for e in plan["plan"] if e["schedule_index"] not in done]
    print(f"{name}: {len(done)} of {len(plan['plan'])} planned {args.split} episodes kept so far, {len(todo)} to go. "
          f"Plan {plan['plan_hash']}.")
    record = run_record(args, plan_hash=plan["plan_hash"], split=args.split, session=args.session,
                        repo_id=repo_id, root=str(root), use_degrees={"follower": spec.USE_DEGREES,
                                                                      "leader": spec.USE_DEGREES},
                        lerobot_command=lerobot_command(local, repo_id, root, "<instruction>",
                                                        session["episode_time_s"], resume=root.exists()),
                        local={k: v for k, v in local.items() if k != "cameras"})
    wrote_record = False
    attempts = {}
    for x in read_labels(root):
        attempts[x["schedule_index"]] = max(attempts.get(x["schedule_index"], 0), x.get("attempt", 1))
    i = 0
    while i < len(todo):
        e = todo[i]
        print("\n" + setup_card(e, grid))
        answer = input("Arrange the table, then Enter to record (s: skip for now, q: quit) > ").strip().lower()
        if answer == "q":
            break
        if answer == "s":
            i += 1
            continue
        before = total_episodes(root)
        cmd = lerobot_command(local, repo_id, root, e["instruction"], session["episode_time_s"],
                              resume=root.exists())
        if args.dry_run:
            print("would run:", shlex.join(cmd))
            break
        rc = subprocess.run(cmd).returncode
        after = total_episodes(root)
        if after != before + 1:
            print(f"lerobot-record exited with {rc} and the dataset has {after} episodes (was {before}): nothing "
                  "saved, nothing labelled.")
            if input("Retry this episode? [Y/n] > ").strip().lower() == "n":
                break
            continue
        meta = root / "meta"
        if not wrote_record:
            with open(meta / RUNS, "a") as fh:
                fh.write(json.dumps(record) + "\n")
            _copy_calibration(local, meta)
            wrote_record = True
        good = ""
        while good not in ("y", "n"):
            good = input("Good demo, the vial placed and seated? [y/n] > ").strip().lower()
        attempts[e["schedule_index"]] = attempts.get(e["schedule_index"], 0) + 1
        planned = {k: e[k] for k in ("schedule_index", "scene_seed", "task_id", "instruction", "vial",
                                     "vials_off_rack", "request", "layout_start")}
        label = {"episode_index": after - 1, **planned,
                 "split": args.split, "session": args.session, "plan_hash": plan["plan_hash"],
                 "ref_type": e["request"]["ref_type"], "side": e["request"].get("side"),
                 "keep": good == "y", "attempt": attempts[e["schedule_index"]], "operator": local["operator"],
                 "source": "real", "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        with open(meta / LABELS, "a") as fh:
            fh.write(json.dumps(label) + "\n")
        if good == "y":
            i += 1
        else:
            print("Kept out (finalize drops it). Recording the same planned episode again.")
    kept = len(kept_in_split(datasets_root, session, args.split))
    print(f"\n{args.split}: {kept} of {len(plan['plan'])} planned episodes kept. Raw dataset: {root}")
    return 0
