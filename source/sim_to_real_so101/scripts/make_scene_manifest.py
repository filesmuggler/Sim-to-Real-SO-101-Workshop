# SPDX-License-Identifier: Apache-2.0
"""Write a scene manifest: the frozen closed-loop eval episodes of a dataset config (see utils/scene_manifest.py).

No policy runs. Per episode the scene is reset from its seed, the arm holds the warm-up pose while the vials settle,
the target and instruction are picked like ``lerobot_eval.py --test_plan``, and the start state (layout, lights,
cameras, colours, joints) is read back. ``lerobot_eval.py --scenes <manifest>`` replays exactly these episodes and
stops if one doesn't start the same.

Use ``--split val`` for the episodes that choose a checkpoint, and ``--split test`` for the final result only.

``--language --scenes K`` writes the language-grounding protocol instead (utils/language_trials.py): K scenes with 2
or 3 vials on the table, each replayed once per trial (every vial named in turn by colour and by ordinal from the
left and from the right, the nearest vial, and control instructions). Every trial of a scene has the same start.
"""
import argparse
import json
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Write the scene manifest of a dataset config's val or test episodes.")
parser.add_argument("--plan", required=True, help="Dataset config (configs/datagen/*.yaml).")
parser.add_argument("--split", choices=["val", "test"], default="val",
                    help="Scene seed range: val chooses checkpoints, test is only for the final result. Default val.")
parser.add_argument("--num_episodes", type=int, default=None, help="Episodes in the manifest (not with --language).")
parser.add_argument("--language", action="store_true", default=False,
                    help="Write the language-grounding protocol: --scenes scenes, several trials each.")
parser.add_argument("--scenes", type=int, default=None, help="--language: scenes in the manifest.")
parser.add_argument("--ref_types", nargs="+", default=None,
                    help="--language: reference types of the named trials. Default: color ordinal_left ordinal_right "
                    "nearest.")
parser.add_argument("--controls", nargs="*", default=None,
                    help="--language: control trials per scene. Default: empty generic absent paraphrase.")
parser.add_argument("--custom_instruction", action="append", default=[],
                    help="--language: an extra control trial with this text, no target (repeat the flag for more).")
parser.add_argument("--first_scene", type=int, default=0,
                    help="Scene number in the split's seed range to start from (seed = config seed + split offset + "
                    "this). Default 0. For val, set it past the scenes the validation demos used (largest "
                    "scene_seed in the val dataset's labels, minus the range start, plus 1) so the scenes are new.")
parser.add_argument("--task", default=None, help="Env to run. Default: the config's task_env + '-Eval'.")
parser.add_argument("--out", default=None,
                    help="Manifest path. Default: outputs/scenes/<run_name>_<split><num_episodes>.json (with --language: "
                    "<run_name>_<split>_lang<scenes>.json), with _from<first_scene> before .json when --first_scene "
                    "isn't 0")
parser.add_argument("--disable_fabric", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.language != (args_cli.scenes is not None) or args_cli.language == (args_cli.num_episodes is not None):
    parser.error("give --num_episodes, or --language with --scenes")
args_cli.enable_cameras = True  # the Eval tasks have cameras; the manifest records their poses
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import sim_to_real_so101.tasks  # noqa: E402,F401
from sim_to_real_so101.utils import scene_manifest  # noqa: E402
from sim_to_real_so101.utils.datagen import RunConfig  # noqa: E402
from sim_to_real_so101.utils.test_episodes import TestEpisodes, configure_env_cfg  # noqa: E402

MAX_SKIPS_PER_SCENE = 50  # --language: give up after this many skipped scenes per wanted scene


def plan_episodes(env, cfg, action):
    """The --test_plan episodes of the split, and the plan's report."""
    tests = TestEpisodes(env, cfg, args_cli.num_episodes, split=args_cli.split, first_scene=args_cli.first_scene)
    print(f"[SCENES] {tests.total} {args_cli.split} episodes of {cfg.run_name}, scene seeds from {tests.first_seed}, "
          f"quotas {tests.plan.row_quota}, by vials on the table {tests.plan.count_quota}", flush=True)
    episodes = []
    tests.prepare()
    env.reset()
    while len(episodes) < tests.total:
        for _ in range(scene_manifest.WARMUP_STEPS):
            env.step(action)
        cur = tests.begin()
        if cur is not None:
            episodes.append({"episode": len(episodes), **cur})
            tests.end(counted=True)
        env.reset()
    report = tests.report()
    return episodes, {"first_scene_seed": tests.first_seed, "row_quota": tests.plan.row_quota,
                      "count_quota": tests.plan.count_quota, "skipped_scenes": report["skipped_scenes"]}


def language_episodes(env, cfg, action):
    """The language-grounding trials of --scenes scenes (utils/language_trials.py), and what the run used."""
    import random

    from sim_to_real_so101.utils import language_trials as lt
    from sim_to_real_so101.utils.datagen import _largest_remainder
    from sim_to_real_so101.utils.vial_pick_place import PickPlaceCfg, VialPickPlaceController

    u = env.unwrapped
    ctrl = VialPickPlaceController(env, cfg=PickPlaceCfg(verbose=False), env_id=0)  # a sensor only
    n_vials = len(ctrl.vial_names)
    shares = {c: float(cfg.vials_on_table.get(c, cfg.vials_on_table.get(str(c), 0))) for c in (2, 3)}
    if not sum(shares.values()):
        raise SystemExit(f"[SCENES] {args_cli.plan} has no 2- or 3-vial share in vials_on_table")
    count_quota = _largest_remainder(args_cli.scenes, shares)
    ref_types = tuple(args_cli.ref_types or lt.REF_TYPES)
    controls = tuple(lt.CONTROLS if args_cli.controls is None else args_cli.controls)
    enabled = {t["id"] for t in cfg.tasks}
    first_seed = cfg.split_seed_offset(args_cli.split) + args_cli.first_scene
    print(f"[SCENES] language protocol: {args_cli.scenes} {args_cli.split} scenes of {cfg.run_name} "
          f"({count_quota} by vials on the table), scene seeds from {first_seed}; reference types {ref_types}, "
          f"controls {controls}, custom {args_cli.custom_instruction}", flush=True)
    episodes, skipped, done = [], [], {c: 0 for c in count_quota}
    i = 0
    while sum(done.values()) < args_cli.scenes:
        if len(skipped) > MAX_SKIPS_PER_SCENE * args_cli.scenes:
            raise SystemExit(f"[SCENES] {len(skipped)} scenes skipped, last: {skipped[-1]['why']}")
        c = max((c for c in count_quota if done[c] < count_quota[c]), key=lambda c: (count_quota[c] - done[c], c))
        seed = first_seed + i
        i += 1
        u.scene_seeds = {0: seed}
        u.vials_in_rack = {0: n_vials - c}
        env.reset()
        for _ in range(scene_manifest.WARMUP_STEPS):
            env.step(action)
        ctrl.reset(scene_seed=seed)
        snap = ctrl.scene_snapshot(None)
        start = scene_manifest.start_state(u)
        unseated = scene_manifest.unseated_rack_vials(start)
        trials = (f"rack vial not seated ({', '.join(unseated)} above seated)" if unseated else
                  f"{len(snap['vials'])} vials off the rack, wanted {c}" if len(snap["vials"]) != c else
                  lt.scene_trials(snap, enabled, ref_types, controls, args_cli.custom_instruction,
                                  random.Random(f"{seed}/language")))
        if isinstance(trials, str):
            skipped.append({"scene_seed": seed, "vials_on_table": c, "why": trials})
            continue
        scene = sum(done.values())
        done[c] += 1
        for t in trials:
            lang = {"scene": scene, "kind": t["kind"], "control": t["control"], "trial": t["trial"],
                    "positions": t["positions"], "named_position": t["named_position"]}
            episodes.append({"episode": len(episodes), "split": args_cli.split, "scene_seed": seed,
                             "vials_on_table": c, "vials_in_rack_at_start": n_vials - c,
                             **{k: t[k] for k in ("task_id", "ref_type", "target", "target_cap", "target_side",
                                                  "instruction")},
                             "language": lang, "start": start})
        print(f"[SCENES] scene {seed}: {c} vials {t['positions']}, {len(trials)} trials", flush=True)
    return episodes, {"first_scene_seed": first_seed, "count_quota": count_quota, "skipped_scenes": skipped,
                      "language": {"scenes": args_cli.scenes, "ref_types": list(ref_types),
                                   "controls": list(controls), "custom": args_cli.custom_instruction}}


def main():
    cfg = RunConfig.load(args_cli.plan)
    task = args_cli.task or f"{cfg.task_env}-Eval"
    from_ = f"_from{args_cli.first_scene}" if args_cli.first_scene else ""
    size = f"_lang{args_cli.scenes}" if args_cli.language else str(args_cli.num_episodes)
    out = Path(args_cli.out or f"outputs/scenes/{cfg.run_name}_{args_cli.split}{size}{from_}.json")
    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=1, use_fabric=not args_cli.disable_fabric)
    configure_env_cfg(env_cfg)
    env = gym.make(task, cfg=env_cfg)
    action = torch.tensor([scene_manifest.INITIAL_ACTION], device=env.unwrapped.device)
    with torch.inference_mode():
        episodes, info = (language_episodes if args_cli.language else plan_episodes)(env, cfg, action)
    manifest = {
        "kind": "scene_manifest",
        "format": scene_manifest.FORMAT,
        "name": out.stem,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": shlex.join(["python", *sys.argv]),
        "split": args_cli.split,
        "config": {"path": args_cli.plan, "text": Path(args_cli.plan).read_text(), "run_name": cfg.run_name,
                   "dataset": cfg.repo_id if args_cli.split == "test" else cfg.val_repo_id},
        "first_scene": args_cli.first_scene,
        **info,
        "warmup": {"steps": scene_manifest.WARMUP_STEPS, "initial_action": scene_manifest.INITIAL_ACTION},
        "tolerances": {"pos_m": scene_manifest.POS_TOL_M, "yaw_deg": scene_manifest.YAW_TOL_DEG,
                       "joint_rad": scene_manifest.JOINT_TOL_RAD, "value_rel": scene_manifest.VALUE_TOL},
        "fingerprint": scene_manifest.fingerprint(env_cfg, task),
        "episodes": episodes,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1))
    m = scene_manifest.load(out)
    print(f"[SCENES] wrote {out}: {len(episodes)} episodes, {len(info['skipped_scenes'])} scene(s) skipped, "
          f"sha256 {m['_sha256'][:12]}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
