# SPDX-License-Identifier: Apache-2.0
"""Write a scene manifest: the frozen closed-loop eval episodes of a dataset config (see utils/scene_manifest.py).

No policy runs. Per episode the scene is reset from its seed, the arm holds the warm-up pose while the vials settle,
the target and instruction are picked like ``lerobot_eval.py --test_plan``, and the start state (layout, lights,
cameras, colours, joints) is read back. ``lerobot_eval.py --scenes <manifest>`` replays exactly these episodes and
stops if one doesn't start the same.

Use ``--split val`` for the episodes that choose a checkpoint, and ``--split test`` for the final result only.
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
parser.add_argument("--num_episodes", type=int, required=True, help="Episodes in the manifest.")
parser.add_argument("--first_scene", type=int, default=0,
                    help="Scene number in the split's seed range to start from (seed = config seed + split offset + "
                    "this). Default 0. For val, set it past the scenes the validation demos used (largest "
                    "scene_seed in the val dataset's labels, minus the range start, plus 1) so the scenes are new.")
parser.add_argument("--task", default=None, help="Env to run. Default: the config's task_env + '-Eval'.")
parser.add_argument("--out", default=None,
                    help="Manifest path. Default: outputs/scenes/<run_name>_<split><num_episodes>.json, with "
                    "_from<first_scene> before .json when --first_scene isn't 0")
parser.add_argument("--disable_fabric", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True  # the Eval tasks have cameras; the manifest records their poses
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import sim_to_real_so101.tasks  # noqa: E402,F401
from sim_to_real_so101.utils import scene_manifest  # noqa: E402
from sim_to_real_so101.utils.datagen import RunConfig  # noqa: E402
from sim_to_real_so101.utils.test_episodes import TestEpisodes, configure_env_cfg  # noqa: E402


def main():
    cfg = RunConfig.load(args_cli.plan)
    task = args_cli.task or f"{cfg.task_env}-Eval"
    from_ = f"_from{args_cli.first_scene}" if args_cli.first_scene else ""
    out = Path(args_cli.out or f"outputs/scenes/{cfg.run_name}_{args_cli.split}{args_cli.num_episodes}{from_}.json")
    env_cfg = parse_env_cfg(task, device=args_cli.device, num_envs=1, use_fabric=not args_cli.disable_fabric)
    configure_env_cfg(env_cfg)
    env = gym.make(task, cfg=env_cfg)
    tests = TestEpisodes(env, cfg, args_cli.num_episodes, split=args_cli.split, first_scene=args_cli.first_scene)
    print(f"[SCENES] {tests.total} {args_cli.split} episodes of {cfg.run_name}, scene seeds from {tests.first_seed}, "
          f"quotas {tests.plan.row_quota}, by vials on the table {tests.plan.count_quota}", flush=True)

    action = torch.tensor([scene_manifest.INITIAL_ACTION], device=env.unwrapped.device)
    episodes = []
    tests.prepare()
    with torch.inference_mode():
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
        "first_scene_seed": tests.first_seed,
        "row_quota": tests.plan.row_quota,
        "count_quota": tests.plan.count_quota,
        "skipped_scenes": report["skipped_scenes"],
        "warmup": {"steps": scene_manifest.WARMUP_STEPS, "initial_action": scene_manifest.INITIAL_ACTION},
        "tolerances": {"pos_m": scene_manifest.POS_TOL_M, "yaw_deg": scene_manifest.YAW_TOL_DEG,
                       "joint_rad": scene_manifest.JOINT_TOL_RAD, "value_rel": scene_manifest.VALUE_TOL},
        "fingerprint": scene_manifest.fingerprint(env_cfg, task),
        "episodes": episodes,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1))
    m = scene_manifest.load(out)
    print(f"[SCENES] wrote {out}: {len(episodes)} episodes, {len(report['skipped_scenes'])} scene(s) skipped, "
          f"sha256 {m['_sha256'][:12]}", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
