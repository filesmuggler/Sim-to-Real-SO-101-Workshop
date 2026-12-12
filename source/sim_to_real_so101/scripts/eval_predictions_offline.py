# SPDX-License-Identifier: Apache-2.0
"""Rebuild meta/eval_predictions/ for an eval dataset recorded before lerobot_eval.py saved its predictions.

Re-runs the policy on the recorded frames at the env steps where lerobot_eval.py queried the server (env step
10 after the warm-up, then every --action_horizon steps) and saves every whole chunk in the same format as a
recording, with source "offline re-inference". Inputs are the mp4-decoded frames, so the chunks match what the
server returned during the eval closely but not bit-exactly (about 1-5 units on the SO-101 ACT model).

Runs on the host with the policy server's environment (LeRobot + torch + the checkpoint):

    python source/sim_to_real_so101/scripts/eval_predictions_offline.py --root outputs/<run> \\
        --policy-path <pretrained_model dir> --server-dir <dir containing serve_policy.py> [--action-horizon 16]

The action horizon defaults to the one in meta/eval_results.jsonl; --action-repeat defaults to the recording
stride (env steps per dataset frame, 2 for 30 fps at 60 Hz), as the server was started with during the eval.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

WARMUP_ENV_STEPS = 10  # lerobot_eval.py sends a fixed pose for the first 10 env steps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--policy-path", required=True)
    ap.add_argument("--server-dir", required=True, help="Directory with serve_policy.py (LeRobotChunkPolicy)")
    ap.add_argument("--action-horizon", type=int, default=None, help="Env steps per query used in the eval")
    ap.add_argument("--action-repeat", type=int, default=None, help="Server --action-repeat used in the eval")
    ap.add_argument("--stride", type=int, default=2, help="Env steps per dataset frame")
    ap.add_argument("--instruction", default=None, help="Default: the instruction in eval_results.jsonl")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    sys.path.insert(0, args.server_dir)
    from serve_policy import LeRobotChunkPolicy  # noqa: E402
    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

    root = args.root
    lines = (root / "meta" / "eval_results.jsonl").read_text().splitlines()
    results = {r["episode_index"]: r for r in (json.loads(l) for l in lines if l.strip())}
    repeat = args.action_repeat or args.stride
    policy = LeRobotChunkPolicy(args.policy_path, args.device, None, action_repeat=repeat)
    ds = LeRobotDataset("local/eval", root=root, video_backend="pyav")
    eps = ds.meta.episodes
    out_dir = root / "meta" / "eval_predictions"
    out_dir.mkdir(parents=True, exist_ok=True)

    for e in range(ds.meta.total_episodes):
        r = results[e]
        horizon = args.action_horizon or r.get("action_horizon")
        if not horizon:
            raise SystemExit(f"episode {e}: no action_horizon in eval_results.jsonl; pass --action-horizon")
        lo, hi = int(eps["dataset_from_index"][e]), int(eps["dataset_to_index"][e])
        instruction = args.instruction or r.get("instruction", "")
        steps, chunks = [], []
        for step in range(WARMUP_ENV_STEPS, r["env_steps"], horizon):
            f = step // args.stride
            if f >= hi - lo:
                break
            item = ds[lo + f]
            obs = {"state": {"single_arm": item["observation.state"][:5].numpy(),
                             "gripper": item["observation.state"][5:].numpy()},
                   "video": {k.removeprefix("observation.images."):
                             (item[k].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8) for k in ds.meta.video_keys},
                   "language": {"annotation.human.task_description": instruction}}
            a = policy.get_action(obs)[0]
            chunks.append(np.concatenate([a["single_arm"][0], a["gripper"][0]], -1).astype(np.float32))
            steps.append(step)
        np.savez_compressed(out_dir / f"episode_{e:06d}.npz", query_env_step=np.array(steps, np.int64),
                            chunks=np.stack(chunks), record_every_n_env_steps=np.int64(args.stride),
                            action_horizon=np.int64(horizon),
                            source=np.array("offline re-inference on the recorded (mp4-decoded) frames"))
        print(f"episode {e}: {len(steps)} queries, horizon {horizon}")


if __name__ == "__main__":
    main()
