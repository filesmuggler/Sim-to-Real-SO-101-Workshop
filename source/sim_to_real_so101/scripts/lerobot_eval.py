# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import argparse
import json
import os
import random
import shlex
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from tqdm import tqdm

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Isaac Lab SO-101 Eval Client (remote GR00T inference server).")
parser.add_argument(
    "--disable_fabric",
    action="store_true",
    default=False,
    help="Disable fabric and use USD I/O operations.",
)
parser.add_argument(
    "--num_envs", type=int, default=None,
    help="Number of environments to simulate. With --scenes, the manifest's episodes are spread over them: each env "
    "takes the next episode as soon as its own ends (one recording, one card). --test_plan runs one env.",
)
parser.add_argument("--task", type=str, default=None,
                    help="Name of the task. With --test_plan, default: the config's task_env + '-Eval'; with --scenes, "
                    "the manifest's task.")
parser.add_argument("--seed", type=int, default=1984, help="Environment seed")
parser.add_argument("--num_episodes", type=int, default=10, help="Number of episodes to evaluate")
parser.add_argument(
    "--test_plan",
    type=str,
    default=None,
    help="Dataset config (configs/datagen/*.yaml): run its closed-loop test instead of --seed's scenes. "
    "--num_episodes test episodes in the training data's shares of vials on the table and task rows, each "
    "with its own scene from the config's test seed range and its own instruction (see utils/test_episodes.py). "
    "Success = the named vial in the rack. Replaces --lang_instruction.",
)
parser.add_argument(
    "--scenes",
    type=str,
    default=None,
    help="Scene manifest (scripts/make_scene_manifest.py): replay exactly its episodes, each from its scene seed with "
    "its instruction, and stop if a scene doesn't start as the manifest says (layout, lights, cameras, colours). "
    "Every checkpoint evaluated with the same manifest starts from the same scenes. Replaces --test_plan, "
    "--num_episodes and --lang_instruction; --task defaults to the manifest's.",
)
parser.add_argument(
    "--episode_length_s",
    type=float,
    default=None,
    help="Override the task's episode time limit in seconds (the Eval tasks default to 7.5 s).",
)
parser.add_argument(
    "--rename_map",
    type=str,
    required=False,
    default=None,
    help=(
        'JSON mapping for renaming camera keys to match policy/feature config: key is simulation feature name, value is policy feature name '
        'e.g. \'{"sim_name1": "policy_name1", "sim_name2": "policy_name2"}\'. '
    ),
)
parser.add_argument("--policy_host", type=str, default="localhost", help="GR00T policy server host")
parser.add_argument("--policy_port", type=int, default=5555, help="GR00T policy server port")
parser.add_argument(
    "--action_horizon",
    type=int,
    default=None,
    help="Env steps to execute per server query. Default: the policy's n_action_steps x the server's "
    "--action-repeat, as the server reports them (ACT 100 x 2 = 200, pi0.5 100, GR00T 80). A server that doesn't "
    "report them gets 200 for ACT and 16 otherwise, with a warning.",
)
parser.add_argument(
    "--lang_instruction",
    type=str,
    default="Pick up the vial and place it in the rack",
    help="Language instruction for the policy",
)
parser.add_argument(
    "--repeats",
    type=int,
    default=1,
    help="With --scenes: run every manifest episode this many times in a row (a sampling policy such as GR00T gives "
    "each repeat its own rollout; the language-grounding protocol repeats every scene and instruction R times).",
)
parser.add_argument("--rerun", action="store_true", default=False, help="Enable Rerun visualization")
parser.add_argument(
    "--repo_id",
    type=str,
    default=None,
    help="Record every evaluated episode (success or not) into this LeRobot dataset. Needs --repo_root.",
)
parser.add_argument("--repo_root", type=str, default=None, help="Dataset folder for --repo_id (appended to if it exists).")
parser.add_argument("--record_fps", type=int, default=30, help="Dataset fps; env steps are subsampled to it.")
parser.add_argument(
    "--model_name",
    type=str,
    default=None,
    help="Model / checkpoint name stored with each recorded episode in meta/eval_results.jsonl.",
)

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# always enable cameras to record video
args_cli.enable_cameras = True


# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""


import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab.managers import TerminationTermCfg
from isaaclab.utils import configclass
from isaaclab_tasks.utils import parse_env_cfg

import sim_to_real_so101.tasks  # noqa: F401
from sim_to_real_so101.utils import scene_manifest
from sim_to_real_so101.utils.eval_scene import scene_layout
from sim_to_real_so101.utils.keyboard import KeyboardControl
from sim_to_real_so101.utils.multi_env_render import match_single_env_render, per_env_sky
from sim_to_real_so101.utils.run_info import code_version, package_versions
from sim_to_real_so101.utils.lerobot_interface import (
    LeRobotSO101Interface,
    GR00TRemotePolicy,
)


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def _scene_done(env):
    """Termination term the --scenes loop sets itself: the env it marks is reset inside the next env.step(), alone,
    so its scene is seeded on its own (mdp.resets.reseed_scene)."""
    done = getattr(env, "_eval_scene_done", None)
    return done if done is not None else torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


@configclass
class _SceneTerminationsCfg:
    scene_done = TerminationTermCfg(func=_scene_done, time_out=False)


class EvalEpisodeRecorder:
    """Records every evaluated episode of env 0 into one LeRobot dataset, success or not.

    Frames are the observation the policy saw and the joint target it sent, in the leader-arm units the
    teleop datasets use, subsampled from the env rate to ``fps``. The outcome of each episode (success,
    steps, task, model, ...) goes to ``meta/eval_results.jsonl``. One LeRobotRecorder is the dataset
    writer: it encodes and saves queued episodes on a background thread.

    Each invocation of this script also appends one line to ``meta/eval_runs.jsonl`` (written when its first
    episode finishes): the exact command, every argument value, values resolved at run time (action horizon,
    server policy type, episode length, ...), code and package versions, and the first episode index of the run.
    Episodes in ``eval_results.jsonl`` point to it with ``eval_run``.

    Every chunk the policy server returns (all of it, not only the executed part) is saved per episode to
    ``meta/eval_predictions/episode_<index>.npz``: ``query_env_step`` (Q,) and ``chunks`` (Q, T, 6) in the
    dataset's action units, at the env rate. Dataset frame = env step // ``record_every_n_env_steps``.
    """

    PREDICTIONS_DIR = "eval_predictions"
    EMPTY_TASK_LABEL = "(empty instruction)"  # the dataset's task for an episode whose instruction was ""

    RUNS_FILE = "eval_runs.jsonl"

    def __init__(self, env, iface, cameras, repo_id, repo_root, task, fps):
        from sim_to_real_so101.utils.lerobot_recorder import LeRobotRecorder

        self.iface = iface
        self.cameras = cameras
        self.task = task
        self.fps = fps
        self.stride = max(1, round(1.0 / (fps * env.unwrapped.step_dt)))
        self.writer = LeRobotRecorder(task_name=task, repo_id=repo_id, dataset_root=repo_root, fps=fps,
                                      device="cpu", cameras=cameras, show_progress=False,
                                      meta_file="eval_results.jsonl", parallel_encoding=False)
        self.writer.init_dataset()
        self.first_episode_index = int(self.writer.dataset.meta.total_episodes)  # > 0 when appending
        self.run_info_fn = None  # callable returning this run's record for meta/eval_runs.jsonl
        self._run_written = False
        self.queued = 0
        # per env: the open episode's frames and server queries (with --scenes, each env records its own episodes;
        # they are queued in the order they end)
        self.frames = {}
        self.queries = {}
        print(f"[RECORD] dataset {repo_root}, cameras {list(cameras)}, {fps} fps (every {self.stride} env steps)",
              flush=True)

    def start(self, env_id=0):
        self.frames[env_id] = {"action": [], "state": [], **{c: [] for c in self.cameras}}
        self.queries[env_id] = []  # (env step, whole chunk) for every server query of this episode

    def capture_prediction(self, step, chunk, env_id=0):
        """Store a whole chunk the server returned at this env step."""
        if self.frames.get(env_id) is not None and chunk is not None:
            self.queries[env_id].append((int(step), np.asarray(chunk, dtype=np.float32)))

    def _write_predictions(self, episode_index, action_horizon, queries):
        if not queries:
            return
        path = Path(self.writer.dataset_root) / "meta" / self.PREDICTIONS_DIR / f"episode_{episode_index:06d}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        lengths = {c.shape[0] for _, c in queries}
        t = max(lengths)
        chunks = np.full((len(queries), t, 6), np.nan, np.float32)  # NaN-pad if a chunk was shorter
        for i, (_, c) in enumerate(queries):
            chunks[i, : c.shape[0]] = c
        np.savez_compressed(
            path,
            query_env_step=np.array([s for s, _ in queries], np.int64),
            chunks=chunks,
            record_every_n_env_steps=np.int64(self.stride),
            action_horizon=np.int64(action_horizon if action_horizon is not None else -1),
            source=np.array("recorded"),
        )

    def capture(self, obs, actions, step, env_id=0):
        """Store the observation the policy saw at this step and the action sent to the env."""
        f = self.frames.get(env_id)
        if f is None or step % self.stride:
            return
        joints = _t(obs["policy"]["joint_pos_obs"])[env_id].to(torch.float32)
        f["state"].append(self.iface.get_raw_actions_from_radians(joints).cpu().numpy())
        f["action"].append(self.iface.get_raw_actions_from_radians(actions[env_id].to(torch.float32)).cpu().numpy())
        for c in self.cameras:
            f[c].append(_t(obs["visual"][f"rgb_{c}"])[env_id][..., :3].to(torch.uint8).cpu().numpy())

    def write_run(self):
        """Append this run's record to meta/eval_runs.jsonl (once, by the time its first episode is queued)."""
        if self._run_written or self.run_info_fn is None:
            return
        path = Path(self.writer.dataset_root) / "meta" / self.RUNS_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as fh:
            fh.write(json.dumps(self.run_info_fn(), default=str) + "\n")
        self._run_written = True
        print(f"[RECORD] run parameters written to {path}", flush=True)

    def finish(self, meta, env_id=0):
        """Queue env_id's open episode with its result fields; returns its dataset episode index (None: not saved)."""
        self.write_run()
        f = self.frames.pop(env_id, None)
        queries = self.queries.pop(env_id, [])
        n = 0 if f is None else len(f["action"])
        if n == 0:
            print("[RECORD] episode not saved: no frames", flush=True)
            return None
        index = self.first_episode_index + self.queued
        self._write_predictions(index, meta.get("action_horizon"), queries)
        instruction = meta.get("instruction")
        if instruction == "":  # LeRobot tasks can't be empty; meta keeps the exact "" the policy got
            instruction = self.EMPTY_TASK_LABEL
        self.writer.episode_queue.put({
            **({"tasks": [instruction] * n} if instruction and instruction != self.task else {}),
            "action_buffers": np.stack(f["action"]).astype(np.float32),
            "observation_buffer_tensor": np.stack(f["state"]).astype(np.float32),
            "rgb_buffer_tensors": {c: np.stack(f[c]) for c in self.cameras},
            "total_frames": n,
            "meta": meta,
        })
        self.queued += 1
        print(f"[RECORD] episode {index} queued: {n} frames ({n / self.fps:.1f} s), success={meta['success']}",
              flush=True)
        return index

    def drop(self, why, env_id=None):
        """Discard env_id's open episode (None: every env's)."""
        for i in (list(self.frames) if env_id is None else [env_id]):
            if self.frames.get(i) is not None:
                print(f"[RECORD] episode discarded: {why}", flush=True)
            self.frames.pop(i, None)
            self.queries.pop(i, None)

    def backlog(self) -> int:
        """Episodes queued but not yet written."""
        return self.queued - self.writer.num_recorded_episodes

    def wait_until_written(self, stall_s=300):
        """The writer saves episodes on a background thread; wait for it before exiting."""
        last, t = -1, time.time()
        while self.writer.num_recorded_episodes < self.queued:
            if self.writer.num_recorded_episodes != last:
                last, t = self.writer.num_recorded_episodes, time.time()
            elif time.time() - t > stall_s:
                print(f"[RECORD] WARNING: writer stalled, {self.writer.num_recorded_episodes}/{self.queued} "
                      f"episodes written", flush=True)
                return
            time.sleep(0.5)
        print(f"[RECORD] {self.writer.num_recorded_episodes} episode(s) written to {self.writer.dataset_root}",
              flush=True)


THROUGHPUT_FILE = "eval_throughput.json"  # meta/: per run, envs, episodes, wall time and rates
REPORT_S = 60.0  # --scenes: seconds between progress lines


def run_scenes(env, tests, policies, recorder, episode_meta, manifest, run_id):
    """--scenes: replay the manifest's episodes on every env, then close the app.

    Each env runs one episode at a time: the warm-up (``scene_manifest.WARMUP_STEPS`` of ``INITIAL_ACTION``), the
    start-state check and target (``TestEpisodes.begin``), then its own policy client until a vial is placed or the
    episode's time limit. Then it waits for its next scene. One waiting env is reset per env.step(), alone, so that
    its reset events draw from its own scene seed; the other envs keep running. An episode that starts differently
    from the manifest stops the run (exit code 3), as with one env. Episodes are recorded in the order they end;
    ``manifest_episode`` and ``env_id`` in eval_results.jsonl say which scene and env each one was.
    """
    u = env.unwrapped
    n_envs = u.num_envs
    max_len = int(u.max_episode_length)
    warmup = scene_manifest.WARMUP_STEPS
    initial = torch.tensor(scene_manifest.INITIAL_ACTION, device=u.device)
    robot = u.scene["robot"]
    tag = (lambda i: f" env{i}") if n_envs > 1 else (lambda i: "")
    with torch.inference_mode():
        obs, _ = env.reset()  # every env together, unseeded: each then gets its own scene, one reset per step
    u._eval_scene_done = torch.zeros(n_envs, dtype=torch.bool, device=u.device)
    u.scene_seeds = {}
    state = ["waiting"] * n_envs  # running | waiting (for its seeded reset) | idle (no episodes left)
    queue = deque(range(n_envs))
    steps = [0] * n_envs
    layout = [None] * n_envs
    hold = initial.repeat(n_envs, 1)  # action of an env that isn't running
    actions = hold.clone()
    done = successes = named = 0
    env_steps = 0
    max_backlog = max(2, n_envs)  # episodes queued for the writer before the sim waits (each holds ~2 GB)
    t0 = t_report = time.time()
    done_at_report, steps_at_report, paused_s = 0, 0, 0.0
    while simulation_app.is_running() and any(st != "idle" for st in state):
        if recorder is not None and recorder.backlog() >= max_backlog:
            t_pause = time.time()  # the sim only advances in env.step, so waiting changes no episode
            print(f"[RECORD] writer backlog {recorder.backlog()}: the sim waits until it is down to "
                  f"{max_backlog // 2}", flush=True)
            while recorder.backlog() > max_backlog // 2:
                time.sleep(0.5)
            paused_s += time.time() - t_pause
        with torch.inference_mode():
            renew = None  # the env reset inside this step
            while queue and renew is None:
                i = queue.popleft()
                if tests.prepare(i):  # sets its scene seed and vials in the rack for the reset
                    renew = i
                else:
                    state[i] = "idle"  # every episode is assigned
            u._eval_scene_done.zero_()
            if renew is not None:
                u._eval_scene_done[renew] = True
            for i in range(n_envs):
                if state[i] != "running":
                    actions[i] = hold[i]
                    continue
                if steps[i] < warmup:  # the vials settle (the manifest's start state is read after this)
                    actions[i] = initial
                else:
                    if steps[i] == warmup:  # the policy is about to see the scene for the first time
                        try:
                            planned = tests.begin(i)
                        except scene_manifest.SceneMismatch as e:  # stop cleanly; Kit would turn SystemExit into 0
                            print(e, flush=True)
                            if recorder is not None:
                                recorder.drop("scene doesn't match the manifest")
                                recorder.wait_until_written()
                            env.close()
                            sys.stdout.flush()
                            os._exit(scene_manifest.SceneMismatch.EXIT_CODE)
                        policies[i].set_instruction(planned["instruction"])
                        try:
                            layout[i] = scene_layout(u, i)
                        except Exception as e:  # documenting the scene must never stop an eval
                            layout[i] = {"error": repr(e)}
                            print(f"[WARN]: scene layout not recorded: {e!r}", flush=True)
                    actions[i] = policies[i].get_action(obs["policy"]["joint_pos_obs"][i].clone(), obs["visual"],
                                                        env_id=i)
                    if recorder is not None:
                        recorder.capture_prediction(steps[i], policies[i].pop_new_chunk(), i)
                if recorder is not None:
                    recorder.capture(obs, actions, steps[i], i)
            obs, _, _, _, _ = env.step(actions)
            u.scene_seeds = {}
            for i in range(n_envs):
                if state[i] != "running":
                    continue
                steps[i] += 1
                env_steps += 1
                placed = tests.step(i)  # a vial that started on the table is placed: the episode ends
                timed_out = not placed and steps[i] >= max_len
                if not (placed or timed_out):
                    continue
                done += 1
                test = tests.end(i)
                success = test["success"]
                named += success is not None
                successes += success is True
                if success is None:  # a control trial: nothing to name, report what happened
                    outcome = f"CONTROL, placed {test['placed']}" if test["placed"] else "CONTROL, nothing placed"
                elif success:
                    outcome = "SUCCESS"
                else:
                    outcome = f"WRONG VIAL ({test['placed']})" if test["placed"] else "TIMEOUT"
                    outcome += f", target reached {test['phase']}"
                print(f"[EPISODE {done}/{tests.total}{tag(i)}] manifest episode {test['manifest_episode']}: {outcome} "
                      f"after {steps[i]} steps ({steps[i] * u.step_dt:.1f} s)", flush=True)
                if recorder is not None:
                    meta = episode_meta(success, placed, timed_out, steps[i], test, layout[i], done)
                    recorder.finish({**meta, "env_id": i, "action_horizon": policies[i].action_horizon}, i)
                state[i] = "waiting"
                queue.append(i)
                hold[i] = _t(robot.data.joint_pos)[i, :6]
            if renew is not None:  # reset inside this step: its obs show the new scene
                state[renew] = "running"
                steps[renew] = 0
                layout[renew] = None
                policies[renew].reset()
                if recorder is not None:
                    recorder.start(renew)
        if time.time() - t_report > REPORT_S:
            dt = time.time() - t_report
            print(f"[SCENES] {time.time() - t0:.0f} s: {done}/{tests.total} episodes, named-vial success "
                  f"{successes}/{named} | last {dt:.0f} s: {3600 * (done - done_at_report) / dt:.0f} episodes/h, "
                  f"{(env_steps - steps_at_report) / dt:.1f} env-steps/s"
                  + (f", writer backlog {recorder.backlog()}" if recorder is not None else ""), flush=True)
            t_report, done_at_report, steps_at_report = time.time(), done, env_steps

    wall = time.time() - t0
    rates = {"num_envs": n_envs, "episodes": done, "env_steps": env_steps, "wall_s": round(wall, 1),
             "paused_for_writer_s": round(paused_s, 1), "episodes_per_hour": round(3600 * done / wall, 1),
             "env_steps_per_s": round(env_steps / wall, 2), "gpu": torch.cuda.get_device_name(0)
             if torch.cuda.is_available() else None}
    print(f"[INFO]: Evaluated {done} episodes on {n_envs} env(s) in {wall / 60:.1f} min "
          f"({rates['episodes_per_hour']:.0f} episodes/h, {rates['env_steps_per_s']:.1f} env-steps/s)", flush=True)
    print(f"[INFO]: Named-vial success: {successes}/{named}" + (f" ({100 * successes / named:.1f}%)" if named else ""),
          flush=True)
    print(f"[SCENES] {tests.checked}/{tests.total} episodes started as in the manifest", flush=True)
    if recorder is not None:
        meta_dir = Path(recorder.writer.dataset_root) / "meta"
        path = meta_dir / "eval_scenes" / f"{manifest['name']}_{manifest['_sha256'][:12]}.json"
        path.parent.mkdir(parents=True, exist_ok=True)  # the card points to it; keep it with its episodes
        path.write_bytes(Path(args_cli.scenes).read_bytes())
        path = meta_dir / THROUGHPUT_FILE
        runs = json.loads(path.read_text()) if path.exists() else {}
        runs[run_id] = rates
        path.write_text(json.dumps(runs, indent=1))
        recorder.drop("evaluation finished")
        recorder.wait_until_written()
    env.close()
    simulation_app.close()


def main():
    keyboard_control = KeyboardControl()
    started_at = datetime.now(timezone.utc)
    run_id = started_at.strftime("%Y%m%dT%H%M%SZ")

    test_cfg = manifest = None
    if args_cli.test_plan and args_cli.scenes:
        raise SystemExit("[ERROR]: give --test_plan or --scenes, not both")
    if args_cli.test_plan:
        from sim_to_real_so101.utils.datagen import RunConfig

        test_cfg = RunConfig.load(args_cli.test_plan)
        args_cli.task = args_cli.task or f"{test_cfg.task_env}-Eval"
    if args_cli.repeats != 1 and not args_cli.scenes:
        raise SystemExit("[ERROR]: --repeats needs --scenes")
    if args_cli.scenes:
        manifest = scene_manifest.load(args_cli.scenes)
        args_cli.task = args_cli.task or manifest["fingerprint"]["task"]
        if args_cli.task != manifest["fingerprint"]["task"]:
            raise SystemExit(f"[ERROR]: --task {args_cli.task}, but the manifest's scenes are of "
                             f"{manifest['fingerprint']['task']}")
    if test_cfg and (args_cli.num_envs or 1) != 1:
        raise SystemExit("[ERROR]: --test_plan runs one env (its scenes are planned one at a time); freeze them with "
                         "make_scene_manifest.py and run --scenes with --num_envs")

    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=args_cli.num_envs,
        use_fabric=not args_cli.disable_fabric
    )
    env_cfg.seed = args_cli.seed
    if args_cli.episode_length_s is not None:
        env_cfg.episode_length_s = args_cli.episode_length_s
        print(f"[INFO]: Episode time limit set to {args_cli.episode_length_s} s")

    # Seed all RNGs for reproducible episode resets
    random.seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    torch.manual_seed(args_cli.seed)
    torch.cuda.manual_seed_all(args_cli.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    scene_drift = []
    if test_cfg is not None or manifest is not None:
        from sim_to_real_so101.utils.test_episodes import configure_env_cfg

        configure_env_cfg(env_cfg)
    if manifest is not None:
        scene_drift = scene_manifest.fingerprint_diffs(manifest["fingerprint"],
                                                       scene_manifest.fingerprint(env_cfg, args_cli.task))
        for d in scene_drift:
            print(f"[SCENES] since the manifest was written: {d}", flush=True)
        # the loop ends and resets each env itself, one per step (seeded): the task's time-out and success terms
        # would reset envs on their own, several in one step, unseeded
        env_cfg.terminations = _SceneTerminationsCfg()
        if per_env_sky(env_cfg):
            print(f"[SCENES] {env_cfg.scene.num_envs} envs: the dome light is per env, each env's sky is its own scene's",
                  flush=True)

    # create environment
    env = gym.make(args_cli.task, cfg=env_cfg)
    line = match_single_env_render(env)  # keep each env's images the same as with one env
    if line:
        print(f"[INFO]: {line}", flush=True)

    tests = None
    if test_cfg is not None:
        from sim_to_real_so101.utils.test_episodes import TestEpisodes

        tests = TestEpisodes(env, test_cfg, args_cli.num_episodes)
        args_cli.num_episodes = tests.total
        print(f"[TEST] {args_cli.test_plan}: {tests.total} test episodes of {test_cfg.run_name}, quotas "
              f"{tests.plan.row_quota}, by vials on the table {tests.plan.count_quota}; scene seeds from "
              f"{tests.plan.first_seed}", flush=True)
        tests.prepare()
    if manifest is not None:
        from sim_to_real_so101.utils.test_episodes import TestEpisodes

        tests = TestEpisodes(env, manifest=manifest, repeats=args_cli.repeats)
        args_cli.num_episodes = tests.total
        print(f"[SCENES] {args_cli.scenes} (sha256 {manifest['_sha256'][:12]}): {tests.total} {manifest['split']} "
              f"episodes on {env.unwrapped.num_envs} env(s), scene seeds from {tests.first_seed}; every start is "
              f"checked against it", flush=True)

    # print info (this is vectorized environment)
    print(f"[INFO]: Gym observation space: {env.observation_space}")
    print(f"[INFO]: Gym action space: {env.action_space}")
    print(f"[INFO]: Click 'R' to reset the world")

    # cameras
    cameras = {}
    for obj in env.unwrapped.scene.keys():
        if obj.startswith("camera_"):
            camera_cfg = getattr(env.unwrapped.scene.cfg, obj)
            cameras[obj.replace("camera_", "")] = {
                "height": camera_cfg.height,
                "width": camera_cfg.width,
            }
            print(f"[INFO]: Found Camera: {obj.replace('camera_', '')}")
    if len(cameras) == 0:
        print(f"[Info]: No cameras found - videos will not be recorded")

    # lerobot interface (provides sim↔real coordinate transforms)
    rename_map = json.loads(args_cli.rename_map) if args_cli.rename_map else None
    robot_iface = LeRobotSO101Interface(
        device=env.unwrapped.device,
        port=None,
        id="leader_arm_1",
        cameras=cameras,
        fps=30,
        kind="follower",
        rename_map=rename_map,
    )
    print(f"[INFO]: Initializing device with Rerun visualization: {args_cli.rerun}")
    robot_iface.init_device(visualize=args_cli.rerun)

    # remote GR00T policy
    policy = GR00TRemotePolicy(
        robot_iface=robot_iface,
        host=args_cli.policy_host,
        port=args_cli.policy_port,
        action_horizon=args_cli.action_horizon,
        lang_instruction=args_cli.lang_instruction,
    )
    policy.connect()
    policies = [policy]
    if manifest is not None:  # one client per env: each keeps its own action queue and instruction
        for _ in range(1, env.unwrapped.num_envs):
            policies.append(GR00TRemotePolicy(robot_iface=robot_iface, host=args_cli.policy_host,
                                              port=args_cli.policy_port, action_horizon=args_cli.action_horizon,
                                              lang_instruction=args_cli.lang_instruction))
            policies[-1].connect()

    # optional dataset of every evaluated episode
    recorder = None
    if args_cli.repo_id or args_cli.repo_root:
        if not (args_cli.repo_id and args_cli.repo_root):
            raise SystemExit("[ERROR]: recording needs both --repo_id and --repo_root")
        recorder = EvalEpisodeRecorder(env, robot_iface, cameras, args_cli.repo_id, args_cli.repo_root,
                                       args_cli.lang_instruction, args_cli.record_fps)

        def run_record():
            return {
                "eval_run": run_id,
                "started_at": started_at.isoformat(timespec="seconds"),
                "command": shlex.join(["python", *sys.argv]),
                "args": vars(args_cli),
                "resolved": {
                    "action_horizon": policy.action_horizon,
                    "action_horizon_source": policy.action_horizon_source,
                    "server_policy_type": policy.server_policy_type,
                    "server_n_action_steps": policy.server_chunk.get("n_action_steps"),
                    "server_chunk_size": policy.server_chunk.get("chunk_size"),
                    "server_action_repeat": policy.server_chunk.get("action_repeat"),
                    "episode_length_s": env_cfg.episode_length_s,
                    "env_step_dt": env.unwrapped.step_dt,
                    "record_fps": recorder.fps,
                    "record_every_n_env_steps": recorder.stride,
                    "num_envs": env.unwrapped.num_envs,
                    "device": str(env.unwrapped.device),
                },
                "code_version": code_version(),
                "versions": package_versions(),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "first_episode_index": recorder.first_episode_index,
                **({"test_plan": {"config": args_cli.test_plan, "config_text": Path(args_cli.test_plan).read_text(),
                                  "run_name": test_cfg.run_name, "dataset": test_cfg.repo_id,
                                  "first_scene_seed": tests.plan.first_seed, "row_quota": tests.plan.row_quota,
                                  "count_quota": tests.plan.count_quota}} if test_cfg is not None else {}),
                **({"scenes": {**scene_manifest.summary(manifest), "drift": scene_drift,
                               "tolerances": manifest.get("tolerances")}} if manifest is not None else {}),
            }

        recorder.run_info_fn = run_record

    def episode_meta(success, terminated, truncated, steps, test=None, layout=None, episode=None):
        return {
            "eval_run": run_id,
            "success": None if success is None else bool(success),  # None: a trial without a named vial
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "env_steps": int(steps),
            "duration_s": round(steps * env.unwrapped.step_dt, 3),
            "eval_episode": episode,
            "env_task": args_cli.task,
            "seed": args_cli.seed,
            "instruction": args_cli.lang_instruction,
            "model": args_cli.model_name,
            "action_horizon": policy.action_horizon,
            "layout": layout,  # where the rack and vials were when the policy first saw the scene
            **(test or {}),  # --test_plan: scene seed, target, instruction, placed vial, named / any vial success
        }

    if manifest is not None:
        run_scenes(env, tests, policies, recorder, episode_meta, manifest, run_id)
        return

    # reset environment
    obs, _ = env.reset()
    policy.reset()
    if recorder is not None:
        recorder.start()

    # simulate environment
    actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
    initial_action = torch.tensor(scene_manifest.INITIAL_ACTION, device=env.unwrapped.device)

    step = 0
    layout = None
    num_episodes = 0
    num_successes = 0
    success_rate = 0.0

    pbar = None

    while simulation_app.is_running():
        # run everything in inference mode
        with torch.inference_mode():

            if step == 0:
                pbar = tqdm(
                    total=env.unwrapped.max_episode_length,
                    desc=f"Rollout (ep {num_episodes + 1}, success: {success_rate:.1f}%)",
                    unit="step",
                    bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]'
                )

            if step < scene_manifest.WARMUP_STEPS:  # warm-up: the vials settle (a manifest's scenes are read here)
                actions[:] = initial_action

            else:
                if step == scene_manifest.WARMUP_STEPS:  # the vials have settled; the policy is about to see the scene for the first time
                    if tests is not None:
                        try:
                            planned = tests.begin()
                        except scene_manifest.SceneMismatch as e:  # stop cleanly; Kit would turn SystemExit into 0
                            print(e, flush=True)
                            if pbar is not None:
                                pbar.close()
                            if recorder is not None:
                                recorder.drop("scene doesn't match the manifest")
                                recorder.wait_until_written()
                            env.close()
                            sys.stdout.flush()
                            os._exit(scene_manifest.SceneMismatch.EXIT_CODE)
                        if planned is None:  # the scene can't serve the test plan: start the next one
                            if recorder is not None:
                                recorder.drop("scene skipped")
                            obs, _ = env.reset()
                            policy.reset()
                            if recorder is not None:
                                recorder.start()
                            step = 0
                            if pbar is not None:
                                pbar.reset()
                            continue
                        policy.set_instruction(planned["instruction"])
                    try:
                        layout = scene_layout(env.unwrapped)
                    except Exception as e:  # documenting the scene must never stop an eval
                        layout = {"error": repr(e)}
                        print(f"[WARN]: scene layout not recorded: {e!r}", flush=True)
                joint_positions = obs["policy"]["joint_pos_obs"][0].clone()
                actions[:] = policy.get_action(joint_positions, obs["visual"], log=True)
                if recorder is not None:
                    recorder.capture_prediction(step, policy.pop_new_chunk())

            if recorder is not None:
                recorder.capture(obs, actions, step)

            obs, rewards, terminated, truncated, info = env.step(actions)

            step += 1

            # Update progress bar
            if pbar is not None:
                pbar.update(1)

            # Check for episode termination
            is_terminated = terminated.item() if terminated.numel() == 1 else terminated.any().item()
            is_truncated = truncated.item() if truncated.numel() == 1 else truncated.any().item()
            if tests is not None and not (is_terminated or is_truncated) and tests.step():
                is_terminated = True  # a vial that started on the table is standing in the rack

            if is_terminated or is_truncated:
                if pbar is not None:
                    pbar.close()
                    pbar = None

                num_episodes += 1

                test = tests.end() if tests is not None else None
                success = test["success"] if test is not None else (is_terminated and not is_truncated)
                if success:
                    num_successes += 1

                success_rate = (num_successes / num_episodes) * 100
                outcome = "SUCCESS" if success else "TIMEOUT"
                if test is not None and success is None:  # a control trial: nothing to name, report what happened
                    outcome = f"CONTROL, placed {test['placed']}" if test["placed"] else "CONTROL, nothing placed"
                elif test is not None and not success:
                    outcome = f"WRONG VIAL ({test['placed']})" if test["placed"] else "TIMEOUT"
                    outcome += f", target reached {test['phase']}"
                print(f"[EPISODE {num_episodes}] {outcome} after {step} steps "
                      f"({step * env.unwrapped.step_dt:.1f} s)", flush=True)
                if recorder is not None:
                    recorder.finish(episode_meta(success, is_terminated, is_truncated, step, test, layout, num_episodes))

                # Reset for next episode
                obs, _ = env.reset()
                policy.reset()
                if recorder is not None:
                    recorder.start()
                step = 0
                layout = None

                continue

            # Manual reset with 'R' key
            if keyboard_control.reset_world:
                keyboard_control.reset_world = False
                if pbar is not None:
                    pbar.close()
                    pbar = None

                print(f"[MANUAL RESET] Episode interrupted at step {step}")
                if tests is not None:
                    tests.end(counted=False)
                if recorder is not None:
                    recorder.drop("manual reset")
                obs, _ = env.reset()
                policy.reset()
                if recorder is not None:
                    recorder.start()
                step = 0
                layout = None
                continue

            if num_episodes >= args_cli.num_episodes:
                # Close progress bar if still open
                if pbar is not None:
                    pbar.close()
                    pbar = None
                print(f"[INFO]: Evaluated {args_cli.num_episodes} episodes")
                print(f"[INFO]: Success Rate: {num_successes}/{args_cli.num_episodes} ({success_rate:.1f}%)")
                if test_cfg is not None:
                    report = tests.report()
                    print(f"[TEST] {len(report['skipped_scenes'])} scene(s) skipped; quotas "
                          f"{'filled' if report['finished'] else 'NOT filled'}", flush=True)
                    if recorder is not None:
                        path = Path(recorder.writer.dataset_root) / "meta" / "eval_test_plan.json"
                        reports = json.loads(path.read_text()) if path.exists() else {}
                        reports[run_id] = report
                        path.write_text(json.dumps(reports, indent=1, default=str))
                if recorder is not None:
                    recorder.drop("evaluation finished")  # the reset after the last episode opened a new one
                    recorder.wait_until_written()
                env.close()
                simulation_app.close()

    env.close()


if __name__ == "__main__":

    main()

    while True:
        simulation_app.update()

    simulation_app.close()
