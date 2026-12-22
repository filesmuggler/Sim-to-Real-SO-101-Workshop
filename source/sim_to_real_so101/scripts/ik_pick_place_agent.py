"""Scripted IK agent: pick the vials and place them upright in the rack.

Runs on the Vials-To-Rack tasks with privileged sim state (no leader arm needed):

    python -m sim_to_real_so101.scripts.ik_pick_place_agent --viz kit            # NoWalls-DR task
    python -m sim_to_real_so101.scripts.ik_pick_place_agent --task Lerobot-So101-Teleop-Vials-To-Rack --scenes 5

Record a LeRobot dataset, one episode per vial (retries stay in the episode; a vial that is given up on
is discarded). A scene (env reset) gives up to 3 dataset episodes; --num_dataset_episodes stops the run once
that many are saved. --num_envs runs that many copies of the scene in parallel, each recording its own
episodes into the same dataset; every env resets on its own as soon as its scene is done:

    python -m sim_to_real_so101.scripts.ik_pick_place_agent --num_dataset_episodes 50 --num_envs 4 \\
        --repo_id local/so101_vials_ik --repo_root datasets/so101_vials_ik --task_name "Put the vial in the rack"

--label_mode phase labels the regrasp part of an episode (tilted pick and set-down, when the vial can't be
picked straight down) with --reorient_task, and the rest with --task_name. The default, single, stores
--task_name with every frame. scripts/relabel_dataset.py applies the same labels to an existing dataset.

--instructions scene names the vial in each instruction from the sim's state ("Reorient the vial with the pink
cap", "Put the second vial from the left in the rack", see utils/vial_instructions.py) and writes each episode's
scene and instructions to <repo_root>/meta/scene_labels.jsonl. Use it with --target_order random, so the target
isn't predictable from the layout:

    python -m sim_to_real_so101.scripts.ik_pick_place_agent --num_dataset_episodes 200 --num_envs 4 \\
        --repo_id local/so101_vials_scene --repo_root datasets/so101_vials_scene --task_name "Put the vial in the rack" \\
        --label_mode phase --instructions scene --target_order random

Every scene has its own seed, --seed + --scene_seed_offset + the scene's number, from which its reset draws the
layout, cap colours, lights, camera poses and robot colour: any scene can be reproduced on its own, with any
--num_envs. For that, envs are reset one per step (see mdp.reseed_scene). After each placed vial the arm returns
home and holds before the episode ends, so every episode starts and ends at home (--no_return_home: the old
behaviour, ending at lift-off). Each saved episode gets a line in <repo_root>/meta/scene_labels.jsonl: scene,
env, scene seed, pick index, attempts, the start and end layout in the robot frame, and its instruction; each
invocation gets a line in meta/recording_runs.jsonl (command, arguments, code version).

Look for "[PICKPLACE]" (controller) and "[RACK]" (the task's own success check) in the log.
See docs/ik-pick-place.md for how it works.
"""

import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Scripted IK pick-and-place agent for the vials-to-rack tasks.")
parser.add_argument("--task", type=str, default="Lerobot-So101-Teleop-Vials-To-Rack-NoWalls-DR", help="Name of the task.")
parser.add_argument("--scenes", type=int, default=None,
                    help="Number of scenes to run, over all envs (each env reset is a new scene with a new layout). "
                         "Default: one per env, or as many as --num_dataset_episodes needs.")
parser.add_argument("--episodes", type=int, default=None,
                    help="Deprecated alias for --scenes (it counts scenes, not dataset episodes).")
parser.add_argument("--num_dataset_episodes", type=int, default=None,
                    help="Stop once this many dataset episodes (placed vials, over all envs) have been saved. Needs recording.")
parser.add_argument("--num_envs", type=int, default=1,
                    help="Parallel copies of the scene. Each env resets on its own as soon as its vials are done.")
parser.add_argument("--env_spacing", type=float, default=None, help="Distance between env origins in metres (task default: 4).")
parser.add_argument("--close_view", action="store_true", default=False,
                    help="With --num_envs > 1 and --viz kit, keep the task's close-up viewport camera (on the world origin) "
                         "instead of an overview of the whole env grid.")
parser.add_argument("--camera_hz", type=float, default=None,
                    help="Render at this rate instead of every env step (60 Hz), e.g. 30: only the frames the dataset keeps "
                         "are rendered. Must equal --record_fps when recording. The controller uses sim state, not images.")
parser.add_argument("--rgb_only", action="store_true", default=False,
                    help="Render only RGB (drop the depth and instance-segmentation outputs the dataset doesn't store).")
parser.add_argument("--render_preset", choices=["task", "fast"], default="task",
                    help="'task' keeps the task's RTX settings; 'fast' turns off translucency, reflections, global illumination "
                         "and ambient occlusion and uses DLSS performance mode (cheaper, but the images look different).")
parser.add_argument("--max_vials", type=int, default=None, help="End a scene after placing this many vials (default: all).")
parser.add_argument("--max_steps", type=int, default=None,
                    help="Hard step cap per scene (default: none; a scene ends when every vial is placed or given up on).")
parser.add_argument("--keep_terminations", action="store_true", default=False,
                    help="Keep the task's termination terms (the -Eval tasks time out after 7.5 s and end at the first placed vial).")
parser.add_argument("--seed", type=int, default=101,
                    help="Base seed: scene k is seeded with --seed + --scene_seed_offset + k.")
parser.add_argument("--scene_seed_offset", type=int, default=0,
                    help="Added to every scene seed, to give a run its own seed range (e.g. 1000000 for validation).")
parser.add_argument("--first_scene", type=int, default=0,
                    help="Number of the first scene (its seed is --seed + --scene_seed_offset + this). Set by --plan when "
                         "it resumes an interrupted recording.")
parser.add_argument("--no_scene_seeds", action="store_true", default=False,
                    help="Don't seed each scene (the old behaviour: one seed for the run, several envs may reset together).")
parser.add_argument("--no_return_home", action="store_true", default=False,
                    help="End each episode at lift-off above the rack instead of back at home (the old behaviour).")
parser.add_argument("--max_attempts", type=int, default=3, help="Pick-and-place attempts per vial before it is given up on.")
parser.add_argument("--max_attempt_s", type=float, default=120.0, help="Sim seconds per attempt before it is aborted.")
parser.add_argument("--no_scene_avoidance", action="store_true", default=False,
                    help="Don't check joint-space moves against the rack and the vials (the old behaviour, for comparison). "
                         "Episodes in which the rack moves are still discarded.")
parser.add_argument("--frames_dir", type=str, default=None, help="Save env 0's external-camera PNGs here (debugging).")
parser.add_argument("--torch_threads", type=int, default=4,
                    help="PyTorch CPU threads (0: PyTorch's default, one per core). The controllers' IK is many tiny CPU ops, "
                         "which run slower spread over all cores: 4 made 4 envs 30%% and 8 envs 38%% faster on a 32-thread CPU.")
parser.add_argument("--report_s", type=float, default=60.0, help="Print a throughput line every this many wall seconds.")
parser.add_argument("--frames_every", type=int, default=15, help="Save every N-th frame.")
parser.add_argument("--repo_id", type=str, default=None, help="Dataset repo id (recording needs repo_id, repo_root and task_name).")
parser.add_argument("--repo_root", type=str, default=None, help="Dataset folder (appended to if it exists).")
parser.add_argument("--task_name", type=str, default=None,
                    help="Task string stored with every frame (with --label_mode phase: with the non-regrasp frames).")
parser.add_argument("--label_mode", choices=["single", "phase"], default="single",
                    help="single: --task_name for the whole episode. phase: the regrasp part of an episode gets "
                         "--reorient_task, the straight-down pick and insert --task_name.")
parser.add_argument("--reorient_task", type=str, default="Reorient the vial",
                    help="Task string of the regrasp frames with --label_mode phase.")
parser.add_argument("--instructions", choices=["fixed", "scene"], default="fixed",
                    help="fixed: --task_name / --reorient_task. scene: name the target vial from the sim's state (cap "
                         "colour, position from the left/right, the one needing a regrasp, or 'a vial'), see "
                         "utils/vial_instructions.py; also writes meta/scene_labels.jsonl.")
parser.add_argument("--target_order", choices=["heuristic", "random"], default="heuristic",
                    help="Which vial to move next: heuristic (straight-down-pickable first, then the closest) or random "
                         "(uniform, seeded by --seed). Use random with --instructions scene.")
parser.add_argument("--generic_prob", type=float, default=0.2,
                    help="With --instructions scene: share of episodes that say 'a vial' instead of naming the vial.")
parser.add_argument("--plan", type=str, default=None,
                    help="A dataset generation config (configs/datagen/*.yaml): the vials and instructions are chosen to "
                         "fill its task quotas for --split, which also sets the seeds, the episode count, the labels "
                         "and the picks per scene. Used by scripts/generate_dataset.py. If --repo_root already holds "
                         "episodes of this split (a recording that crashed), it resumes: the saved episodes count "
                         "towards the quotas and the scenes continue after the last saved one.")
parser.add_argument("--split", choices=["train", "val"], default="train", help="With --plan: which split to record.")
parser.add_argument("--record_fps", type=int, default=30, help="Dataset fps; env steps are subsampled to it.")
parser.add_argument("--record_buffer_s", type=float, default=120.0,
                    help="Longest episode buffered per env, in seconds (CPU RAM: ~1.6 MB per frame for the two cameras). "
                         "Longer episodes are discarded.")
parser.add_argument("--max_writer_backlog", type=int, default=6,
                    help="Pause the sim while this many finished episodes wait to be written (each holds ~1 GB of CPU "
                         "RAM until it is saved). Without a limit the queue grows whenever episodes finish faster than "
                         "the writer encodes them, until the machine runs out of memory.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
PLAN = None
RESUMED = None  # with --plan: what an interrupted earlier recording of this split had saved
if args_cli.plan:
    # the run config decides these; the command line can't contradict it
    import math as _math

    from sim_to_real_so101.utils.datagen import Planner, RunConfig

    _cfg = RunConfig.load(args_cli.plan)
    PLAN = Planner(_cfg, args_cli.split)
    args_cli.task = _cfg.task_env
    args_cli.seed = _cfg.seed
    args_cli.scene_seed_offset = _cfg.seed_offsets[args_cli.split]
    args_cli.num_dataset_episodes = PLAN.total
    args_cli.scenes = _math.ceil(_cfg.max_scenes_factor * PLAN.total)
    if args_cli.repo_root and os.path.exists(os.path.join(args_cli.repo_root, "meta", "info.json")):
        from sim_to_real_so101.utils.datagen import recorded_so_far

        _rows, _unused = recorded_so_far(args_cli.repo_root)
        for _f in _unused:  # half-written by the crash; the next episode would be written into its file
            print(f"[PLAN] resume: removing {_f}, which no saved episode uses", flush=True)
            os.remove(_f)
        _saved = PLAN.resume(_rows)
        args_cli.first_scene = max((r["scene"] for r in _rows), default=-1) + 1
        args_cli.num_dataset_episodes = PLAN.total - _saved
        args_cli.scenes = max(args_cli.scenes - args_cli.first_scene, 0)
        RESUMED = {"episodes_before": _saved, "first_scene": args_cli.first_scene, "removed_files": len(_unused)}
        print(f"[PLAN] resuming {args_cli.repo_root}: {PLAN.progress()}; scenes continue at {args_cli.first_scene}, "
              f"{args_cli.scenes} scene(s) left in the budget", flush=True)
        if args_cli.num_dataset_episodes <= 0 or PLAN.finished:  # it crashed after its last episode: just report
            import json as _json

            with open(os.path.join(args_cli.repo_root, "meta", "datagen_report.json"), "w") as _f:
                _json.dump({**PLAN.report(), "resumed": RESUMED}, _f, indent=1)
            print(f"[PLAN] {args_cli.repo_root} already has all {PLAN.total} episodes of this split", flush=True)
            raise SystemExit(0)
    args_cli.max_vials = _cfg.max_picks_per_scene
    args_cli.instructions, args_cli.label_mode, args_cli.generic_prob = "scene", _cfg.label_mode, _cfg.generic_prob
    args_cli.task_name = args_cli.task_name or "Put the vial in the rack"
    args_cli.no_scene_seeds = False
    args_cli.no_return_home = False

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import json
import random
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab.managers import TerminationTermCfg
from isaaclab.utils import configclass
from isaaclab_tasks.utils import parse_env_cfg

import sim_to_real_so101.tasks  # noqa: F401
from sim_to_real_so101.mdp.resets import seed_scenes_first
from sim_to_real_so101.utils.eval_scene import scene_layout
from sim_to_real_so101.utils.multi_env_render import (compensate_tiled_dof, partition_env_lights,
                                                       uninstance_env_visuals)
from sim_to_real_so101.utils.vial_pick_place import PickPlaceCfg, VialPickPlaceController


if args_cli.torch_threads > 0:
    torch.set_num_threads(args_cli.torch_threads)
print(f"[INFO]: PyTorch CPU threads: {torch.get_num_threads()}", flush=True)


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def _save_frame(obs, path):
    from PIL import Image

    visual = obs.get("visual", {})
    key = next((k for k in ("rgb_external_D455", "rgb_ego") if k in visual), None)
    if key is None:
        return
    img = _t(visual[key][0])
    Image.fromarray(img[..., :3].to(torch.uint8).cpu().numpy()).save(path)


def _scene_done(env):
    """Termination term: the envs whose scene the agent has finished (set by the agent before env.step).

    Resetting through a termination term lets Isaac Lab reset just those envs inside env.step(), with the
    task's reset events (new layout, colours, lights, ...) applied to them only.
    """
    done = getattr(env, "_agent_scene_done", None)
    return done if done is not None else torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


@configclass
class _AgentTerminationsCfg:
    scene_done = TerminationTermCfg(func=_scene_done, time_out=False)


def _configure(env_cfg):
    """Apply the command-line overrides to the task config."""
    env_cfg.seed = args_cli.seed
    if not args_cli.no_scene_seeds:
        seed_scenes_first(env_cfg.events)
    if getattr(env_cfg, "terminations", None) is not None and args_cli.keep_terminations:
        env_cfg.terminations.scene_done = TerminationTermCfg(func=_scene_done, time_out=False)
    else:
        if getattr(env_cfg, "terminations", None) is not None:
            # don't let the env reset in the middle of a pick-and-place (time out / first-success terminations)
            print("[INFO]: disabling the task's termination terms (pass --keep_terminations to keep them)", flush=True)
        env_cfg.terminations = _AgentTerminationsCfg()
    sky = getattr(env_cfg.scene, "sky_light", None)
    if env_cfg.scene.num_envs > 1 and sky is not None and not sky.prim_path.startswith("{ENV_REGEX_NS}"):
        # the task's dome light is one global prim: with envs resetting on their own, re-randomizing it would change
        # the sky in every env, mid-episode. Give each env its own dome (partitioned per env like the other lights).
        sky.prim_path = "{ENV_REGEX_NS}/" + sky.prim_path.rstrip("/").split("/")[-1]
    if args_cli.env_spacing is not None:
        env_cfg.scene.env_spacing = args_cli.env_spacing
    if env_cfg.scene.num_envs > 1 and not args_cli.close_view:
        # the task's viewport camera is a close-up at the world origin, which is between the envs once there are
        # several (they sit on a grid centred on the origin). Look at the whole grid instead: from behind the robots
        # (-x) and from the right (+y), high enough to see over each room's back (+x) and left (-y) walls.
        import math

        cols = math.ceil(math.sqrt(env_cfg.scene.num_envs))
        half = env_cfg.scene.env_spacing * (cols - 1) / 2
        env_cfg.viewer.lookat = (0.3, 0.0, 0.0)
        env_cfg.viewer.eye = (-(half + 2.0), half + 2.0, 1.2 * half + 1.5)
    cameras = [k for k in vars(env_cfg.scene) if k.startswith("camera_") and getattr(env_cfg.scene, k) is not None]
    for name in cameras:
        cam = getattr(env_cfg.scene, name)
        if args_cli.render_preset == "fast":
            from isaaclab_tasks.utils.presets import set_isaac_rtx_global_settings

            set_isaac_rtx_global_settings(
                cam.renderer_cfg, enable_translucency=False, enable_reflections=False, enable_global_illumination=False,
                enable_ambient_occlusion=False, antialiasing_mode="DLSS", dlss_mode=0,
                carb_settings={"rtx.reflections.enabled": False, "rtx.translucency.maxRefractionBounces": 1})
        if args_cli.rgb_only:
            cam.data_types = ["rgb"]
    if args_cli.camera_hz:
        # Isaac Lab renders every sim.render_interval physics steps, whatever the cameras' update_period, so
        # render less by raising the interval (a multiple of the decimation, i.e. every k-th env step)
        step_dt = env_cfg.sim.dt * env_cfg.decimation
        k = round(1.0 / (args_cli.camera_hz * step_dt))
        if k < 1 or abs(k * step_dt * args_cli.camera_hz - 1.0) > 1e-3:
            raise SystemExit(f"[ERROR]: --camera_hz must divide the env rate ({1 / step_dt:g} Hz)")
        env_cfg.sim.render_interval = env_cfg.decimation * k
        print(f"[INFO]: rendering every {k} env step(s) ({args_cli.camera_hz:g} Hz)", flush=True)
    if args_cli.rgb_only:
        visual = env_cfg.observations.visual
        for term in list(vars(visual)):
            if term.startswith(("depth_", "instance_id_seg_")):
                setattr(visual, term, None)


class VialEpisodeRecorder:
    """Records one LeRobot episode per vial, for every parallel env, into one dataset.

    Each env buffers its current episode in CPU RAM. ("start", vial) opens an episode, ("success", vial)
    hands it to the dataset writer and ("discard", vial, reason) drops it; ("phase", vial, phase, scene) sets the
    task string of the following frames, through ``labeler`` (utils/vial_instructions.py). Frames are the env's
    observations and the joint targets sent to the sim, converted to the leader-arm units the teleop
    datasets use, subsampled from the env rate to ``fps``. One LeRobotRecorder is used only as the
    dataset writer (its background thread encodes and saves the queued episodes).
    """

    def __init__(self, env, repo_id, repo_root, task_name, fps, buffer_s, target=None, labeler=None):
        from sim_to_real_so101.utils.lerobot_interface import LeRobotSO101Interface
        from sim_to_real_so101.utils.lerobot_recorder import LeRobotRecorder

        u = env.unwrapped
        self.env = u
        cameras = {}
        for key in u.scene.keys():
            if key.startswith("camera_"):
                c = getattr(u.scene.cfg, key)
                cameras[key.replace("camera_", "")] = {"height": c.height, "width": c.width}
        self.cameras = cameras
        self.iface = LeRobotSO101Interface(device="cpu", port="", id="", cameras=cameras, fps=fps, kind="leader")
        self.writer = LeRobotRecorder(task_name=task_name, repo_id=repo_id, dataset_root=repo_root, fps=fps,
                                      device="cpu", cameras=cameras, show_progress=False)
        self.writer.init_dataset()
        self.fps = fps
        # task string of each frame (--label_mode, --instructions); the default one stores task_name throughout
        from sim_to_real_so101.utils.vial_instructions import InstructionLabeler
        self.labeler = labeler or InstructionLabeler(task=task_name)
        self.task_name = task_name
        self.stride = max(1, round(1.0 / (fps * u.step_dt)))
        # with --camera_hz only every render_interval-th physics step renders: capture exactly those steps
        self.render_every = u.cfg.sim.render_interval // u.cfg.decimation
        if self.render_every > 1 and self.render_every != self.stride:
            raise SystemExit(f"[ERROR]: --camera_hz must equal --record_fps ({fps}) when recording")
        self.max_frames = int(buffer_s * fps)
        n = u.num_envs
        self.active = [None] * n  # vial being recorded per env
        self.frames = [None] * n  # per env: dict of lists
        self.first = [0] * n
        self.overflow = [False] * n
        self.labels = [None] * n  # per env: EpisodeLabels of the open episode
        self.scene_info = [{} for _ in range(n)]  # per env: scene number and seed of the scene it runs
        self.episode_info = [None] * n  # per env: metadata of the open episode
        self.queued = 0
        self.retried = 0  # saved episodes with more than one attempt
        self.saved_frames = 0
        self.target = target  # stop after this many saved episodes (None: no limit)
        self.on_end = None  # on_end(env id, vial, saved, instruction): an open episode was saved or dropped
        self.end_layout = {}  # env id -> its layout when the controller reported a success, before env.step
        print(f"[RECORD] dataset {repo_root}, cameras {list(cameras)}, {fps} fps (every {self.stride} env steps), "
              f"{n} env(s)", flush=True)

    def set_scene(self, i, scene, scene_seed):
        self.scene_info[i] = {"scene": scene, "env_id": i, "scene_seed": scene_seed}

    def write_run(self, record):
        """Append this invocation's record to meta/recording_runs.jsonl."""
        path = os.path.join(str(self.writer.dataset_root), "meta", "recording_runs.jsonl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def _layout(self, i):
        try:
            return scene_layout(self.env, i, frame="robot")
        except Exception as e:  # noqa: BLE001 (documentation only, never stop a recording for it)
            return {"error": repr(e)}

    def _tag(self, i):
        return f" env{i}" if len(self.active) > 1 else ""

    def _drop(self, i, why):
        vial = self.active[i]
        print(f"[RECORD{self._tag(i)}] discarded {vial}: {why}", flush=True)
        self.active[i], self.frames[i] = None, None
        if self.on_end is not None:
            self.on_end(i, vial, False, None)

    def before_step(self, events_per_env):
        """Read the layout of each env that reported a success this step, before env.step: a scene that finishes
        with that pick is reset inside env.step, and the layout read in handle() would be the next scene's."""
        for i, events in enumerate(events_per_env):
            if any(ev[0] == "success" and self.active[i] == ev[1] for ev in events):
                self.end_layout[i] = self._layout(i)

    def handle(self, i, events, step):
        """Episode boundaries for env i, from the events its controller emitted this step."""
        for ev in events:
            kind, vial = ev[0], ev[1]
            if kind == "start":
                if self.active[i] is not None:
                    self._drop(i, "a new episode started before it ended")
                if ((ev[2] if len(ev) > 2 and isinstance(ev[2], dict) else {}).get("request") or {}).get("record") is False:
                    print(f"[RECORD{self._tag(i)}] {vial}: transit pick, not recorded", flush=True)
                    continue
                self.active[i], self.first[i], self.overflow[i] = vial, step, False
                self.frames[i] = {"action": [], "state": [], "task": [], **{c: [] for c in self.cameras}}
                info = ev[2] if len(ev) > 2 and isinstance(ev[2], dict) else {}
                scene = self.scene_info[i]
                # the episode's own label RNG: the same scene and pick get the same draw, whatever ran before
                rng = (random.Random(f"{scene['scene_seed']}/{info.get('pick_index')}")
                       if scene.get("scene_seed") is not None else None)
                self.labels[i] = self.labeler.episode(request=info.get("request"), rng=rng)
                self.episode_info[i] = {**scene, "pick_index": info.get("pick_index"),
                                        "vials_off_rack": info.get("vials_off_rack"), "request": info.get("request"),
                                        "layout_start": self._layout(i)}
                print(f"[RECORD{self._tag(i)}] episode started: {vial}", flush=True)
            elif kind == "phase" and self.active[i] == vial:
                before = self.labels[i].task
                task = self.labels[i].on_phase(ev[2], ev[3] if len(ev) > 3 else None, len(self.frames[i]["action"]))
                if task != before:
                    print(f"[RECORD{self._tag(i)}] {vial}: {task!r}", flush=True)
            elif kind == "discard" and self.active[i] == vial:
                self._drop(i, ev[2])
            elif kind == "success" and self.active[i] == vial:
                f = self.frames[i]
                n = len(f["action"])
                if self.target_reached:
                    self._drop(i, f"--num_dataset_episodes {self.target} already reached")
                elif self.overflow[i]:
                    self._drop(i, f"longer than --record_buffer_s ({self.max_frames} frames)")
                elif n == 0:
                    self._drop(i, "no frames")
                else:
                    episode = {
                        "action_buffers": np.stack(f["action"]),
                        "observation_buffer_tensor": np.stack(f["state"]),
                        "rgb_buffer_tensors": {c: np.stack(f[c]) for c in self.cameras},
                        "total_frames": n,
                    }
                    tasks = [self.task_name if t is None else t for t in f["task"]]
                    if any(t != self.task_name for t in tasks):
                        episode["tasks"] = tasks
                    info = ev[2] if len(ev) > 2 and isinstance(ev[2], dict) else {}
                    episode["meta"] = {  # -> meta/scene_labels.jsonl
                        "vial": vial, **(self.episode_info[i] or {}), "attempts": info.get("attempts"),
                        "instruction": tasks[0], "layout_end": self.end_layout.pop(i, None) or self._layout(i),
                        **self.labels[i].meta()}
                    self.writer.episode_queue.put(episode)
                    self.queued += 1
                    self.retried += int((info.get("attempts") or 1) > 1)
                    self.saved_frames += n
                    progress = f"{self.queued}/{self.target}" if self.target else f"{self.queued}"
                    runs = []  # (task, frames) in order
                    for t in tasks:
                        if runs and runs[-1][0] == t:
                            runs[-1][1] += 1
                        else:
                            runs.append([t, 1])
                    labels = " -> ".join(f"{t!r} ({k})" for t, k in runs) if len(runs) > 1 or tasks[0] != self.task_name else ""
                    print(f"[RECORD{self._tag(i)}] episode saved: {vial}, {n} frames ({n / self.fps:.1f} s)"
                          + (f", {labels}" if labels else "") + f" [{progress}]", flush=True)
                    self.active[i], self.frames[i] = None, None
                    if self.on_end is not None:
                        self.on_end(i, vial, True, tasks[0])

    def capture(self, env, obs, actions, step):
        """Append this step's frame for every env that is recording (one GPU->CPU copy for all)."""
        u = self.env
        if self.render_every > 1:
            if u._sim_step_counter % u.cfg.sim.render_interval:
                return  # no new image this step
            envs = [i for i, v in enumerate(self.active) if v is not None and not self.overflow[i]]
        else:
            envs = [i for i, v in enumerate(self.active)
                    if v is not None and (step - self.first[i]) % self.stride == 0 and not self.overflow[i]]
        if not envs:
            return
        idx = torch.tensor(envs, device=actions.device)
        act = self.iface_batch(actions[idx, :].cpu())
        state = self.iface_batch(_t(obs["policy"]["joint_pos_obs"])[idx].cpu())
        rgb = {c: _t(obs["visual"][f"rgb_{c}"])[idx][..., :3].to(torch.uint8).cpu().numpy() for c in self.cameras}
        for k, i in enumerate(envs):
            f = self.frames[i]
            if len(f["action"]) >= self.max_frames:
                self.overflow[i] = True
                continue
            f["action"].append(act[k])
            f["state"].append(state[k])
            f["task"].append(self.labels[i].task)
            for c in self.cameras:
                f[c].append(rgb[c][k])

    def iface_batch(self, q_rad):
        return np.stack([self.iface.get_raw_actions_from_radians(q.to(torch.float32)).numpy() for q in q_rad])

    @property
    def target_reached(self):
        return self.target is not None and self.queued >= self.target

    def abort_open_episode(self, i, why="the scene ended before the vial was placed"):
        if self.active[i] is not None:
            self._drop(i, why)

    def abort_open_episodes(self, why="the run stopped before the vial was placed"):
        for i in range(len(self.active)):
            self.abort_open_episode(i, why)

    def backlog(self):
        return self.writer.episode_queue.qsize()

    def wait_until_written(self, stall_s=300):
        """The writer saves episodes on a background thread; wait for it before exiting."""
        last, t = -1, time.time()
        while self.writer.num_recorded_episodes < self.queued:
            if self.writer.num_recorded_episodes != last:
                last, t = self.writer.num_recorded_episodes, time.time()
            elif time.time() - t > stall_s:
                print(f"[RECORD] WARNING: writer stalled, {self.writer.num_recorded_episodes}/{self.queued} episodes written", flush=True)
                return
            time.sleep(0.5)
        print(f"[RECORD] {self.writer.num_recorded_episodes} episode(s) written to {self.writer.dataset_root}", flush=True)


def main():
    if args_cli.episodes is not None:
        print("[WARNING]: --episodes counts scenes (env resets), not dataset episodes; it is now called --scenes. "
              "Use --num_dataset_episodes to stop after a number of saved episodes.", flush=True)
        if args_cli.scenes is None:
            args_cli.scenes = args_cli.episodes
    recording = all([args_cli.repo_id, args_cli.repo_root, args_cli.task_name])
    if args_cli.num_dataset_episodes is not None and not recording:
        raise SystemExit("[ERROR]: --num_dataset_episodes needs recording (--repo_id, --repo_root and --task_name)")
    if args_cli.scenes is not None:
        n_scenes = args_cli.scenes
    else:
        n_scenes = 10**9 if args_cli.num_dataset_episodes is not None else 1
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    _configure(env_cfg)
    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    n_envs = u.num_envs
    if n_envs > 1:
        # keep each env's images the same as with one env (see utils/multi_env_render.py)
        n_visuals = uninstance_env_visuals(env)
        n_lights = partition_env_lights(env)
        dof = compensate_tiled_dof(env)
        print(f"[INFO]: {n_envs} envs: {n_visuals} instanced visuals made per-env (own materials), "
              f"{n_lights} lights tagged with their env's render partition"
              + (f", depth of field compensated for the tiled render ({', '.join(dof)})" if dof else ""), flush=True)
    if args_cli.frames_dir:
        os.makedirs(args_cli.frames_dir, exist_ok=True)
    recorder = None
    if any([args_cli.repo_id, args_cli.repo_root, args_cli.task_name]):
        if not all([args_cli.repo_id, args_cli.repo_root, args_cli.task_name]):
            raise SystemExit("[ERROR]: recording needs --repo_id, --repo_root and --task_name")
        from sim_to_real_so101.utils.vial_instructions import InstructionLabeler
        labeler = InstructionLabeler(mode=args_cli.label_mode, instructions=args_cli.instructions,
                                     task=args_cli.task_name, reorient_task=args_cli.reorient_task,
                                     generic_prob=args_cli.generic_prob,
                                     seed=args_cli.seed)
        print(f"[RECORD] labels: --label_mode {args_cli.label_mode}, --instructions {args_cli.instructions}"
              + (", left/right from the robot's point of view" if args_cli.instructions == "scene" else ""), flush=True)
        if args_cli.instructions == "scene" and args_cli.target_order != "random":
            print("[WARNING]: --instructions scene with --target_order heuristic: the target follows from the layout, "
                  "so a policy can ignore the instruction; use --target_order random", flush=True)
        recorder = VialEpisodeRecorder(env, args_cli.repo_id, args_cli.repo_root, args_cli.task_name,
                                       args_cli.record_fps, args_cli.record_buffer_s, target=args_cli.num_dataset_episodes,
                                       labeler=labeler)

    pp_cfg = PickPlaceCfg(max_attempts=args_cli.max_attempts, max_attempt_s=args_cli.max_attempt_s,
                          avoid_scene=not args_cli.no_scene_avoidance, target_order=args_cli.target_order,
                          target_seed=args_cli.seed, return_home=not args_cli.no_return_home,
                          describe_scene=recorder is not None and args_cli.instructions == "scene")
    if args_cli.scenes is None and args_cli.num_dataset_episodes is None:
        n_scenes = n_envs
    scene_seeds = not args_cli.no_scene_seeds
    if scene_seeds and args_cli.keep_terminations:
        print("[WARNING]: --keep_terminations: an env the task itself resets gets an unseeded scene", flush=True)
    if recorder is not None:
        from sim_to_real_so101.utils.run_info import run_record

        recorder.write_run(run_record(args_cli, first_episode_index=recorder.writer.dataset.meta.total_episodes,
                                      num_envs=n_envs,
                                      scene_seed_first=args_cli.seed + args_cli.scene_seed_offset + args_cli.first_scene,
                                      resumed=RESUMED,
                                      env_step_dt=u.step_dt, return_home=pp_cfg.return_home))
    # reset inside inference mode: the task's grasp/placement terms keep state tensors that were
    # created during env.step() (inference mode) and are updated in place on reset
    with torch.inference_mode():
        obs, _ = env.reset()
    u._agent_scene_done = torch.zeros(n_envs, dtype=torch.bool, device=u.device)
    u.scene_seeds = {}  # env id -> seed of the scene its reset in this step starts (read by mdp.reseed_scene)
    ctrls = [VialPickPlaceController(env, max_vials=args_cli.max_vials, cfg=pp_cfg, env_id=i, target_fn=PLAN)
             for i in range(n_envs)]
    if PLAN is not None:
        if recorder is None:
            raise SystemExit("[ERROR]: --plan needs recording (--repo_id and --repo_root)")
        recorder.on_end = PLAN.on_episode_end
        print(f"[PLAN] {args_cli.plan}, split {args_cli.split}: quotas {PLAN.row_quota}, by vials on the table "
              f"{PLAN.count_quota}; scene seeds from "
              f"{args_cli.seed + args_cli.scene_seed_offset + args_cli.first_scene}", flush=True)
    robot = u.scene["robot"]
    hold = _t(robot.data.default_joint_pos)[:, :6].clone()  # action of an env that has no scene to run
    # each env is "running" a scene, "waiting" for its reset (one env is reset per step, so that each scene can be
    # seeded on its own), or "idle" (no more scenes wanted)
    state = ["idle"] * n_envs
    queue = deque()  # waiting envs, in the order their scenes ended
    claimed = min(n_envs, n_scenes)  # scenes started or promised to a waiting env
    started = args_cli.first_scene  # scenes started: the next scene's number
    scene_of = [None] * n_envs  # scene number each env is running
    scene_step = [0] * n_envs
    scene_t0 = [time.time()] * n_envs

    def scene_seed(k):
        return args_cli.seed + args_cli.scene_seed_offset + k

    def start_scene(i, seeded):
        """Env i (just reset) runs the next scene."""
        nonlocal started
        scene_of[i], started = started, started + 1
        scene_step[i], scene_t0[i] = 0, time.time()
        seed = scene_seed(scene_of[i]) if seeded else None
        if PLAN is not None:
            PLAN.release_env(i)
        ctrls[i].reset(scene_seed=seed)
        if recorder is not None:
            recorder.set_scene(i, scene_of[i], seed)
        state[i] = "running"
        if n_envs > 1 or seeded:
            print(f"[INFO]: scene {scene_of[i]} started in env{i}" + (f", seed {seed}" if seeded else ""), flush=True)

    for i in range(claimed):
        if scene_seeds:
            state[i] = "waiting"
            queue.append(i)
        else:
            start_scene(i, False)
    n_done, total_placed, step, env_steps = 0, 0, 0, 0
    t_start = t_report = time.time()
    placed_at_report, steps_at_report = 0, 0
    stop_reason = None

    def finish_scene(i, how):
        """Log env i's finished scene. Returns whether the env gets another one."""
        nonlocal n_done, total_placed, claimed
        c = ctrls[i]
        n_done += 1
        total_placed += len(c.placed)
        skipped = ", ".join(f"{n} ({r})" for n, r in c.skipped.items()) or "none"
        tag = f" (env{i})" if n_envs > 1 else ""
        print(f"[INFO]: scene {scene_of[i]}{tag} {how}: placed {c.placed}, skipped {skipped}, {scene_step[i]} steps, "
              f"{time.time() - scene_t0[i]:.0f} s wall, rack moved at most {c.max_rack_shift[0]*1000:.1f} mm / "
              f"{c.max_rack_shift[1]:.1f} deg during an episode", flush=True)
        if claimed < n_scenes and not (recorder is not None and recorder.target_reached):
            claimed += 1
            return True
        state[i] = "idle"
        return False

    paused_s = 0.0  # time the sim waited for the writer
    while simulation_app.is_running() and any(s != "idle" for s in state):
        if recorder is not None and recorder.backlog() >= args_cli.max_writer_backlog:
            # the sim only advances in env.step, so pausing here changes nothing in the episodes
            t_pause = time.time()
            print(f"[RECORD] writer backlog {recorder.backlog()}: pausing the sim until it is down to "
                  f"{args_cli.max_writer_backlog // 2}", flush=True)
            while recorder.backlog() > args_cli.max_writer_backlog // 2:
                time.sleep(0.5)
            paused_s += time.time() - t_pause
        with torch.inference_mode():
            actions = hold.clone()
            for i, c in enumerate(ctrls):
                if state[i] == "running":
                    actions[i] = c.step()[0]
                    hold[i] = actions[i]
                    scene_step[i] += 1
                    if not c.done and args_cli.max_steps is not None and scene_step[i] >= args_cli.max_steps:
                        print(f"[WARNING]: scene {scene_of[i]} hit --max_steps {args_cli.max_steps} before finishing", flush=True)
                        c.done = True
            finished = [i for i, c in enumerate(ctrls) if state[i] == "running" and c.done]
            for i in finished:
                if finish_scene(i, "done"):
                    state[i] = "waiting"
                    queue.append(i)
            # the envs reset inside this env.step (termination term): one with scene seeds, so that the reset events
            # draw from its own seed only; every waiting env without
            renew = [queue.popleft()] if scene_seeds and queue else (list(queue) if not scene_seeds else [])
            if not scene_seeds:
                queue.clear()
            u.scene_seeds = {i: scene_seed(started + k) for k, i in enumerate(renew)} if scene_seeds else {}
            u._agent_scene_done.zero_()
            u._agent_scene_done[renew] = True
            if recorder is not None:
                recorder.before_step([c.events for c in ctrls])
            obs, _, terminated, truncated, _ = env.step(actions)
            u.scene_seeds = {}
            # the task's own terminations (--keep_terminations) can also reset an env, mid-scene
            ended_by_env = [i for i in (terminated | truncated).nonzero().flatten().tolist()
                            if i not in renew and state[i] == "running" and i not in finished]
            if recorder is not None:
                for i, c in enumerate(ctrls):
                    recorder.handle(i, c.events, step)
                for i in finished + ended_by_env + renew:
                    recorder.abort_open_episode(i)  # before capture: reset envs' obs show the next scene
                recorder.capture(env, obs, actions, step)
        for c in ctrls:
            c.events.clear()
        for i in renew:
            start_scene(i, scene_seeds)
        for i in ended_by_env:
            if finish_scene(i, "ended by the env"):
                start_scene(i, False)  # the env already reset it: a new, unseeded scene
        for i in finished + ended_by_env:
            if state[i] == "idle":
                hold[i] = _t(robot.data.joint_pos)[i, :6]
        env_steps += len([i for i in range(n_envs) if state[i] == "running" or i in finished])
        if args_cli.frames_dir and step % args_cli.frames_every == 0:
            _save_frame(obs, os.path.join(args_cli.frames_dir, f"s{scene_of[0] or 0:03d}_{step:06d}.png"))
        if recorder is not None and recorder.target_reached:
            stop_reason = f"{recorder.queued} dataset episodes saved (--num_dataset_episodes)"
            break
        step += 1
        if time.time() - t_report > args_cli.report_s:
            dt = time.time() - t_report
            placed_now = total_placed + sum(len(c.placed) for i, c in enumerate(ctrls) if state[i] == "running")
            print(f"[INFO]: {time.time() - t_start:.0f} s: {n_done} scene(s) done, {placed_now} vials placed | last "
                  f"{dt:.0f} s: {(step - steps_at_report) / dt:.1f} steps/s, {3600 * (placed_now - placed_at_report) / dt:.0f} "
                  f"vials/h" + (f", {recorder.queued} episodes saved, writer backlog {recorder.backlog()}, paused "
                                f"for the writer {paused_s:.0f} s" if recorder else "")
                  + (f" | plan: {PLAN.progress()}" if PLAN is not None else ""), flush=True)
            t_report, placed_at_report, steps_at_report = time.time(), placed_now, step
    if stop_reason:
        print(f"[INFO]: {stop_reason}, stopping", flush=True)
    if recorder is not None:
        recorder.abort_open_episodes()
    for i in range(n_envs):
        if state[i] == "running":
            total_placed += len(ctrls[i].placed)
    wall = time.time() - t_start
    print(f"[INFO]: placed {total_placed} vials in {n_done} finished scene(s) over {n_envs} env(s), {step} steps "
          f"({env_steps} env-steps), {wall:.0f} s wall: {step / max(wall, 1e-6):.1f} steps/s, "
          f"{3600 * total_placed / max(wall, 1e-6):.0f} vials/h", flush=True)
    if recorder is not None:
        print(f"[RECORD] {recorder.retried} of {recorder.queued} saved episode(s) had a retry "
              f"({100 * recorder.retried / max(recorder.queued, 1):.0f}%)", flush=True)
        recorder.wait_until_written()
        if PLAN is not None:
            report = {**PLAN.report(), "scenes": n_done, "retried": recorder.retried, "saved": recorder.queued}
            if RESUMED is not None:  # scenes, retried and saved count this last recording only
                report["resumed"] = RESUMED
            path = os.path.join(str(recorder.writer.dataset_root), "meta", "datagen_report.json")
            with open(path, "w") as f:
                json.dump(report, f, indent=1)
            print(f"[PLAN] {'all quotas filled' if PLAN.finished else 'NOT all quotas filled'}: {PLAN.progress()}; "
                  f"report in {path}", flush=True)
        if recorder.labeler.mode == "phase" or recorder.labeler.instructions == "scene":
            # LeRobot lists each episode's tasks (meta/episodes) in set order; put them in the order they appear
            from sim_to_real_so101.scripts.relabel_dataset import fix_episode_task_order
            fix_episode_task_order(recorder.writer.dataset_root)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
