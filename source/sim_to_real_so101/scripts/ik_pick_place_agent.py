"""Scripted IK agent: pick the vials and place them upright in the rack.

Runs on the Vials-To-Rack tasks with privileged sim state (no leader arm needed):

    python -m sim_to_real_so101.scripts.ik_pick_place_agent --viz kit            # NoWalls-DR task
    python -m sim_to_real_so101.scripts.ik_pick_place_agent --task Lerobot-So101-Teleop-Vials-To-Rack --scenes 5

Record a LeRobot dataset, one episode per vial (retries stay in the episode; a vial that is given up on
is discarded). A scene (env reset) gives up to 3 dataset episodes per env; --num_dataset_episodes stops the
run once that many are saved. --num_envs runs that many copies of the scene in parallel, each recording its
own episodes into the same dataset:

    python -m sim_to_real_so101.scripts.ik_pick_place_agent --num_dataset_episodes 50 --num_envs 4 \\
        --repo_id local/so101_vials_ik --repo_root datasets/so101_vials_ik --task_name "Put the vial in the rack"

Look for "[PICKPLACE]" (controller) and "[RACK]" (the task's own success check) in the log.
See docs/ik-pick-place.md for how it works.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Scripted IK pick-and-place agent for the vials-to-rack tasks.")
parser.add_argument("--task", type=str, default="Lerobot-So101-Teleop-Vials-To-Rack-NoWalls-DR", help="Name of the task.")
parser.add_argument("--scenes", type=int, default=None,
                    help="Number of scenes (env resets, each with a new layout in every env) to run. Default: 1, or as "
                         "many as --num_dataset_episodes needs.")
parser.add_argument("--episodes", type=int, default=None,
                    help="Deprecated alias for --scenes (it counts scenes, not dataset episodes).")
parser.add_argument("--num_dataset_episodes", type=int, default=None,
                    help="Stop once this many dataset episodes (placed vials, over all envs) have been saved. Needs recording.")
parser.add_argument("--num_envs", type=int, default=1,
                    help="Parallel copies of the scene. All of them reset together once every env has finished its vials.")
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
parser.add_argument("--max_vials", type=int, default=None, help="Stop after placing this many vials per env (default: all).")
parser.add_argument("--max_steps", type=int, default=None,
                    help="Hard step cap per scene (default: none; a scene ends when every vial is placed or skipped).")
parser.add_argument("--keep_terminations", action="store_true", default=False,
                    help="Keep the task's termination terms (the -Eval tasks time out after 7.5 s and end at the first placed vial).")
parser.add_argument("--seed", type=int, default=101, help="Environment seed.")
parser.add_argument("--max_attempts", type=int, default=3, help="Pick-and-place attempts per vial before it is given up on.")
parser.add_argument("--max_attempt_s", type=float, default=120.0, help="Sim seconds per attempt before it is aborted.")
parser.add_argument("--frames_dir", type=str, default=None, help="Save env 0's external-camera PNGs here (debugging).")
parser.add_argument("--frames_every", type=int, default=15, help="Save every N-th frame.")
parser.add_argument("--repo_id", type=str, default=None, help="Dataset repo id (recording needs repo_id, repo_root and task_name).")
parser.add_argument("--repo_root", type=str, default=None, help="Dataset folder (appended to if it exists).")
parser.add_argument("--task_name", type=str, default=None, help="Task string stored with every frame.")
parser.add_argument("--record_fps", type=int, default=30, help="Dataset fps; env steps are subsampled to it.")
parser.add_argument("--record_buffer_s", type=float, default=120.0,
                    help="Longest episode buffered per env, in seconds (CPU RAM: ~1.6 MB per frame for the two cameras). "
                         "Longer episodes are discarded.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import os
import time

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

import sim_to_real_so101.tasks  # noqa: F401
from sim_to_real_so101.utils.multi_env_render import compensate_tiled_dof, partition_env_lights
from sim_to_real_so101.utils.vial_pick_place import PickPlaceCfg, VialPickPlaceController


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


def _configure(env_cfg):
    """Apply the command-line overrides to the task config."""
    env_cfg.seed = args_cli.seed
    if getattr(env_cfg, "terminations", None) is not None and not args_cli.keep_terminations:
        # don't let the env reset in the middle of a pick-and-place (time out / first-success terminations)
        print("[INFO]: disabling the task's termination terms (pass --keep_terminations to keep them)", flush=True)
        env_cfg.terminations = None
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
    hands it to the dataset writer and ("discard", vial, reason) drops it. Frames are the env's
    observations and the joint targets sent to the sim, converted to the leader-arm units the teleop
    datasets use, subsampled from the env rate to ``fps``. One LeRobotRecorder is used only as the
    dataset writer (its background thread encodes and saves the queued episodes).
    """

    def __init__(self, env, repo_id, repo_root, task_name, fps, buffer_s, target=None):
        from sim_to_real_so101.utils.lerobot_interface import LeRobotSO101Interface
        from sim_to_real_so101.utils.lerobot_recorder import LeRobotRecorder

        u = env.unwrapped
        cameras = {}
        for key in u.scene.keys():
            if key.startswith("camera_"):
                c = getattr(u.scene.cfg, key)
                cameras[key.replace("camera_", "")] = {"height": c.height, "width": c.width}
        self.cameras = cameras
        self.iface = LeRobotSO101Interface(device="cpu", port="", id="", cameras=cameras, fps=fps, kind="leader")
        self.writer = LeRobotRecorder(task_name=task_name, repo_id=repo_id, dataset_root=repo_root, fps=fps,
                                      device="cpu", cameras=cameras)
        self.writer.init_dataset()
        self.fps = fps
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
        self.queued = 0
        self.saved_frames = 0
        self.target = target  # stop after this many saved episodes (None: no limit)
        print(f"[RECORD] dataset {repo_root}, cameras {list(cameras)}, {fps} fps (every {self.stride} env steps), "
              f"{n} env(s)", flush=True)

    def _tag(self, i):
        return f" env{i}" if len(self.active) > 1 else ""

    def _drop(self, i, why):
        print(f"[RECORD{self._tag(i)}] discarded {self.active[i]}: {why}", flush=True)
        self.active[i], self.frames[i] = None, None

    def handle(self, i, events, step):
        """Episode boundaries for env i, from the events its controller emitted this step."""
        for ev in events:
            kind, vial = ev[0], ev[1]
            if kind == "start":
                if self.active[i] is not None:
                    self._drop(i, "a new episode started before it ended")
                self.active[i], self.first[i], self.overflow[i] = vial, step, False
                self.frames[i] = {"action": [], "state": [], **{c: [] for c in self.cameras}}
                print(f"[RECORD{self._tag(i)}] episode started: {vial}", flush=True)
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
                    self.writer.episode_queue.put({
                        "action_buffers": np.stack(f["action"]),
                        "observation_buffer_tensor": np.stack(f["state"]),
                        "rgb_buffer_tensors": {c: np.stack(f[c]) for c in self.cameras},
                        "total_frames": n,
                    })
                    self.queued += 1
                    self.saved_frames += n
                    progress = f"{self.queued}/{self.target}" if self.target else f"{self.queued}"
                    print(f"[RECORD{self._tag(i)}] episode saved: {vial}, {n} frames ({n / self.fps:.1f} s) [{progress}]",
                          flush=True)
                    self.active[i], self.frames[i] = None, None

    def capture(self, env, obs, actions, step):
        """Append this step's frame for every env that is recording (one GPU->CPU copy for all)."""
        u = env.unwrapped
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
            for c in self.cameras:
                f[c].append(rgb[c][k])

    def iface_batch(self, q_rad):
        return np.stack([self.iface.get_raw_actions_from_radians(q.to(torch.float32)).numpy() for q in q_rad])

    @property
    def target_reached(self):
        return self.target is not None and self.queued >= self.target

    def abort_open_episodes(self):
        for i, v in enumerate(self.active):
            if v is not None:
                self._drop(i, "the scene ended before the vial was placed")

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
        n_lights = partition_env_lights(env)
        dof = compensate_tiled_dof(env)
        print(f"[INFO]: {n_envs} envs: {n_lights} lights tagged with their env's render partition"
              + (f", depth of field compensated for the tiled render ({', '.join(dof)})" if dof else ""), flush=True)
    if args_cli.frames_dir:
        os.makedirs(args_cli.frames_dir, exist_ok=True)
    recorder = None
    if any([args_cli.repo_id, args_cli.repo_root, args_cli.task_name]):
        if not all([args_cli.repo_id, args_cli.repo_root, args_cli.task_name]):
            raise SystemExit("[ERROR]: recording needs --repo_id, --repo_root and --task_name")
        recorder = VialEpisodeRecorder(env, args_cli.repo_id, args_cli.repo_root, args_cli.task_name,
                                       args_cli.record_fps, args_cli.record_buffer_s, target=args_cli.num_dataset_episodes)

    pp_cfg = PickPlaceCfg(max_attempts=args_cli.max_attempts, max_attempt_s=args_cli.max_attempt_s)
    total_placed, total_steps, n_batches, t_start = 0, 0, 0, time.time()
    for batch in range(n_scenes):
        # reset inside inference mode: the task's grasp/placement terms keep state tensors that were
        # created during env.step() (inference mode) and are updated in place on reset
        with torch.inference_mode():
            obs, _ = env.reset()
        ctrls = [VialPickPlaceController(env, max_vials=args_cli.max_vials, cfg=pp_cfg, env_id=i) for i in range(n_envs)]
        print(f"[INFO]: scene {batch} ({n_envs} env(s))", flush=True)
        step, t_batch = 0, time.time()
        while simulation_app.is_running():
            if args_cli.max_steps is not None and step >= args_cli.max_steps:
                print(f"[WARNING]: scene {batch} hit --max_steps {args_cli.max_steps} before finishing", flush=True)
                break
            with torch.inference_mode():
                actions = torch.cat([c.step() for c in ctrls], 0)
                obs, _, terminated, truncated, _ = env.step(actions)
                if recorder is not None:
                    for i, c in enumerate(ctrls):
                        recorder.handle(i, c.events, step)
                    recorder.capture(env, obs, actions, step)
            for c in ctrls:
                c.events.clear()
            if args_cli.frames_dir and step % args_cli.frames_every == 0:
                _save_frame(obs, os.path.join(args_cli.frames_dir, f"b{batch:02d}_{step:05d}.png"))
            if bool(terminated.any()) or bool(truncated.any()):
                print(f"[INFO]: scene ended by the env at step {step} (terminated={bool(terminated.any())})", flush=True)
                break
            if all(c.done for c in ctrls):
                break
            if recorder is not None and recorder.target_reached:
                print(f"[INFO]: {recorder.queued} dataset episodes saved (--num_dataset_episodes), stopping", flush=True)
                break
            step += 1
        if recorder is not None:
            recorder.abort_open_episodes()
        placed = sum(len(c.placed) for c in ctrls)
        total_placed += placed
        total_steps += step
        n_batches += 1
        dt = time.time() - t_batch
        for i, c in enumerate(ctrls):
            skipped = ", ".join(f"{n} ({r})" for n, r in c.skipped.items()) or "none"
            print(f"[INFO]: scene {batch} env{i}: placed {c.placed}, skipped {skipped}", flush=True)
        print(f"[INFO]: scene {batch}: {placed} vials in {step} steps, {dt:.0f} s wall "
              f"({step / max(dt, 1e-6):.1f} steps/s, {3600 * placed / max(dt, 1e-6):.0f} vials/h)"
              + (f", writer backlog {recorder.backlog()}" if recorder else ""), flush=True)
        if recorder is not None and recorder.target_reached:
            break

    wall = time.time() - t_start
    print(f"[INFO]: placed {total_placed} vials over {n_batches} scene(s) x {n_envs} env(s) in {wall:.0f} s wall "
          f"({3600 * total_placed / max(wall, 1e-6):.0f} vials/h)", flush=True)
    if recorder is not None:
        recorder.wait_until_written()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
