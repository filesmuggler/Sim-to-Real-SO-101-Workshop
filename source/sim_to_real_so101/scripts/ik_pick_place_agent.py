"""Scripted IK agent: pick the vials and place them upright in the rack.

Runs on the Vials-To-Rack tasks with privileged sim state (no leader arm needed):

    python -m sim_to_real_so101.scripts.ik_pick_place_agent --viz kit            # NoWalls-DR task
    python -m sim_to_real_so101.scripts.ik_pick_place_agent --task Lerobot-So101-Teleop-Vials-To-Rack --scenes 5

Record a LeRobot dataset, one episode per vial (retries stay in the episode; a vial that is given up on
is discarded). A scene (env reset) gives up to 3 dataset episodes; --num_dataset_episodes stops the run once
that many are saved:

    python -m sim_to_real_so101.scripts.ik_pick_place_agent --num_dataset_episodes 50 \
        --repo_id local/so101_vials_ik --repo_root datasets/so101_vials_ik --task_name "Put the vial in the rack"

Look for "[PICKPLACE]" (controller) and "[RACK]" (the task's own success check) in the log.
See docs/ik-pick-place.md for how it works.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Scripted IK pick-and-place agent for the vials-to-rack tasks.")
parser.add_argument("--task", type=str, default="Lerobot-So101-Teleop-Vials-To-Rack-NoWalls-DR", help="Name of the task.")
parser.add_argument("--scenes", type=int, default=None,
                    help="Number of scenes (env resets, each with a new layout) to run. Default: 1, or as many as "
                         "--num_dataset_episodes needs.")
parser.add_argument("--episodes", type=int, default=None,
                    help="Deprecated alias for --scenes (it counts scenes, not dataset episodes).")
parser.add_argument("--num_dataset_episodes", type=int, default=None,
                    help="Stop once this many dataset episodes (placed vials) have been saved. Needs recording.")
parser.add_argument("--max_vials", type=int, default=None, help="Stop after placing this many vials (default: all).")
parser.add_argument("--max_steps", type=int, default=None,
                    help="Hard step cap per episode (default: none; an episode ends when every vial is placed or skipped).")
parser.add_argument("--keep_terminations", action="store_true", default=False,
                    help="Keep the task's termination terms (the -Eval tasks time out after 7.5 s and end at the first placed vial).")
parser.add_argument("--seed", type=int, default=101, help="Environment seed.")
parser.add_argument("--max_attempts", type=int, default=3, help="Pick-and-place attempts per vial before it is given up on.")
parser.add_argument("--max_attempt_s", type=float, default=120.0, help="Sim seconds per attempt before it is aborted.")
parser.add_argument("--frames_dir", type=str, default=None, help="Save external-camera PNGs here (debugging).")
parser.add_argument("--frames_every", type=int, default=15, help="Save every N-th frame.")
parser.add_argument("--repo_id", type=str, default=None, help="Dataset repo id (recording needs repo_id, repo_root and task_name).")
parser.add_argument("--repo_root", type=str, default=None, help="Dataset folder (appended to if it exists).")
parser.add_argument("--task_name", type=str, default=None, help="Task string stored with every frame.")
parser.add_argument("--record_fps", type=int, default=30, help="Dataset fps; env steps are subsampled to it.")
parser.add_argument("--record_buffer_s", type=float, default=120.0,
                    help="Longest episode the recorder buffers, in seconds (GPU memory: ~1.6 MB per frame for the two cameras). "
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
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

import sim_to_real_so101.tasks  # noqa: F401
from sim_to_real_so101.utils.vial_pick_place import PickPlaceCfg, VialPickPlaceController


def _save_frame(obs, path):
    from PIL import Image

    visual = obs.get("visual", {})
    key = next((k for k in ("rgb_external_D455", "rgb_ego") if k in visual), None)
    if key is None:
        return
    img = visual[key][0]
    img = img.torch if hasattr(img, "torch") else img
    Image.fromarray(img[..., :3].to(torch.uint8).cpu().numpy()).save(path)


class _Event:
    def __init__(self, name):
        self.event_name = name


class VialEpisodeRecorder:
    """Records one LeRobot episode per vial from the controller's episode events.

    ("start", vial) opens an episode, ("success", vial) saves it and ("discard", vial, reason) throws it
    away. Frames are the env's observations and the joint targets sent to the sim, converted to the
    leader-arm units the teleop datasets use, subsampled from the env rate to ``fps``.
    """

    def __init__(self, env, repo_id, repo_root, task_name, fps, buffer_s=120.0, target=None):
        from sim_to_real_so101.utils.lerobot_interface import LeRobotSO101Interface
        from sim_to_real_so101.utils.lerobot_recorder import LeRobotRecorder

        u = env.unwrapped
        cameras = {}
        for key in u.scene.keys():
            if key.startswith("camera_"):
                c = getattr(u.scene.cfg, key)
                cameras[key.replace("camera_", "")] = {"height": c.height, "width": c.width}
        self.iface = LeRobotSO101Interface(device=u.device, port="", id="", cameras=cameras, fps=fps, kind="leader")
        self.rec = LeRobotRecorder(task_name=task_name, repo_id=repo_id, dataset_root=repo_root, fps=fps,
                                   device=u.device, cameras=cameras)
        self.rec.capcity = int(buffer_s * fps)  # frames; buffers are allocated on the first frame
        self.rec.init_dataset()
        self.stride = max(1, round(1.0 / (fps * u.step_dt)))
        self.active = None  # vial being recorded
        self.overflow = False
        self.queued = 0
        self.target = target  # stop after this many saved episodes (None: no limit)
        print(f"[RECORD] dataset {repo_root}, cameras {list(cameras)}, {fps} fps (every {self.stride} env steps)", flush=True)

    def _cancel(self, why):
        self.rec.cancel_recording(_Event(self.rec.CANCEL_RECORDING_EVENT))
        print(f"[RECORD] discarded {self.active}: {why}", flush=True)
        self.active = None

    def handle(self, events, obs, action, step):
        """Call once per env step, after env.step(), with the events the controller emitted in that step."""
        for ev in events:
            kind, vial = ev[0], ev[1]
            if kind == "start":
                if self.active is not None:
                    self._cancel("a new episode started before it ended")
                self.active, self.overflow, self._first = vial, False, step
                print(f"[RECORD] episode started: {vial}", flush=True)
            elif kind == "discard" and self.active == vial:
                self._cancel(ev[2])
            elif kind == "success" and self.active == vial:
                if self.overflow:
                    self._cancel(f"longer than the recorder buffer ({self.rec.capcity} frames)")
                elif self.rec.current_frame == 0:
                    self._cancel("no frames")
                else:
                    n = self.rec.current_frame
                    self.rec.save_episode(_Event(self.rec.STOP_RECORDING_EVENT))
                    self.queued += 1
                    progress = f" [{self.queued}/{self.target}]" if self.target else f" [{self.queued}]"
                    print(f"[RECORD] episode saved: {vial}, {n} frames ({n / self.iface.fps:.1f} s){progress}", flush=True)
                    self.active = None
        if self.active is None or (step - self._first) % self.stride:
            return
        if self.rec.current_frame >= self.rec.capcity:
            self.overflow = True
            return
        real_action = self.iface.get_raw_actions_from_radians(action[0].to(torch.float32))
        real_obs, rgb, depth, seg = self.iface.sim_to_real_dataset_processor(obs["policy"]["joint_pos_obs"][0], obs["visual"])
        self.rec.push_frame_to_buffer(real_action, real_obs, rgb, depth, seg)

    @property
    def target_reached(self):
        return self.target is not None and self.queued >= self.target

    def abort_open_episode(self):
        if self.active is not None:
            self._cancel("the scene ended before the vial was placed")

    def wait_until_written(self, stall_s=180):
        """The recorder writes episodes on a background thread; wait for it before exiting."""
        last, t = -1, time.time()
        while self.rec.num_recorded_episodes < self.queued:
            if self.rec.num_recorded_episodes != last:
                last, t = self.rec.num_recorded_episodes, time.time()
            elif time.time() - t > stall_s:
                print(f"[RECORD] WARNING: writer stalled, {self.rec.num_recorded_episodes}/{self.queued} episodes written", flush=True)
                return
            time.sleep(0.5)
        print(f"[RECORD] {self.rec.num_recorded_episodes} episode(s) written to {self.rec.dataset_root}", flush=True)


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
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
    env_cfg.seed = args_cli.seed
    if getattr(env_cfg, "terminations", None) is not None and not args_cli.keep_terminations:
        # don't let the env reset in the middle of a pick-and-place (time out / first-success terminations)
        print("[INFO]: disabling the task's termination terms (pass --keep_terminations to keep them)", flush=True)
        env_cfg.terminations = None
    env = gym.make(args_cli.task, cfg=env_cfg)
    if args_cli.frames_dir:
        os.makedirs(args_cli.frames_dir, exist_ok=True)
    recorder = None
    if any([args_cli.repo_id, args_cli.repo_root, args_cli.task_name]):
        if not all([args_cli.repo_id, args_cli.repo_root, args_cli.task_name]):
            raise SystemExit("[ERROR]: recording needs --repo_id, --repo_root and --task_name")
        recorder = VialEpisodeRecorder(env, args_cli.repo_id, args_cli.repo_root, args_cli.task_name, args_cli.record_fps,
                                       args_cli.record_buffer_s, target=args_cli.num_dataset_episodes)

    results = []
    for episode in range(n_scenes):
        # reset inside inference mode: the task's grasp/placement terms keep state tensors that were
        # created during env.step() (inference mode) and are updated in place on reset
        with torch.inference_mode():
            obs, _ = env.reset()
        ctrl = VialPickPlaceController(
            env, max_vials=args_cli.max_vials,
            cfg=PickPlaceCfg(max_attempts=args_cli.max_attempts, max_attempt_s=args_cli.max_attempt_s))
        print(f"[INFO]: scene {episode}", flush=True)
        step = 0
        while simulation_app.is_running():
            if args_cli.max_steps is not None and step >= args_cli.max_steps:
                print(f"[WARNING]: scene {episode} hit --max_steps {args_cli.max_steps} before finishing", flush=True)
                break
            with torch.inference_mode():
                action = ctrl.step()
                obs, _, terminated, truncated, _ = env.step(action)
                if recorder is not None:
                    recorder.handle(ctrl.events, obs, action, step)
                ctrl.events.clear()
            if args_cli.frames_dir and step % args_cli.frames_every == 0:
                _save_frame(obs, os.path.join(args_cli.frames_dir, f"ep{episode:02d}_{step:05d}.png"))
            if bool(terminated.any()) or bool(truncated.any()):
                print(f"[INFO]: scene ended by the env at step {step} (terminated={bool(terminated.any())})", flush=True)
                break
            if ctrl.done:
                break
            if recorder is not None and recorder.target_reached:
                print(f"[INFO]: {recorder.queued} dataset episodes saved (--num_dataset_episodes), stopping", flush=True)
                break
            step += 1
        if recorder is not None:
            recorder.abort_open_episode()
        results.append((len(ctrl.placed), ctrl.placed, ctrl.failed, step))
        skipped = ", ".join(f"{n} ({r})" for n, r in ctrl.skipped.items()) or "none"
        print(f"[INFO]: scene {episode}: placed {ctrl.placed}, skipped {skipped}, steps {step}", flush=True)
        if recorder is not None and recorder.target_reached:
            break

    total = sum(r[0] for r in results)
    print(f"[INFO]: placed {total} vials over {len(results)} scene(s)", flush=True)
    if recorder is not None:
        recorder.wait_until_written()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
