# Scripted IK pick-and-place (vials to rack)

A scripted agent that picks the vials off the table and stands them upright in the rack, using
inverse kinematics on privileged sim state. It needs no leader arm. It is useful as a baseline, for checking
that a task is solvable, and as a starting point for generating demonstrations.

```bash
# inside the sim container; add --viz kit for a window
python -m sim_to_real_so101.scripts.ik_pick_place_agent --task Lerobot-So101-Teleop-Vials-To-Rack
python -m sim_to_real_so101.scripts.ik_pick_place_agent --task Lerobot-So101-Teleop-Vials-To-Rack --scenes 5 --max_vials 1
```

The controller logs each stage with `[PICKPLACE]`. The task's own success check prints
`[RACK] vial_N placed in rack` when a vial counts as placed.
`--frames_dir DIR` saves external-camera PNGs for debugging.

| File | What it does |
|---|---|
| [utils/so101_kinematics.py](../source/sim_to_real_so101/utils/so101_kinematics.py) | FK for the 5 arm joints, read from the robot USD's joint frames, and a batched Levenberg-Marquardt IK. Pure torch. |
| [utils/vial_pick_place.py](../source/sim_to_real_so101/utils/vial_pick_place.py) | The pick-and-place state machine (`VialPickPlaceController`). Returns absolute joint targets for the task's action term. |
| [scripts/ik_pick_place_agent.py](../source/sim_to_real_so101/scripts/ik_pick_place_agent.py) | Runs the controller on a task for N episodes. |

## Why it can't just "grab and drop it in"

The SO-101 has 5 arm joints, so the IK can't reach an arbitrary 6-D gripper pose. The gripper's
approach axis always lies in the vertical plane of the arm, and the jaw rolls about it.

1. **A rigid grasp fixes the angle between the approach axis and the vial axis.** A vial lying on
   the table ends up standing in a slot. If the gripper is to point down or sideways at the insert (not up,
   with the wrist under the vial), that angle must be 90° at the pick. In other words, the pick must be
   **straight down**, with the jaws closing across the vial and the gripper's +y axis towards the cap. Then
   pitching the wrist 90° stands the vial up cap-first, with the gripper horizontal and its camera
   mount on top, clear of the rack.
2. **Straight-down grasps don't reach the far vials.** With the wrist 15 cm above the fingertips, the arm
   runs out of reach at about 0.25 m from the base at table height. The vials start 0.25–0.34 m out.
   Tilted grasps do reach them.
3. **So far vials are regrasped.** The agent picks the vial with a tilted grasp and sets it down lying
   radially, cap outwards, at a free spot near the base. Every spot within ~0.2 m was reachable straight
   down. Then it re-picks the vial straight down.

The insert itself is reachable everywhere in the rack's randomization range with the gripper horizontal.

## How a vial is moved

1. **Pick.** If `IK(straight-down grasp)` converges for the vial (grasp points 62, 52 or 44 mm from the
   vial root towards the cap are tried in order), it picks directly. Otherwise it regrasps as above.
   The regrasp spot is the reachable candidate with the most clearance from the other vials and the rack.
2. **Rotate upright.** After lifting, the vial is turned upright where it is, away from the rack. Then it is
   carried over the target slot. Slots in the far row (from the base) are filled first, because the
   gripper body trails behind the vial and would hit vials already standing in the near row.
3. **Align and insert.** The slot holes leave about 2 mm of radial clearance around the vial body (hole
   radius 17.8 mm at the rim, vial body 15.7 mm). Hovering 2 cm above the rim, the controller re-reads the
   vial's pose *in the hand* and corrects the target until the vial bottom is within 0.7 mm of the slot
   axis (usually one iteration). It then lowers the vial 35 mm into the hole, as deep as the gripper's
   underside allows (computed from the grasp point), opens the jaw, and backs out horizontally. The vial
   drops the rest of the way.

IK targets are expressed in terms of what matters for each stage:

- **Pick:** TCP position plus the approach and jaw axes.
- **Tilted pick:** TCP position plus scalar constraints. These are "approach is β from vertical" and "jaws
  across the vial" (`AxisTarget(..., dot=...)`), because the full direction is slightly inconsistent with
  the arm's offset plane.
- **Insert:** vial-bottom position plus "vial axis up", with the vial's pose in the gripper measured after
  the grasp. Rotation about the vial axis is left free.

## When an episode ends

An episode ends only when every vial is in the rack or has been given up on. No timer cuts a pick-and-place
off half-way:

- **No step limit.** `--max_steps` is off by default. Set it only as a hard cap; the script warns if an
  episode hits it.
- **No env terminations.** The script switches off the task's termination terms, so the env never resets
  mid-transfer. The `-Eval` tasks would otherwise time out after 7.5 s and end at the first placed vial.
  `--keep_terminations` keeps them.
- **Retries.** A failed attempt (missed grasp, failed insert, no free regrasp spot) is followed by a recovery:
  the arm opens, backs off upwards and goes home. The vial is then retried, up to `PickPlaceCfg.max_attempts`
  (3) attempts.
- **Bad slots.** A slot the arm can't reach with that vial is excluded for it, and another slot is tried.
- **Giving up.** A vial is given up on right away only when it can't be picked: no grasp reaches it ("out of
  reach"), or it isn't lying on the table, for example knocked upright. The planner only picks lying vials.
- **Stall guard.** Each attempt is aborted, then recovered and retried, if it runs past `max_attempt_s`
  (120 s of sim time). A normal attempt, regrasp included, takes 25–30 s. This only stops a stuck attempt
  from hanging the episode.

The summary line lists placed vials and each skipped vial with its reason, for example
`skipped vial_2 (out of reach)`.

## Recording demonstrations

Pass `--repo_id`, `--repo_root` and `--task_name` to record a LeRobot dataset in the same format as teleop
recording (`lerobot_agent.py`):

```bash
python -m sim_to_real_so101.scripts.ik_pick_place_agent --num_dataset_episodes 50 \
    --repo_id <hub-user>/so101_vials_ik --repo_root datasets/so101_vials_ik --task_name "Put the vial in the rack"
```

- **Scenes vs dataset episodes.** A *scene* is one env reset with a new layout; `--scenes M` runs M of them.
  A *dataset episode* is one placed vial, so a scene gives up to three: two when the reset already put a vial
  in a slot (about 1 scene in 3), and fewer if a vial is discarded.
- **Stopping.** `--num_dataset_episodes N` keeps running scenes until N episodes are saved, then stops; each
  saved episode prints `[k/N]`. With both flags set, whichever limit comes first ends the run. The old
  `--episodes` flag still works as an alias for `--scenes`, with a warning, because it never counted dataset
  episodes.
- **One dataset episode per vial.** An episode starts when the vial's first attempt starts and is saved once
  the vial is in the rack.
- **Retries stay in.** A failed attempt, the recovery and the next attempt all stay in that vial's episode. A
  failed vial is retried straight away, so its episode is never interrupted by another vial.
- **Given-up vials are discarded.** If a vial is given up on after an attempt (out of reach, out of attempts,
  knocked over), its episode is discarded. The other vials' episodes from that scene are kept.
- **Frames.** Frames are subsampled from the 60 Hz env to `--record_fps` (30). The action is the joint
  target sent to the sim, including the sag compensation. The state is the measured joint position. Both are
  converted to leader-arm units, as in the teleop datasets. Cameras are `ego` and `external_D455`.
- **Buffer.** The recorder buffers up to `--record_buffer_s` (120 s) per episode on the GPU, about 1.6 MB per
  frame for the two cameras (5.8 GB at 120 s). A longer episode is discarded rather than saved truncated.
  Use 60 s if another sim shares the GPU: a vial with a regrasp takes about 25 s.
- **Clean exit.** Episodes are written on a background thread. The script waits for it before exiting, so let
  it print `[RECORD] N episode(s) written`.

The log shows each episode as `[RECORD] episode started / saved / discarded <vial>: <reason>`.

Verified on 2026-12-07 (NoWalls-DR):
- **Two scenes:** 5 episodes saved. Loading them back gave 2,883 frames at 30 fps, both cameras decoding, and
  actions within −100…100 that track the state to about 2 units.
- **Forced failure** (`--max_attempt_s 8 --max_attempts 2`): every vial was retried, then discarded, and
  0 episodes were written. If that leaves a new dataset folder empty, delete it before recording into it
  again (see [recording-and-upload.md](recording-and-upload.md)).

## Self-collision (camera mount vs the arm)

The robot is simulated with self-collisions off (`enabled_self_collisions=False`), so PhysX lets the gripper and its
camera mount pass straight through the base, shoulder and arm. The hexnut mount is big enough to do that when the
arm folds near the base, for example when setting a vial down for the regrasp. The IK avoids it instead of the physics:

- **Collision model.** `SO101Kinematics.from_stage` builds a `CollisionModel` of bounding boxes, read from the
  robot USD in each body's frame:
  - **Tool:** the gripper's colliders, and the camera mount's visuals (the camera itself has no collider).
  - **Arm:** the base, shoulder, upper arm and forearm colliders.
  - **Excluded:** the wrist link, because the mount is bolted next to it.
- **In every IK solve.** Penetration between those boxes, inflated by a 5 mm margin, is an extra residual. Its
  Jacobian is taken by finite differences. A solution only counts as reachable if it is collision-free, so regrasp
  spots and grasps that would fold the camera into the arm are rejected.
- **Along joint-space moves.** The straight path between two IK solutions is checked. If it would clip the arm,
  the move goes through a raised, folded-out posture. The log says
  `joint move would clip the arm, going via a raised pose`.
- **At the end.** The episode summary reports the deepest modelled tool-into-arm penetration actually reached. On
  NoWalls-DR it was 1.8–2.1 mm into the (larger-than-the-part) bounding boxes.

## Things that bit

| Symptom | Cause | Fix |
|---|---|---|
| Gripper ends up ~1 cm low/short of the IK target, more when stretched out | The sim's joint P-gains are low (Pitch stiffness 30), so the arm sags under gravity. FK itself matches the sim to 0.1 mm. | Slow integral term on the joint targets (`integral_gain`, clamped to ±0.15 rad), plus the measured-pose alignment before the insert. |
| IK says the far vials are out of reach for *every* grasp | The default seed postures had the shoulder (`Pitch`) leaning back. For forward reach it's positive. | Multi-start IK with a yaw seed from the target bearing and postures on both branches. |
| Tilted grasps never "converge" (1.5–2 mm residual) | Asking for an exact approach direction plus jaw direction is 6 constraints for 5 joints, and the TCP is offset from the arm plane. | Constrain only the tilt and "jaws across the vial" (scalar dot constraints). |
| Rack slot poses from `UsdFrameView(...top_*).get_world_poses()` are stale (z = 0.16) | The rack is a physics body, and USD isn't updated from the sim. | Use the rack's `root_pose_w` and the slots' *local* transforms. |
| `RuntimeError: Inplace update to inference tensor outside InferenceMode` on the second `env.reset()` | The task's `any_vial_grasped`/`vial_placed_on_rack` terms keep state tensors created during `env.step()` inside `torch.inference_mode()`. | Call `env.reset()` inside `torch.inference_mode()` too, as `lerobot_agent.py` does. |

## Test results

Isaac Lab 3.0 container, headless, with cameras on:

| Task | Episodes | Vials moved | Failures |
|---|---|---|---|
| `Lerobot-So101-Teleop-Vials-To-Rack` (seeds 101 and 7) | 7 | 18 | 0 |
| `Lerobot-So101-Teleop-Vials-To-Rack-NoWalls-DR` (hexnut camera mount) | 1 | 2 | 0 |

- Every vial needed the regrasp at the default reset ranges.
- Insert alignment was within 0.4 mm on the first try.
- When a vial was already standing in the rack at reset, the jaw sometimes brushed it while inserting into the
  neighbouring slot. That re-triggers the task's `[RACK]` message for it. The vial stays in its slot.

## Limits

- **Privileged state.** The controller reads vial, rack and gripper poses from the sim. Moving it to the
  real robot would need a pose estimate for the vials and the rack.
- **One env.** `num_envs = 1`, like the teleop scripts.
- **Slow.** It takes roughly 25–30 s of sim time per vial with a regrasp, because the moves are deliberately
  slow. On the `*-Eval` tasks the script switches off their 7.5 s timeout (see "When an episode ends").
- **Scripted, not human, motion.** Recorded episodes are slow and very regular (25–30 s per vial with a
  regrasp, against 7.5 s for an `-Eval` episode). They're good for checking that a policy can learn the task,
  but they aren't a substitute for teleop data.
