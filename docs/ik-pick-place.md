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
| [scripts/ik_pick_place_agent.py](../source/sim_to_real_so101/scripts/ik_pick_place_agent.py) | Runs one controller per env for a number of scenes, and records the dataset. |
| [utils/multi_env_render.py](../source/sim_to_real_so101/utils/multi_env_render.py) | Keeps each env's images the same as with one env (see "Running several envs in parallel"). |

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
   The regrasp spot comes from a polar grid around the base's yaw axis (vial centre 9–21 cm out, bearing
   ±80° in 0.1 rad steps, the vial lying radially, cap outwards). A candidate must stay on the task's table area
   and keep 5 cm between its axis and the other vials and the rack. Among those, the most clearance (capped at
   7 cm) wins, then the shortest carry. The first one whose put-down and straight-down re-pick both have an IK
   solution is used. The controller checks that a spot exists before it picks the vial up, using the planned
   grasp, and searches again with the measured grasp once the vial is in the hand.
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
- **No env terminations.** The script replaces the task's termination terms with its own `scene_done` term, so
  an env resets only once the script has finished its scene, never mid-transfer. The `-Eval` tasks would
  otherwise time out after 7.5 s and end at the first placed vial. `--keep_terminations` keeps them (next to
  `scene_done`).
- **Placed** means seated in a slot: upright, inside the rack, the vial's centre within 3 mm of 0.0568 m above the
  rack's root (`SEATED_DZ_M`). A vial left standing on the rim or on another vial is not placed: the attempt
  failed, and since the vial isn't lying any more it is given up on and its episode dropped.
- **Retries.** A failed attempt (missed grasp, failed insert) is followed by a recovery:
  the arm opens, backs off upwards and goes home. The vial is then retried, up to `PickPlaceCfg.max_attempts`
  (3) attempts.
- **Bad slots.** A slot the arm can't reach with that vial is excluded for it, and another slot is tried.
- **Postponing.** If a vial needs a regrasp and no spot is free (checked before it is picked up, so nothing
  has moved), it is left until another vial has been placed, which may free a spot. Its episode so far is
  dropped and a new one starts when it is tried again, so no episode contains another vial's moves.
- **Giving up.** A vial is given up on right away only when a retry would fail the same way: no grasp reaches
  it ("out of reach"), it still finds no regrasp spot when no other vial is left to move ("no free regrasp
  spot"), or it isn't lying on the table, for example knocked upright. The planner only picks lying vials.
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
- **One dataset episode per vial, home to home.** An episode starts when the vial's first attempt starts, with
  the arm at home, and is saved once the vial is in the rack and the arm is back home and has held still for
  `PickPlaceCfg.home_hold_s` (0.5 s). So the next vial's episode, from the same scene, starts at home too, as
  an eval episode does. `--no_return_home` ends episodes at lift-off above the rack instead (the old behaviour:
  only a scene's first episode then started at home).
- **Retries stay in.** A failed attempt, the recovery and the next attempt all stay in that vial's episode. A
  failed vial is retried straight away, so its episode is never interrupted by another vial.
- **Given-up vials are discarded.** If a vial is given up on after an attempt (out of reach, out of attempts,
  knocked over), its episode is discarded. The other vials' episodes from that scene are kept.
- **Frames.** Frames are subsampled from the 60 Hz env to `--record_fps` (30). The action is the joint
  target sent to the sim, including the sag compensation. The state is the measured joint position. Both are
  converted to leader-arm units, as in the teleop datasets. Cameras are `ego` and `external_D455`.
- **Buffer.** Each env buffers up to `--record_buffer_s` (120 s) of its current episode in CPU RAM, about 1.6 MB
  per frame for the two cameras (5.8 GB at 120 s). A longer episode is discarded rather than saved truncated. A
  vial with a regrasp takes about 25 s.
- **Clean exit.** Episodes are written on a background thread. The script waits for it before exiting, so let
  it print `[RECORD] N episode(s) written`.
- **Task labels.** `--label_mode single` (the default) stores `--task_name` with every frame. With
  `--label_mode phase`, the regrasp part of an episode (from the start of the tilted pick to the end of the
  set-down) gets `--reorient_task` (default `"Reorient the vial"`). The straight-down pick and insert keep
  `--task_name`. The instruction then changes partway through an episode that has a regrasp, so the policy
  learns the two skills under separate instructions. The controller marks the boundaries with
  `("phase", vial, "reorient" | "place")` events.
- **Naming the vial (`--instructions scene`).** Each instruction names the target vial using the sim's state
  instead of saying "the vial". Examples: "Reorient the vial with the pink cap", "Put the second vial from
  the left in the rack". The controller takes a scene snapshot of the vials that aren't in the rack as each
  phase begins. A snapshot records each vial's cap colour, its centre's horizontal position in the external
  camera's image, its position on the table (env frame: +x away from the robot, +y the robot's left), its
  distance and bearing from the arm's yaw axis, and whether a straight-down grasp reaches it.
  [utils/vial_instructions.py](../source/sim_to_real_so101/utils/vial_instructions.py) then picks a reference
  that is unambiguous in that scene:
  - **only:** "the vial", when it is the only vial left.
  - **color:** the cap colour, when no other vial has that colour.
  - **ordinal:** first, second or third from the left or the right, always from the robot's point of view.
    Vials are ordered by their bearing around the arm's yaw axis, the robot's left being counter-clockwise.
    Used only when neighbouring vials are at least 0.15 rad (about 9°) apart. The external camera faces the
    robot, so in its image the robot's left is on the right. (Datasets recorded before 2026-12-09 counted
    from the camera's image; `relabel_dataset.py SRC DST --mode scene` relabels them.)
  - **nearest:** "the vial nearest the robot", when it is at least 3 cm closer to the arm's yaw axis than
    any other vial.
  - **reorient:** "the vial that needs reorienting", when it is the only vial out of a straight-down
    grasp's reach.
  - **generic:** "a vial", in a `--generic_prob` (default 0.2) share of episodes.

  An episode keeps its reference type into the "Put" phase while that type stays unambiguous. The vial moved
  during the regrasp, so the reference is recomputed from the new scene: "second from the left" can become
  "first from the left". If the type is no longer unambiguous, another valid type is drawn. After a regrasp
  that is usually "nearest the robot", because the vial was set down close to the arm. With
  `--label_mode single`, the whole episode keeps the first instruction, "Put … in the rack".

  Each saved episode's vial, reference type, instructions (with their first frame) and scene snapshots are
  appended to `<repo_root>/meta/scene_labels.jsonl`, keyed by `episode_index` (see "Episode metadata" below).
  When the run ends, the agent runs the `--mode order` fix (below) on the dataset itself.

  **Use `--target_order random` with it.** By default the controller picks straight-down-pickable vials
  first, then the closest one. A policy could learn that order and ignore the instruction. `random` draws the
  next vial uniformly, seeded by `--seed`.
- **Relabelling old datasets.** `scripts/relabel_dataset.py SRC DST [--mode phase|single]` writes a copy of a
  v3.0 dataset with these labels. It needs only numpy, pandas and pyarrow, and leaves the videos untouched.
  It finds the regrasp from the gripper action alone: only the regrasp set-down opens the jaw wide, to about
  37.7 instead of 29.9. On `so101_vials_ik_v2_81ep`, it labelled 37 of 81 episodes, 13,423 frames. LeRobot
  loads the copy with both tasks, and the boundary frame shows the vial set down with the gripper backing off.
  If an earlier attempt in the same episode failed, that attempt stays labelled `--task` (the gripper action
  can't tell whether it was a regrasp).
- **Episode task order.** Each episode also lists its tasks in `meta/episodes`, and visualizers show that
  list. LeRobot's writer stores the list in `set` order, so a phase-labelled recording can list "Put" before
  "Reorient". After recording, `relabel_dataset.py datasets/<name> --mode order` fixes this in place. It
  lists each episode's tasks in the order they first appear, rewrites only `meta/episodes`, and leaves the
  per-frame labels unchanged. Add `--dry_run` to only report which episodes are out of order.

The log shows each episode as `[RECORD] episode started / saved / discarded <vial>: <reason>`.

### Episode metadata

Every saved episode gets one line in `<repo_root>/meta/scene_labels.jsonl`, whatever `--instructions`:

| Field | Meaning |
|---|---|
| `episode_index`, `vial` | The dataset episode and the vial it moves |
| `scene`, `env_id`, `scene_seed` | The scene's number in the run, the env that ran it, and the seed it was reset with (below) |
| `pick_index`, `vials_off_rack` | Vials placed in this scene before this one; vials not in the rack when the episode started |
| `attempts` | Attempts it took (more than 1: the episode contains a miss, the recovery home and a retry) |
| `instruction`, `ref_type`, `side`, `segments` | The task string(s), the reference type, the ordinal side, and per instruction its first frame and scene snapshot |
| `request`, `request_ok` | What a target generator asked for (below), and whether that reference was valid |
| `layout_start`, `layout_end` | Rack and vials when the episode started and when its success was reported (before the env could reset), in the robot frame: origin on the base yaw axis, +x ahead, +y the robot's left, with each object's distance and bearing from that axis ([utils/eval_scene.py](../source/sim_to_real_so101/utils/eval_scene.py)) |

Each invocation also appends a line to `meta/recording_runs.jsonl`: the exact command, every argument, the
first episode index, the scene seed range, the code version, package versions and GPU. The container has no
`.git`: pass the version with `docker exec -e SIM2REAL_CODE_VERSION=$(git describe --always --dirty --abbrev=12)`.

### Seeds: every scene on its own

Scene `k` of a run is reset with seed `--seed + --scene_seed_offset + k`, so any scene can be reproduced on its
own, with one env or many. The reset events draw from the global Python, NumPy and torch generators (CPU and
CUDA), batched over the envs being reset; a run with one seed would give a scene that depends on every draw
before it (how long earlier episodes ran, which envs reset together). So:

- `mdp.reseed_scene` is added as the first reset term (`seed_scenes_first`). It seeds every generator from
  `env.scene_seeds[env_id]`, which the agent sets for the env it resets.
- Envs are reset **one per step**: an env whose scene ends waits (holding still) until its turn. With 8 envs
  this costs at most a few steps per scene.
- The controller's `random` target order and the labeler restart from the scene seed (the labeler from the
  scene seed and the pick index), so targets and instructions don't depend on earlier scenes either.

Use `--scene_seed_offset` to give a run its own seed range: the next data collection uses `+ 1_000_000` for
validation scenes and keeps `+ 2_000_000` for the closed-loop test. `--no_scene_seeds` restores the old
behaviour (one seed for the run, envs reset together). `--keep_terminations` resets an env whenever the task
says so, unseeded.

The scene is the same, not the episode: the arm's motions depend on GPU physics, which aren't bit-identical
across runs or env counts. Checked on 2026-12-13 (`-NoWalls-DR`, the same 4 seeds with 1 env and with 8 envs in
another order): identical sampled poses, cap and robot colours, sky and camera poses, and settled layouts
within the tolerance below.

### Choosing the target from outside

`--plan <config> --split train|val` drives the agent from a dataset generation config: the vials and instructions
fill its task quotas (see [dataset-generation.md](dataset-generation.md)). It is how `generate_dataset.py` runs
the agent; underneath it is the hook below.

#### The target hook

`VialPickPlaceController(..., target_fn=f)` lets a dataset generator choose each vial instead of
`--target_order`. Before each new vial the controller calls `f(controller, candidates)` with the vials lying
on the table that can be tried now, and moves the vial `f` returns. `f` can return `(vial, info)`: `info` is
attached to the vial's `("start", vial, info)` event and saved as the episode's `request`; a `ref_type` (and
`side`) in it is the reference the labeler uses (`InstructionLabeler.all_references(snapshot)` lists the valid
ones per vial). Returning None ends the scene, with the arm at home.

The controller moves exactly that vial. If it can't (out of reach, no free regrasp spot, still not placed
after `max_attempts`), the vial's episode is discarded and `f` is asked again; a vial postponed for want of a
regrasp spot is left out of the candidates until another vial has been placed.

Verified on 2026-12-07 (NoWalls-DR):
- **Two scenes:** 5 episodes saved. Loading them back gave 2,883 frames at 30 fps, both cameras decoding, and
  actions within −100…100 that track the state to about 2 units.
- **Forced failure** (`--max_attempt_s 8 --max_attempts 2`): every vial was retried, then discarded, and
  0 episodes were written. If that leaves a new dataset folder empty, delete it before recording into it
  again (see [recording-and-upload.md](recording-and-upload.md)).

## Running several envs in parallel

`--num_envs N` runs N copies of the scene on one GPU, each with its own layout and randomization, its own
controller, and, when recording, its own episodes. All of them go into the same dataset:

```bash
python -m sim_to_real_so101.scripts.ik_pick_place_agent --num_envs 4 --viz kit          # watch 4 envs
python -m sim_to_real_so101.scripts.ik_pick_place_agent --num_envs 4 --num_dataset_episodes 200 \
    --repo_id <hub-user>/so101_vials_ik --repo_root datasets/so101_vials_ik --task_name "Put the vial in the rack"
```

- **PyTorch is capped at 4 CPU threads** (`--torch_threads`, 0 for PyTorch's default of one per core). That
  makes 1 env 17%, 4 envs 30% and 8 envs 38% faster (see "Throughput").
- **Each env resets on its own.** As soon as an env's vials are all placed or given up on, that env alone gets a
  new scene; the others keep going. `--scenes M` counts scenes over all envs. The default is one per env.
  Internally the agent adds a `scene_done` termination term that it sets itself, so Isaac Lab resets just
  those envs inside `env.step()` and runs the task's reset events for them only.
- **The log is per env.** Lines are tagged `env<i>`, for example `[PICKPLACE env2]`, `[RECORD env2]` and
  `[INFO]: scene 7 (env2) done: ...`. Every `--report_s` (60 s) a line shows the run's steps/s, vials/h, saved
  episodes and writer backlog.
- **Viewer.** With `--viz kit` the viewport starts on an overview of the whole env grid, from behind the robots
  and above, past each room's walls. `--close_view` keeps the task's close-up, which then points at the space
  between envs. Select a robot and press `F` to frame it.
- **Recording.** Each env buffers its current episode in CPU RAM (about 1.6 MB per frame for the two cameras,
  roughly 1 GB for a 20 s episode). One background writer encodes the saved episodes, at about 30 frames/s.
  `--num_dataset_episodes` counts episodes over all envs. When it's reached, the episodes still open in other
  envs are discarded.

### Keeping the images the same as with one env

A recorded frame must not depend on how many envs run next to it, and each env must show its own
randomization. With Isaac Lab's defaults neither held. The agent fixes four things when `num_envs > 1`
([utils/multi_env_render.py](../source/sim_to_real_so101/utils/multi_env_render.py)):

| Problem | Cause | Fix |
|---|---|---|
| Images brighter with more envs (external camera mean 150 → 175 at 4 envs) | Isaac Lab's scene partitioning stops a camera from seeing other envs' *geometry*, but not their *lights*: N copies of the room's sun (a DistantLight, infinite range) add up. | Tag every light under `/World/envs/env_i` with that env's partition token (`omni:scenePartition`). |
| Wrist camera blurrier with more envs (sharpness 12.7 → 5 at 2–4 envs, 0.7 at 9) | The cameras render into one tiled image, `ceil(sqrt(N))` tiles wide, and RTX sizes the depth-of-field blur against the whole image. | Multiply the camera's `fStop` by the grid width (f/100 → f/200 at 2–4 envs, f/300 at 5–9). |
| Sky changing mid-episode | The DR tasks' dome light is one global prim, so resetting any env re-randomizes the sky for all. | Move the dome under each env (`{ENV_REGEX_NS}/sky_light`); `randomize_sky_light` then samples per env. |
| Every env's robot in env 0's colour | The robot USD makes each link's `visuals` prim instanceable. All envs share those meshes, and their material binding resolves through env 0 (`/World/envs/env_0/Robot/Looks/...`), although each env's material had its own colour. | Turn instancing off for the `visuals` prims (the `collisions` stay instanced, so physics is unchanged). |

Verified on 2026-12-07 with randomization off (NoWalls task): env 0's images with 4 and 9 envs differ from the
1-env images by 1–2 grey levels on average (render noise), down from 8 (wrist) and 25 (external) without the
fixes. Brightness and sharpness match in every env. The overview in the viewer looked normally lit. With
randomization on (NoWalls-DR), 4 envs rendered 4 different robot colours, caps and skies, matching the values
on the stage.

Per-env resets, verified on 2026-12-07 (NoWalls-DR, 4 envs, recording):
- **`--scenes 8`:** every env started its next scene as soon as its own finished, and idle envs held still once
  all 8 were started. 21 of 22 vials were placed and written as 21 episodes (13,553 frames). Spot-checked
  episodes each stay in one scene from start to finish.
- **`--num_dataset_episodes 8`:** stopped at exactly 8 episodes from all 4 envs; the 3 episodes still open were
  discarded.
- **One env (`--scenes 2`):** two scenes in a row as before, 17.3 steps/s.

### Throughput

RTX 4090 Laptop GPU (16 GB), i9-13980HX (32 threads), `-NoWalls-DR`, seed 7, per-env resets, no recording
(2026-12-07). All but the last two rows were run before `--torch_threads` existed: rows without
`OMP_NUM_THREADS` used PyTorch's default of 32 threads. Each run lasted 10 minutes; the numbers are averaged over the periodic report lines from minute 2
to minute 9 (about 7 minutes of steady state).

| Envs | Options | Steps/s | Env-steps/s | Vials in 7 min | Peak GPU memory | GPU load |
|---|---|---|---|---|---|---|
| 1 | | 20.7 | 21 | 5 | 5.2 GB | 45% |
| 2 | | 16.2 | 32 | 9 | 5.5 GB | 44% |
| 4 | | 10.8 | 43 | 12 | 6.0 GB | 42% |
| 8 | | 6.6 | 52 | 21 | 7.3 GB | 39% |
| 4 | `--camera_hz 30 --rgb_only` | 10.8 | 43 | 13 | 7.2 GB | 43% |
| 8 | `--camera_hz 30 --rgb_only` | 6.3 | 51 | 20 | 6.9 GB | 38% |
| 4 | `--camera_hz 30 --rgb_only --render_preset fast` | 12.0 | 48 | 13 | 6.8 GB | 39% |
| 8 | `--camera_hz 30 --rgb_only --render_preset fast` | 7.7 | 61 | 18 | 6.4 GB | 38% |
| **4** | **`OMP_NUM_THREADS=4`** | **14.0** | **56** | **17** | 6.0 GB | 56% |
| **8** | **`OMP_NUM_THREADS=4`** (1 or 2: the same) | **9.1** | **73** | **22** | 7.3 GB | 56% |
| **1** | **`--torch_threads 4` (the default now)** | **24.2** | **24** | **6** | 7.2 GB | 50% |
| **8** | **`--torch_threads 4` (the default now)** | **9.1** | **73** | **22** | 7.3 GB | 56% |

Steps/s is the sim loop rate; every env advances one step per loop, so env-steps/s is the total work done. A
vial takes 1,000–1,500 env-steps, so the vial counts are small and noisy; compare env-steps/s.

- **Cap PyTorch's CPU threads.** Each controller runs its IK as small PyTorch ops on the CPU, one env after
  another, and by default PyTorch spreads each tiny op over all 32 threads. Capped at 4 threads, 1 env ran 17%,
  4 envs 30% and 8 envs 38% faster; 1, 2 and 4 threads gave the same result at 8 envs. The agent now sets 4 by
  default (`--torch_threads`); `torch.set_num_threads` in the script gives the same speed as `OMP_NUM_THREADS`.
- **The CPU IK is the limit, not rendering.** The GPU stayed below 60% load in every run. Rendering half as
  often (`--camera_hz 30`) made no difference. The fast render preset gained 11–17%, but its images look
  different, so don't mix it into a dataset recorded without it.
- **GPU memory is not the limit.** Each env adds about 0.2 GB.
- **The writer slows the sim while it encodes.** It is a thread in the same process: the sim dropped from
  10.9 to 6 steps/s during a long episode's encode (4 envs, recording).
- **A rare renderer crash.** One 2-env run segfaulted after 5 minutes inside Isaac Sim's
  `omni.syntheticdata` plugin; a rerun of the same config didn't. It was the only crash in about 5 hours of
  multi-env runs.

Option notes:
- **`--camera_hz 30`** renders only every other env step (`sim.render_interval`). The dataset is 30 fps anyway,
  and the recorder captures exactly the rendered steps. The controller works from sim state, so it doesn't need
  the images.
- **`--rgb_only`** drops the depth and segmentation outputs, which the dataset doesn't store.
- **`--render_preset fast`** turns off translucency, reflections, GI and AO and uses DLSS performance mode.

Next steps for many more envs (for example 100 on a 48 GB L40S): batch the IK of all envs into one GPU solve,
move episode encoding to separate processes (or NVENC), and stream frames to the encoder instead of buffering
whole episodes in RAM.

## Self-collision (camera mount vs the arm)

The robot is simulated with self-collisions off (`enabled_self_collisions=False`), so PhysX lets the gripper and its
camera mount pass straight through the base, shoulder and arm. The hexnut mount is big enough to do that when the
arm folds near the base, for example when setting a vial down for the regrasp. The IK avoids it instead of the physics:

- **Collision model.** `SO101Kinematics.from_stage` builds a `CollisionModel` of bounding boxes, read from the
  robot USD in each body's frame:
  - **Tool:** the gripper's colliders, and the camera mount's visuals (the camera itself has no collider).
  - **Arm:** the base, shoulder, upper arm and forearm colliders.
  - **Excluded:** the wrist link, because the mount is bolted next to it.
- **In every IK solve.** Penetration between those boxes, inflated by a 5 mm margin, is an extra residual, with
  an analytic Jacobian. Seeds that are clear of the margin skip it (a first solve without collision rows). A solution only counts as reachable if it is collision-free, so regrasp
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

### Regrasp spots with random layouts (2026-12-07)

The first regrasp-spot search used a fixed patch in front of the robot (x 8–14 cm, y −13…5 cm), sized for the
fixed layout. With random layouts the rack or a vial often covered it, and the vial then failed all 3 attempts
the same way (3 of about 40 vials). The polar search (see "How a vial is moved") replaced it:

- **Offline, 40 layouts of `-NoWalls-DR`** (seed 101), every vial that needs a regrasp, with the planned
  grasp: the old patch found a spot for 38 of 46 with the other vials still on the table, the polar search
  for 46 of 46. With the other vials already in the rack both found one for all 46. The search takes about
  0.8 s of wall time (IK checks).
- **Seed 101, 1 env, 2 scenes:** 6 of 6 placed. The same scene had lost a vial to "no free regrasp spot".
- **Seed 7, 4 envs, 16 scenes, recording:** 44 of 45 vials placed and saved as 44 episodes. One vial found no
  spot while another vial lay in the way; it was postponed and placed after that vial. The one skipped vial had
  been knocked off its side (tilted, neither lying nor standing).

## Limits

- **Privileged state.** The controller reads vial, rack and gripper poses from the sim. Moving it to the
  real robot would need a pose estimate for the vials and the rack.
- **The CPU IK limits throughput.** 8 envs do about 3x the work of 1 env (both with 4 PyTorch threads); more
  envs need the IK batched on the GPU (see "Throughput").
- **Knocked-over vials.** A vial knocked off its side (by the arm or a neighbour) is given up on, because the
  planner only picks lying vials (1 of 45 in the regrasp test above).
- **Slow.** It takes roughly 25–30 s of sim time per vial with a regrasp, because the moves are deliberately
  slow. On the `*-Eval` tasks the script switches off their 7.5 s timeout (see "When an episode ends").
- **Scripted, not human, motion.** Recorded episodes are slow and very regular (25–30 s per vial with a
  regrasp, against 7.5 s for an `-Eval` episode). They're good for checking that a policy can learn the task,
  but they aren't a substitute for teleop data.
