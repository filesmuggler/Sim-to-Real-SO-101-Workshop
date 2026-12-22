# Recording real demonstrations to the sim dataset standard

How to record teleoperated SO-101 episodes on a real-robot PC with `so101-real` (`source/so101_real/`), so the
datasets merge with the sim datasets (`so101_vials_lang_big_v1` and later) under LeRobot's merge rules.

## What a real dataset has in common with the sim data

The standard lives in [`utils/dataset_spec.py`](../source/sim_to_real_so101/utils/dataset_spec.py), which the sim
recorder and the real recorder both import:

| | Value |
|---|---|
| `observation.state`, `action` | float32 (6,), `shoulder_pan.pos, shoulder_lift.pos, elbow_flex.pos, wrist_flex.pos, wrist_roll.pos, gripper.pos` |
| Units | range: −100…100 for the arm joints, 0…100 for the gripper (`use_degrees=false`) |
| Cameras | `observation.images.ego` (wrist) 360×640, `observation.images.external_D455` (front) 480×640 |
| Video | AV1 (`libsvtav1`), 30 fps |
| `robot_type` | `so101_follower` |
| Instructions | the task rows of the datagen config (`configs/datagen/big.yaml`), e.g. `Put the vial with the blue cap in the rack` |
| Labels | `meta/scene_labels.jsonl`, one line per episode: layout, request, instruction (same keys as the sim's) |

## Install (real-robot PC)

```bash
git clone <this repo> && cd Sim-to-Real-SO-101-Workshop
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install --no-deps -e source/sim_to_real_so101   # the standard, task rows and labels; no Isaac needed
uv pip install -e source/so101_real                     # lerobot[core_scripts,feetech]==0.6.1 and the CLI
cp source/so101_real/so101_real/configs/local.example.yaml .local/so101_real.yaml   # then fill it in
```

`.local/so101_real.yaml` holds the machine settings: operator name, serial ports, robot ids, calibration folders and
camera paths. It is gitignored because camera paths contain serial numbers. Use `/dev/v4l/by-id/...` paths
(`ls -l /dev/v4l/by-id/`): `/dev/videoN` numbers change after a reboot. Check that the wrist camera has a native
640×360 mode at 30 fps: `v4l2-ctl -d <path> --list-formats-ext`. LeRobot's OpenCV camera doesn't resize.

**`failed to set capture_height=360 (actual_height=480, height_success=True)`**: the camera has no 640×360 mode. Use
`type: opencv_resized` with a 16:9 `capture_width`/`capture_height` and `fourcc: MJPG` (example in
`local.example.yaml`); [`so101_real/cameras`](../source/so101_real/so101_real/cameras/resized.py) downscales each
frame to the standard's size. Without MJPG, 1280×720 can fall to about 6 fps on USB 2.0.

**The camera lists 30 fps but delivers fewer**: LeRobot records the latest frame without waiting, so there is no
error, only repeated frames (25 fps recorded at 30: about one in six). Measure the real rate:
`v4l2-ctl -d <path> --set-fmt-video=width=1280,height=720,pixelformat=MJPG --stream-mmap --stream-count=90 --stream-to=/dev/null`.

**The camera's `by-id` path disappears and its modes change** (kernel log: `USB disconnect`, then a new device with
another vendor and product id): it dropped off USB and came back under a different identity, seen after switching
modes quickly. Unplug it and plug it back in, then check the path and modes again before recording.

## The table

Vials and the rack go on marked cells ([`configs/grid_v1.yaml`](../source/so101_real/so101_real/configs/grid_v1.yaml)),
in the robot frame of the sim layouts: origin on the base yaw axis, +x ahead, +y the robot's left. The cells follow
the sim's layout rules (vial 0.17–0.30 m from the yaw axis, the sim's table area, 3.5 cm free around each vial), so
real scenes fall inside the sim's scene distribution.

```bash
so101-real grid --svg grid_v1.svg     # 1:1 print of the cells; also lists every cell's x, y in cm
```

- 32 vial cells in three rings (A/B/C at 19/23/27 cm, columns every 10°, 01 is the robot's leftmost), 5 rack cells.
- 11 cells are **held out** (red on the print): they are the real test cells and never get a train or validation
  episode.
- A lying vial's direction is where its cap points: 0° away from the robot, 90° to the robot's left.

## A split's plan

Each split is planned once from the session config
([`configs/real_v1.yaml`](../source/so101_real/so101_real/configs/real_v1.yaml)): the datagen config's task rows and
vial-count shares, the grid, the physical vials and the seed.

```bash
so101-real schedule --split train            # episodes per instruction, first appearance of each
so101-real schedule --split train --cards    # every episode's setup
so101-real schedule --split test --cards     # the so101_eval test layouts (never recorded)
```

- Episode `i` of a split uses scene seed `seed + {train: 0, val: 1_000_000, test: 2_000_000} + i`.
- Train: 50 episodes, every instruction within the first 20 (and the first 50), so the 5/20/50 subsets are prefixes.
- Validation: 10 episodes, recorded as a separate session.
- Test: the target vial starts on a held-out cell, the other vials anywhere. These are `so101_eval` rollouts.
- The instruction always names the target unambiguously in that layout. It's the same check the sim uses
  (`InstructionLabeler.all_references`).

## Record a session

```bash
so101-real record --split train --session 1    # dataset datasets/real/so101_vials_real_v1_train_s01_raw
```

For each planned episode not yet kept in any session of the split:

1. The setup is printed: rack cell, each vial's cell and cap direction, which vials stand in the rack, and the
   instruction. Arrange the table and press Enter (`s` skips the episode for now, `q` quits).
2. `lerobot-record` records one episode. Keys: **right arrow** ends the episode, **left arrow** re-records it,
   **Esc** stops. The episode also ends after `episode_time_s` (60 s).
3. Answer `y` if the demo is good (vial placed and seated). Answer `n` and the episode stays in the raw dataset as
   `keep: false`, and the same planned episode is recorded again.

A later session (`--session 2`) continues with the next planned episode. Each session writes a run record to
`meta/so101_real_runs.jsonl`: the command, code version, packages, the unit mode of both arms and the plan hash. The
follower and leader calibration files are copied to `meta/calibration/`. `--dry_run` prints the first
`lerobot-record` command without running it.

## Finalize, check, push

```bash
so101-real finalize datasets/real/so101_vials_real_v1_train_s01_raw   # writes ..._train_s01 and checks it
so101-real check datasets/real/so101_vials_real_v1_train_s01          # --reference: a sim dataset (local or Hub)
```

`finalize` drops the `keep: false` episodes (LeRobot's `delete_episodes`), renumbers the labels
(`raw_episode_index` keeps the old index), copies the run records, calibration and plan, and writes the sim's
metadata form into `meta/info.json` (see Lessons learned). `check` passes only if the dataset follows the standard,
every label's instruction is its episode's task, both arms recorded in range units, no train or validation episode
uses a held-out cell, and LeRobot's own `validate_all_metadata` accepts the dataset together with the reference.

Push the finalized dataset as in [recording-and-upload.md](recording-and-upload.md#push), with the repo id from its
run record (`<owner>/so101_vials_real_v1_<split>_sNN`). Add a row per pushed dataset to the Datasets database.

## Real eval with the same camera names

`docker/real/scripts/so101_eval.py --camera_keys` sets the camera names sent to the policy server. For a policy
trained on this repo's datasets, name the robot's cameras like the datasets and pass the same names:

```bash
--robot.cameras="{ego: {type: opencv, index_or_path: $CAMERA_GRIPPER, width: 640, height: 360, fps: 30},
                  external_D455: {type: opencv, index_or_path: $CAMERA_EXTERNAL, width: 640, height: 480, fps: 30}}" \
--robot.use_degrees=false --camera_keys='[ego, external_D455]'
```

The default (`front`, `wrist`) is for the NVIDIA checkpoints.

## Lessons learned

**LeRobot ≥ 0.6 records the SO-101 in degrees.**
Symptom: joint values of a real recording don't match the sim's range. No error is raised.
Cause: LeRobot PR #2968 (Feb 2026, "always use degrees") changed the SO follower and SO leader default to
`use_degrees=True`. The sim data is in range units (LeRobot 0.4.3's default). `meta/info.json` doesn't record which
mode was used. Datasets recorded with plain `lerobot-record` on 0.6.x are in degrees.
Fix: `so101-real record` always passes `--robot.use_degrees=false --teleop.use_degrees=false` and writes the mode
into the run record, which `check` verifies.

**LeRobot 0.6.1 writes `robot_type: so_follower`.**
Symptom: merging with a sim dataset fails with
`ValueError: Same robot_type is expected, but got robot_type=so_follower instead of so101_follower.`
Cause: in 0.6.1 `SO101Follower` is an alias of `SOFollower`, whose `name` is `so_follower`. `lerobot-record`
stores `robot.name` as `robot_type`.
Fix: `finalize` writes `so101_follower` into `meta/info.json`. The data doesn't change.

**LeRobot 0.6.1's feature metadata differs from the sim datasets'.**
Symptom: merging fails with `ValueError: Same features is expected, but got features={...} instead of {...}`.
Cause: the sim recorder writes `"fps": 30` into the `observation.state` and `action` features, and LeRobot 0.4.3
writes `video.is_depth_map` into the video info. LeRobot 0.6.1 writes neither (it writes `is_depth_map`), and its
merge compares non-video features exactly and video info apart from the encoder keys.
Fix: `finalize` rewrites the features with `dataset_spec.standard_features`. Verified on 2026-12-22: a finalized real
session merged with `so101_vials_lang_big_v1_val` by LeRobot's `aggregate_datasets` (103 episodes) and loads.

**LeRobot 0.6.1 looks for calibration in `so_follower/` and `so_leader/`.**
Symptom: LeRobot asks to calibrate again, or reports
`Mismatch between calibration values in the motor and the calibration file or no calibration file found`.
Cause: the calibration folder is named after `robot.name`, which became `so_follower` / `so_leader`. Calibrations made
with older LeRobot are in `calibration/robots/so101_follower` and `calibration/teleoperators/so101_leader`.
Fix: set `follower_calibration_dir` and `leader_calibration_dir` in `.local/so101_real.yaml`. The recorder passes
them as `--robot.calibration_dir` and `--teleop.calibration_dir`.

**LeRobot 0.6.1 appends a timestamp to the repo id.**
Symptom: a dataset named `<repo_id>_20261222_101500` instead of `<repo_id>`, and resume can't find it.
Cause: `--dataset.no_stamp` defaults to false: each new dataset gets a date-time suffix.
Fix: the recorder passes `--dataset.no_stamp=true`.

**`ModuleNotFoundError: No module named 'pyarrow'` after `pip install lerobot`.**
Cause: LeRobot 0.6's base install has no dataset dependencies.
Fix: install `lerobot[core_scripts,feetech]`, which `so101_real` depends on.

**Held-out cells alone can't hold three vials and the rack.**
Symptom: `schedule --split test` fails with `no layout on the test cells serves the row`.
Cause: neighbouring cells are closer than two vials' clearance (2 × 1.7 cm + 3.5 cm), so the 11 spread-out held-out
cells never fit three vials around the rack.
Fix: in test scenes only the target starts on a held-out cell; the other vials can use any cell. Train and validation
still never use held-out cells. Also note that the sim's table area ends at y = 0.199 m on the robot's left, so
fewer cells (and targets) are on the left: 19 left / 31 right in the train plan.
