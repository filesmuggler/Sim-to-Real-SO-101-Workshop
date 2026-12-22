# Evaluating a policy in sim and publishing the eval dataset

How to run [lerobot_eval.py](../source/sim_to_real_so101/scripts/lerobot_eval.py) against a policy server,
what it records, and how to push the result to the Hugging Face Hub with a dataset card that documents
the run.

## Run an eval

1. Start a policy server that speaks the GR00T protocol, on the host. For a LeRobot ACT checkpoint, use
   `serve_policy.py` from the lerobot-vla-training-sagemaker training-jobs example. LeRobot datasets are 30 fps
   and the Isaac env steps at 60 Hz, so `--action-repeat 2` plays the chunk at the demonstrated speed:

   ```bash
   python serve_policy.py --policy-path <pretrained_model dir> --host 127.0.0.1 --port 5555 --action-repeat 2
   ```

2. Run the eval in the sim container. Pass the code version from the host: the container has no `.git`.

   ```bash
   docker exec -d -e SIM2REAL_CODE_VERSION=$(git describe --always --dirty --abbrev=12) \
     -e PYTHONPATH=/workspace/Sim-to-Real-SO-101-Workshop/source \
     -w /workspace/Sim-to-Real-SO-101-Workshop teleop \
     bash -c "/usr/local/bin/python source/sim_to_real_so101/scripts/lerobot_eval.py \
       --task Lerobot-So101-Teleop-Vials-To-Rack-NoWalls-DR-Eval \
       --num_episodes 10 --episode_length_s 40 --seed 1984 \
       --policy_host 127.0.0.1 --policy_port 5555 \
       --lang_instruction 'Put the vial in the rack' \
       --repo_id <user>/<eval dataset> --repo_root outputs/<run> --model_name <model>/<step> \
       > outputs/<run>.log 2>&1"
   ```

   `-d` and the log file inside the container keep the eval running if your shell closes. The run is
   headless unless `--visualizer` is given. Use `/usr/local/bin/python` (the Isaac Lab wrapper): plain
   `python` fails with "Isaac Sim not found".

### Test eval of a dataset (`--test_plan`)

The final result of a policy trained on a generated dataset comes from that dataset's **test scenes**: the
config's test seed range (`seed + seed_offsets.test + i`, e.g. 12002026 + i for `act.yaml`), which no demo was
ever recorded from. `--test_plan <config>` runs them closed loop, in the training data's distribution:

- each episode is its own scene, reseeded from the next test seed;
- 3, 2 and 1 vials on the table in the config's `vials_on_table` shares. All 3 vials are always in the scene:
  the others start standing in random rack slots, as about half of the training data's 2-vial episodes did;
- the task rows in the shares the generator would give them for that many episodes. The target is chosen like the
  generator does (least represented cap and side first), and the policy gets that row's instruction;
- a scene that can't serve the plan (e.g. no unambiguous nearest vial, or a rack vial that didn't stay in its
  slot) is skipped and logged. The choice happens before the policy acts, so every policy gets the same scenes
  (checked: identical start layouts across runs, also with a different action horizon, to 0.1 mm);
- the env's own success termination is off. It fires on any vial in the rack, also one that started there and
  was brushed. The episode ends when a vial that started on the table is **placed**, or at the time limit.
  Placed: seated in a slot **cap-up**, with **neither gripper finger touching it**, for **1 s** (60 env steps)
  without a break. Seated: upright, inside the rack, its centre within 3 mm of 0.0568 m above the rack's root
  (`SEATED_DZ_M` in `utils/vial_pick_place.py`); a vial standing on the rim or on another vial is not seated.
  Cap-up: the vial's axis from root to cap has a z component of at least 0.9. Clear: the contact force between
  the vial and the fixed finger (`contact_gripper`) and the jaw (`contact_grasp`) is below 0.1 N. A vial
  seated cap-down, or seated but still held, is not placed. The constants are `CONFIRM_S`, `CAP_UP` and
  `CLEAR_N` in `utils/test_episodes.py`. **Named vial** = that vial is the one the instruction names; **any
  vial** = some vial was placed.

```bash
docker exec -d -e SIM2REAL_CODE_VERSION=$(git describe --always --dirty --abbrev=12) \
  -e PYTHONPATH=/workspace/Sim-to-Real-SO-101-Workshop/source \
  -w /workspace/Sim-to-Real-SO-101-Workshop teleop \
  bash -c "/usr/local/bin/python source/sim_to_real_so101/scripts/lerobot_eval.py \
    --test_plan source/sim_to_real_so101/configs/datagen/act.yaml --num_episodes 60 --episode_length_s 40 \
    --policy_host 127.0.0.1 --policy_port 5555 \
    --repo_id <user>/<eval dataset> --repo_root outputs/<run> --model_name <model>/<step> \
    > outputs/<run>.log 2>&1"
```

`--task` defaults to the config's `task_env` + `-Eval`. Each episode's `eval_results.jsonl` line adds `split:
test`, `scene_seed`, `vials_on_table`, `vials_in_rack_at_start`, `task_id`, `ref_type`, `target` (with
`target_cap`, `target_side`), `instruction`, `first_lifted`, `placed`, `success` (named vial) and
`success_any`; `eval_runs.jsonl` gets the config, its text and the quotas; `meta/eval_test_plan.json` the
achieved quotas and the skipped scenes. The card gets a Test results section: named and any-vial rates overall,
by vials on the table and by instruction. Use the same config, `--num_episodes`, episode length and action
horizon for every policy you compare.

### Frozen eval scenes (`--scenes`)

To compare checkpoints, every one of them must start from the same scenes, lighting included. A **scene
manifest** freezes a set of closed-loop episodes once; `lerobot_eval.py --scenes <manifest>` replays exactly
those episodes and checks each start against it.

Write one per split, without a policy (a minute or two for 60 episodes):

```bash
docker exec -e SIM2REAL_CODE_VERSION=$(git describe --always --dirty --abbrev=12) \
  -e PYTHONPATH=/workspace/Sim-to-Real-SO-101-Workshop/source \
  -w /workspace/Sim-to-Real-SO-101-Workshop teleop \
  /usr/local/bin/python source/sim_to_real_so101/scripts/make_scene_manifest.py \
    --plan source/sim_to_real_so101/configs/datagen/act.yaml --split val --num_episodes 60
```

- `--first_scene N` starts at scene number N of the split's range (seed = config seed + split offset + N)
  instead of 0. The validation demos were recorded from the start of the val range, so a val manifest from 0
  replays their scenes. For new layouts, set N past them: the largest `scene_seed` in the val dataset's
  `meta/scene_labels.jsonl`, minus `seed + seed_offsets.val`, plus 1. The manifest records `first_scene`, and
  the default file name gets `_from<N>`. The test range has no demos, so `--split test` needs no offset.
- `--split val` (default): scenes from the validation range, for choosing a checkpoint. `--split test`: the test
  range, for the final result only. Never choose a checkpoint on a test manifest.
- A scene whose rack vials aren't all seated after the warm-up is skipped (`rack vial not seated` in
  `skipped_scenes`), like `--test_plan` does. Seated means the vial's centre is within 3 mm of 0.0568 m above
  the rack's root (`SEATED_DZ_M` in `utils/vial_pick_place.py`), the same test that decides a success.
- The episodes are planned like `--test_plan` (vial counts, task rows, targets, instructions). Per episode the
  manifest stores the scene seed, that plan, and the **start state** read back from the scene after the
  10-step warm-up: rack and vial poses and states, cap colours, joint positions, every light (HDRI file,
  exposure, intensity, colour temperature, pose), every camera (pose, focal length), the robot colour and the
  mat's yaw.
- Its **fingerprint** records what turns a seed into a scene: the task, the reset events in order with their
  parameters, the HDRI files (names and sizes), the physics step, code and package versions.
- Default output: `outputs/scenes/<run_name>_<split><n>.json`. Keep it with the dataset, e.g.
  `hf upload <user>/so101_vials_act_v1_val outputs/scenes/so101_vials_act_v1_val60.json
  meta/scenes/so101_vials_act_v1_val60.json --repo-type dataset`, and evaluate every checkpoint with that file.

Replay it with the usual eval command, `--scenes` in place of `--test_plan` and `--num_episodes`:

```bash
  bash -c "/usr/local/bin/python source/sim_to_real_so101/scripts/lerobot_eval.py \
    --scenes outputs/scenes/so101_vials_act_v1_val60.json --episode_length_s 40 \
    --policy_host 127.0.0.1 --policy_port 5555 \
    --repo_id <user>/<eval dataset> --repo_root outputs/<run> --model_name <model>/<step> \
    > outputs/<run>.log 2>&1"
```

- Each episode is reset from its seed with its vials in the rack, and its start state is compared with the
  manifest before the policy acts. Tolerances: 5 mm and 5° for the layout (the vials settle in physics; the
  heading of an upright vial isn't compared), 0.02 rad for joints, 1e-4 relative for lights, cameras and
  colours. In practice a replay matches exactly.
- **Any difference stops the eval with exit code 3** and lists the fields, e.g.
  `lights./World/sky_light.texture: 'hospital_room_2_1k.exr' != 'climbing_gym_1k.exr'` after an HDRI was added
  to `assets/hdri/` (the sky is picked by index from the sorted file list, so one more file changes most
  scenes). Changes to a randomization range or to the order of the reset events show the same way. Fingerprint
  differences are printed at the start (`[SCENES] since the manifest was written: ...`); the start states decide.
- `--task` defaults to the manifest's task; `--num_episodes` and the instructions come from the manifest.
- Recorded: each episode's `eval_results.jsonl` line gets the plan fields, `start` (its start state),
  `scene_manifest` (first 12 hex digits of the manifest's sha256), `manifest_episode` and `repeat`; `eval_runs.jsonl` gets `scenes` (file, sha256,
  split, dataset, first seed, any fingerprint drift); a copy of the manifest goes to
  `meta/eval_scenes/<name>_<sha12>.json`. The card names the manifest and its hash, and the per-episode table
  shows each episode's sky. Two evals with the same manifest hash started from the same scenes.

#### Several envs in one process (`--num_envs N`)

A manifest of 120 or 450 scenes is hours of sim at one env. `--scenes` runs on N envs in one Isaac process: each
env takes the next manifest episode as soon as its own ends, and all episodes go into one dataset and one card.

```bash
    lerobot_eval.py --scenes <manifest> --num_envs 4 --episode_length_s 40 --policy_host 127.0.0.1 \
      --policy_port 5555 --repo_id <user>/<eval dataset> --repo_root outputs/<run> --model_name <model>/<step>
```

- **The scenes are the same at any N.** One waiting env is reset per env step, alone, so its reset events draw
  from its own scene seed. The loop ends each episode itself: a vial placed (the success test), or the episode's
  time limit. The task's own time-out and success terminations are replaced by one the loop sets, because they
  would reset several envs in one step, unseeded. Every start is checked against the manifest as with one env,
  so a manifest written with one env replays with N.
- **Images are the same as with one env** (`utils/multi_env_render.py`, as in the IK agent): the dome light is
  moved under each env (each env has its own sky, recorded under the same `/World/sky_light` key), every env's
  lights are tagged with its render partition, the wrist camera's depth of field is compensated for the tiled
  render, and the robot's instanced visuals are de-instanced.
- **One policy client per env**, each with its own action queue and instruction, all on one server. The server
  must answer each query on its own (a whole chunk per observation, no per-client state), as `serve_policy.py`
  does: a reset from one env's client resets the server's policy for all.
- **Recording:** each env buffers its open episode in RAM (about 2 GB for 40 s with two cameras). Episodes are
  queued in the order they end; `manifest_episode` and `env_id` in `eval_results.jsonl` say which scene and env
  each one was. When more than N episodes wait for the video writer, the sim pauses (it only advances in
  `env.step`, so no episode changes).
- **Throughput** goes to `meta/eval_throughput.json` per run (envs, episodes, wall time, episodes/h,
  env-steps/s, the time the sim waited for the writer), and the card prints it under the run.
- `--test_plan` stays at one env: its scenes are planned one at a time. Freeze them with
  `make_scene_manifest.py` and run the manifest on N envs.
- No 'R' manual reset with `--scenes`.

### Language-grounding eval (`--language`)

Does a language-conditioned policy (π0.5, GR00T) pick the vial the instruction names? The protocol (Notion:
"Language grounding: same scene, different instructions") replays each scene several times, once per instruction.
A **language manifest** freezes the scenes and their trials:

```bash
docker exec -e SIM2REAL_CODE_VERSION=$(git describe --always --dirty --abbrev=12) \
  -e PYTHONPATH=/workspace/Sim-to-Real-SO-101-Workshop/source \
  -w /workspace/Sim-to-Real-SO-101-Workshop teleop \
  /usr/local/bin/python source/sim_to_real_so101/scripts/make_scene_manifest.py \
    --plan source/sim_to_real_so101/configs/datagen/big.yaml --split val --first_scene <past the val demos> \
    --language --scenes 40
```

- Scenes have 2 or 3 vials on the table, in the config's shares; the third vial, if any, starts in the rack. A
  scene is used only if its neighbours are far enough apart in bearing for ordinals, and every vial can be named
  by each "in turn" reference type (so the caps on the table are all different), and its rack vial is seated
  (as for closed-loop manifests). Skipped scenes are logged with the reason.
- **Trials per scene** (`utils/language_trials.py`), all from the same start state:
  - *named* (protocol part 1): every vial named in turn by cap colour, by ordinal from the left and by ordinal from
    the right, with the training rows' exact wording, plus "nearest" when one vial is clearly nearest. Only rows
    enabled in the config are used. A 3-vial scene gets 9 or 10 named trials; a 2-vial scene 6 or 7.
  - *control* (part 3): `empty` (""), `generic` ("Put a vial in the rack"), `absent` ("Put the vial with the
    green cap in the rack"; no cap is green), `paraphrase` (unseen wording that names a vial by its cap: "Grab the
    pink one and put it in the rack"), and any `--custom_instruction` text. Only `paraphrase` has a target.
  - `--ref_types` and `--controls` take subsets.
- Each trial records every vial's position from the robot's point of view (`left`, `middle`, `right`) for the
  confusion by position and the mirror rate (part 2). Part 4 (reorient vs put) needs phase-label models and
  reorient episodes, which the generator doesn't make yet.
- Default name: `outputs/scenes/<run_name>_<split>_lang<scenes>[_from<N>].json`.

Run it like any manifest. `--repeats R` plays every trial R times in a row, because a sampling policy (GR00T)
gives each its own rollout:

```bash
    lerobot_eval.py --scenes outputs/scenes/so101_vials_lang_big_v1_val_lang40_from<N>.json --repeats 3 \
      --episode_length_s 40 --policy_host 127.0.0.1 --policy_port 5555 --repo_id ... --repo_root outputs/<run>
```

- Each episode's `eval_results.jsonl` line gets `language` (scene, kind, control, trial, positions, named
  position, repeat) and `manifest_episode`. A trial without a target has `success: null` (named-vial success
  doesn't apply); `success_any` still says whether some vial was placed. The empty instruction is stored as ""
  in meta; its dataset task reads `(empty instruction)`, because a LeRobot task can't be empty.
- **Metrics** (`utils/language_metrics.py`). *Picked* is the first vial lifted off the table, the policy's choice
  even when it then fails to place it:
  - **target accuracy**: picked = named, against chance = 1 / vials on the table; also per reference type
  - **named success** and **task success** (any vial in the rack)
  - **instruction sensitivity**: in each scene × reference type × repeat whose trials name different vials, does
    the picked vial change? Near 0 means the language is ignored
  - **mirror rate**: ordinal trials naming the left or right vial where the mirrored one was picked
  - the confusion of named vs picked position, and per control what was picked and placed
- **Intervals (95%)** count scenes, not trials, because a scene's trials share one layout. A rate whose scenes
  give at most one outcome each (each control, "nearest", sensitivity per reference type) gets the Wilson
  interval. A rate with several outcomes per scene (target accuracy overall and per in-turn type, mirror rate,
  task success) gets a scene bootstrap: whole scenes are drawn with replacement 10,000 times (fixed seed), and
  the interval is the 2.5th to 97.5th percentile of the draws' rates. At 0% or 100% every draw is the same, so
  the interval falls back to Wilson over scenes.
- **Conclusion rule** (Notion SIM2R-24), printed on the card: the policy *uses the instruction* if the lower end
  of the target-accuracy interval is above chance. If the interval includes chance, the named vial is picked no
  more often than at random. Instruction sensitivity then only says how: near 0 means always the same vial,
  near its random-picker level (printed next to it, about 69% for 2–3 vials) a varying one. A policy that picks
  at random scores high sensitivity, so sensitivity alone never shows that the instruction is used.
- The card gets a "Language grounding" section; on the host,
  `python source/sim_to_real_so101/scripts/language_summary.py --root outputs/<run> [--json metrics.json]` prints
  the same tables.
- Develop and choose checkpoints on validation scenes (`--split val --first_scene` past the demos); a test
  language manifest is for the final result only.

### Failure phases and comparing checkpoints

With `--test_plan` or `--scenes`, every episode records the **deepest phase** each vial that started on the
table reached. `phase` is the named vial's, `phase_any` the deepest of any table vial (also the value of `phase`
in a control trial without a target). The phases, in order (`PHASES` in `utils/test_episodes.py`):

| Phase | The vial |
|---|---|
| `not_lifted` | never rose 3 cm above where it started |
| `lifted` | was lifted, but its centre never got over the rack's footprint while lifted |
| `over_rack` | was held over the rack, but its centre never went below the rack's top (73 mm) |
| `in_slot` | went into a slot (centre over the rack, below its top), but was never seated |
| `seated` | was seated at some step (either way up, held or not), but never placed |
| `placed` | seated cap-up with the gripper clear for 1 s: a success if it is the named vial |

When the named vial reached `seated` or `placed`, the episode also records `seated`: `cap_down` (it sat
cap-down at some step), `held` (it sat cap-up while a finger touched it), `released` (it sat cap-up and
clear) and `longest_clear_s` (the longest cap-up-and-clear run). A `seated` failure with `released` false and
`held` true was never let go; with `released` true it was let go but didn't stay 1 s.

A failed episode's `phase` says where the attempt stopped. The console prints it for each failure
(`TIMEOUT, target reached in_slot`), and the card has a table of failures by phase. Evals recorded before
phase tracking have no `phase` field.

**Comparing checkpoints.** Evaluate each checkpoint on the same manifest, each into its own `--repo_root`.
Then pair their episodes on the host (no Isaac Sim, no extra packages):

```bash
python source/sim_to_real_so101/scripts/eval_compare.py \
  --root outputs/eval_act_020000 --root outputs/eval_act_040000 --root outputs/eval_act_060000 --json cmp.json
```

- Per checkpoint: success count, rate, standard error and the 95% Wilson score interval, overall and by vials
  on the table, and the failures by phase.
- Per pair (each checkpoint against the previous one; `--against first` for the first): episodes are paired by
  `(scene_manifest, manifest_episode, repeat)`. It prints the 2×2 table (both, only one, only the other,
  neither), the difference in success rate with Newcombe's paired interval (1998, method 10, from the two Wilson
  intervals) and the exact two-sided McNemar p-value (binomial test on the discordant pairs).
- `--json` writes all of it plus the outcome table: one row per manifest episode with its scene seed, vials on
  the table and each checkpoint's outcome.
- `--metric success_any` compares "any vial from the table placed" instead of the named vial.
- It stops if the roots used different manifests, if a root holds several models, or if a manifest episode
  appears twice in a root (two runs appended to one dataset).

The statistics are in `utils/eval_stats.py`. They reproduce the published examples: StatsDirect's Armitage
and Berry data (20, 12, 2, 16 → 0.056156 to 0.329207) and the CAMIS MOVER-W example (20, 15, 6, 5 →
0.002602 to 0.369943).

### Action horizon

`--action_horizon` is the number of env steps executed per server query. A policy is trained to play
`n_action_steps` of each chunk, and the server resamples each chunk by its `--action-repeat`, so by default the
client executes **`n_action_steps` × `action_repeat`** steps. `serve_policy.py` reports both, with `chunk_size`,
in the info of every reply. With LeRobot 0.6.1's defaults and `--action-repeat 2`:

| Policy | `chunk_size` / `n_action_steps` | Action horizon (60 Hz env) |
|---|---|---|
| ACT | 100 / 100 | 200 |
| π0.5 | 50 / 50 | 100 |
| GR00T | 40 / 40 | 80 |

A server that doesn't report them (`run_gr00t_server.py`, an older `serve_policy.py`) gets the old rule with a
warning: 200 for an ACT server, 16 for any other. `--action_horizon` overrides all of this. The resolved
horizon and where it came from (`action_horizon_source`: `server`, `flag` or `fallback`), plus what the server
reported (`server_n_action_steps`, `server_chunk_size`, `server_action_repeat`), are in `meta/eval_runs.jsonl`
under `resolved`, and on the card. `so101_eval.py` (the real arm) uses the same rule; its loop runs at the
dataset's 30 Hz, so start its server without `--action-repeat` and it executes `n_action_steps`.

Evals are only comparable if their action horizons match, or the card says why they differ. See the lesson below.

## What gets recorded

With `--repo_id` and `--repo_root`, every episode is saved, success or not, as a LeRobot v3.0 dataset
(parquet and one mp4 per camera, 30 fps, leader-arm units). In `meta/`:

| File | Contents |
|---|---|
| `eval_results.jsonl` | One line per episode: success, terminated, truncated, env steps, duration, seed, instruction, model, action horizon, `eval_run`, and `layout`; with `--test_plan` / `--scenes` also the plan fields, `success_any`, `first_lifted`, `placed`, `phase` and `phase_any` |
| `eval_runs.jsonl` | One line per invocation: the exact command, every argument value, values resolved at run time (action horizon and its source, server policy type and the `n_action_steps`, `chunk_size` and `action_repeat` it reported, episode length, env step, recording stride), code version, package versions, GPU, first episode index |
| `eval_predictions/episode_<index>.npz` | Every chunk the server returned, whole (not only the executed part): `query_env_step` (Q,) and `chunks` (Q, T, 6), env rate, dataset units |

`layout` is where the rack and vials were at the first policy query (env step 10, once the vials have
settled), in the env frame in metres (+x away from the robot, +y the robot's left): the rack centre and
yaw, and each vial's centre, state (`lying` with its heading, `standing`, or `in_rack`) and cap colour.
Together with the seed, it shows the distribution of scenes the policy was tested on.

## Push it with a documented card

On the host, with LeRobot, `huggingface_hub` and matplotlib:

```bash
python source/sim_to_real_so101/scripts/eval_push.py --root outputs/<run> --repo-id <user>/<eval dataset> \
  --card card.json --push
```

It validates the dataset (loads it, decodes frames, checks one result line per episode), draws the plots,
pushes the dataset, and adds an "Evaluation run" section to the card. Without `--push` it only validates,
draws and prints the section; `--card-only` uploads just the plots, predictions and the section.

The card section contains the seed, the recorded command and all argument values, code and package
versions, per-episode results, a table and a top-down chart of the start layouts, and per episode a chart of
every joint: observed state, executed action, every predicted chunk with its executed part, and a line at
each new prediction. `card.json` adds what the dataset can't know (all keys optional):

```json
{
  "summary": "One paragraph: what was evaluated and why.",
  "result_notes": "What the episodes show, beyond the success count.",
  "policy_path": "<pretrained_model dir, its train_config.json fills the policy table>",
  "server_command": "python serve_policy.py --policy-path ... --action-repeat 2",
  "server_params": {"--action-repeat": 2},
  "notes": ["Anything else worth knowing."]
}
```

For datasets recorded before predictions were saved,
[eval_predictions_offline.py](../source/sim_to_real_so101/scripts/eval_predictions_offline.py) rebuilds
`meta/eval_predictions/` by re-running the policy on the recorded frames at the original query steps. The
plots then say "offline re-inference".

## Lessons learned

**An eval that stopped on an error still exits with code 0.**
Symptom: `raise SystemExit(...)` inside the simulation loop prints its message, but the shell sees exit code 0,
so a script running evals for several checkpoints takes the run as finished.
Cause: Kit shuts the app down on interpreter exit and the process ends with 0.
Fix: stop cleanly (drop the open episode, let the recorder write the queued ones, close the env), then
`os._exit(code)`. `--scenes` does this on a mismatch, with code 3.

**With several envs, the same scene seed gives different caps and sky.**
Symptom: with `--scenes --num_envs 4`, the first episode stops with `[SCENES] episode 0 (scene 11002097) doesn't
start as in so101_vials_act_v1_val120_from71.json: 8 difference(s) ... layout.vials.0.cap: 'blue' != 'red' ...
lights./World/sky_light.texture: 'burnt_warehouse_1k.exr' != 'abandoned_garage_1k.exr'`, while the vial and rack
poses match. With one env the same scene matches.
Cause: `reset_vials_rack_random_layout` read the rack slots with the env-regex path, which matches every env's
rack: with 4 envs it saw 4 x the slots, so `torch.randperm(n_slots)` (the slots of the vials forced into the
rack) drew differently, and every later draw of the reset (cap colours, then the sky) shifted.
Fix: read one rack's slots (env 0's; slot poses are local to the rack). One env is unchanged, so manifests
written before the fix still replay.

**The same scene seed gives a different sky.**
Symptom: `[SCENES] episode 0 (scene 11002026) doesn't start as in <manifest>: ...
lights./World/sky_light.texture: 'hospital_room_2_1k.exr' != 'climbing_gym_1k.exr'`.
Cause: `randomize_sky_light` picks the HDRI by index from the sorted `*.exr` list; a file added to or removed
from `assets/hdri/` shifts the pick for most seeds (the exposure, drawn first, stays the same).
Fix: restore the folder, or write a new manifest and stop comparing with evals of the old one.

**A frozen scene with a vial resting on the rack doesn't replay.**
Symptom: `[SCENES] episode 362 (scene 12002619) doesn't start as in test450.json: 2 difference(s), the eval would
not be comparable: layout.vials.2.xy.1: 0.0832 != 0.1047  layout.vials.2.z: 0.1436 != 0.1648`.
Cause: the eval reset puts k vials into k random slots; now and then one settles on the rim or on another vial
instead of in its slot. It still counts as `in_rack`, but where it comes to rest varies between runs, and it can
fall into the free slot during the trial. All training starts have their rack vials seated.
Fix: `--test_plan` and `make_scene_manifest.py` (closed-loop and `--language`) skip such scenes
(`rack vial not seated`). Manifests written before this can contain them: write them again.

**A vial left standing on the rack's rim counts as placed.**
Symptom: `so101_vials_lang_big_v1_val` episode 30 (scene 1002042) is a saved demo, but its `layout_end` has
`vial_3` `in_rack` at z 0.1233 with the rack at 0.0341: 3.2 cm above a seated vial (0.0568 m). The next pick in
that scene starts with it there.
Cause: the in-rack test (`_in_rack` in `utils/vial_pick_place.py`, and `rack_local_z_max` of the env's
`vial_placed_on_rack` terms) took the vial's *root* below 0.1 m in the rack frame. A seated vial's root is at
0.016 m, so a vial resting on the rim, on another vial or upside down passed. The IK agent's demo success, the
eval's `placed` and the env's success termination all used it.
Fix: a vial is placed only when its centre is within 3 mm of the seated height. Evals run before this can count a
vial on the rim as a success: check the `layout` (`z` of an `in_rack` vial minus the rack's `z`) before comparing
them with newer ones. The layout's `state` is still `in_rack` for such a vial, so `unseated_rack_vials` can find
it.

**A vial seated cap-down, or still in the gripper, counts as placed.**
Symptom: the ACT experiment defines success as the vial seated cap-up with the gripper clear for 1 s; the
closed-loop test passed a vial seated for 25 env steps (0.42 s) either way up, also one the policy still held.
Cause: `_in_rack` checks only that the vial's axis is vertical (`abs` of its z component), and nothing looked at
the gripper's contacts. (A cap-down vial dropped into a slot rested higher, its cap being wider than the body, and
failed the 3 mm test anyway; the cap-up check makes the rule explicit.)
Fix: `TestEpisodes` counts a vial as placed only when it is seated, cap-up, and neither finger touches it, for 1 s
without a break (`contact_gripper` on the fixed finger was added next to `contact_grasp` on the jaw).
`--test_plan` and `--scenes` evals run before this used the 25-step rule: their successes are not comparable with
newer ones. The env's own success termination (plain `lerobot_eval.py` runs, `vial_placed_on_rack_termination`)
still uses the old rule.


**ACT reaches the object, then hovers and stutters next to it.**
Symptom: in the visualizer, the action sits on the state after the approach; the gripper never closes;
a small sawtooth in the action repeats every few frames.
Cause: the client executed 16 env steps (8 policy frames) of each 100-frame ACT chunk, then asked again.
Each chunk starts with a slow approach and only grasps 40 to 50 frames in, so re-planning every 8 frames
kept postponing the grasp. Each new chunk also starts a few degrees off the previous one: the stutter.
Check: re-run the policy on a stalled recorded frame and plot the whole chunk against the executed part
(the trajectory plots of `eval_push.py` show exactly this).
Fix: execute the policy's whole `n_action_steps` (× the server's action repeat), now the default for every
policy whose server reports them (see Action horizon above). On NoWalls-DR, seed 1984, the 80k
checkpoint went from 0/10 stalled episodes to 1/5 successes with real grasp attempts.

**`ModuleNotFoundError: No module named 'msgpack'` when `lerobot_eval.py` connects to the policy server.**
Cause: the GR00T client (`gr00t_client/server_client.py`) packs its messages with msgpack, and the sim image
installed only `pyzmq`. Fix: `docker/sim/Dockerfile` installs `msgpack` too; rebuild the image. In a running
container: `docker exec teleop /opt/isaaclab-venv/bin/python -m pip install msgpack` (gone when it stops).

**The eval stops writing episodes and never exits.**
Cause: LeRobot's `save_episode()` encodes multi-camera videos in a `ProcessPoolExecutor`, which forks from
the multi-threaded Isaac Sim process and can deadlock. Fix: the eval recorder encodes in-process
(`parallel_encoding=False`).

**`lerobot_eval.py: error: unrecognized arguments: --headless`.**
Cause: Isaac Lab 3.0 dropped `--headless`. Fix: leave it out; the app is headless unless `--visualizer` is set.

**`PermissionError: [Errno 13] Permission denied: 'outputs/<run>/...'` from eval_push.py or
eval_predictions_offline.py.**
Cause: the container writes the dataset as root, and the host tools add `plots/` and `meta/eval_predictions/`.
Fix: hand the folder to your user from inside the container:
`docker exec teleop chown -R $(id -u):$(id -g) /workspace/Sim-to-Real-SO-101-Workshop/outputs/<run>`.

**A success that didn't happen.**
Cause: the success termination fires when a vial spawns inside the rack (about 1 scene in 3 in the DR
tasks) and the open gripper brushes it. Check the `layout` of the episode for an `in_rack` vial and watch
the video before counting a success.
