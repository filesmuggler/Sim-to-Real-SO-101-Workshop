# Generating a balanced dataset from a task config

How to generate a training and validation dataset of scripted IK demonstrations in which every task (instruction)
has an exact number of episodes, and how to publish it. The demonstrations come from the IK agent
([ik-pick-place.md](ik-pick-place.md)); this page covers the run config, the generator, its checks and the page
that fills the config.

## What a run produces

- **Episodes home to home.** Every episode starts and ends at the arm's home pose. Several vials can be picked
  from one scene, one episode each, with the arm home in between.
- **One instruction per episode, naming its vial.** The instruction names the vial by cap colour, by its
  position counted from the robot's left or right, or as the one nearest the robot. With one vial on the table,
  it is "Put the vial in the rack". The regrasp is part of the same episode.
- **Exact quotas.** Each enabled task row gets an exact number of episodes, and so does each count of vials on
  the table (3, 2, 1).
- **Three splits by scene seed.** Training scenes use `seed + i`, validation scenes `seed + 1_000_000 + i`.
  `seed + 2_000_000 + i` is reserved for the final closed-loop sim eval and is never used for demos.
- **Two datasets.**
  - `<run>_val`: the validation episodes alone.
  - `<run>`: the training episodes followed by a copy of the validation episodes. Training it with
    `--dataset.eval_split=<printed value>` holds out exactly that copy. LeRobot holds out the last
    `ceil(n × split)` episodes of each task, and the generator makes every task's validation count exactly
    `validation_fraction` of its training count.

## The run config

Configs live in [configs/datagen/](../source/sim_to_real_so101/configs/datagen/):

- `so101_vials_lang_v1.yaml`: the 10 "Put" rows plus "Put the vial in the rack", for π0.5 and GR00T.
- `so101_vials_nearest_v1.yaml`: "nearest" plus "Put the vial in the rack", for ACT, which ignores the
  instruction.

The `tasks:` list holds every row the generator knows, one line each; a commented-out line is disabled. Rows the
generator can't produce yet (needs-reorienting, generic, the "Reorient …" rows) are listed commented out, with
the reason.

Quotas are computed as follows (`utils/datagen.py`, `quotas()`):

1. `vials_on_table` splits the episodes by the number of vials off the rack at the start of an episode.
2. Each row serves only some vial counts. "Put the vial in the rack" serves 1 vial. The third-from rows serve 3
   vials. The other rows serve 2 and 3.
3. Rows that serve the same counts share their episodes equally; `weight:` on a row changes its share.
4. Validation quotas are drawn first. Training is `episodes / validation episodes` times each validation quota,
   so the per-task split is exact when that ratio is an integer.

For `so101_vials_lang_v1`: 40 training and 4 validation episodes for each of the 10 rows, 200 and 20 for "Put
the vial in the rack", and 200 training episodes for each vial count. `eval_split` = 1/11.

## Run it

In the sim container (see [docker/README.md](../docker/README.md)), with the code version from the host:

```bash
docker exec -d -e SIM2REAL_CODE_VERSION=$(git describe --always --dirty --abbrev=12) \
  -e PYTHONPATH=/workspace/Sim-to-Real-SO-101-Workshop/source \
  -w /workspace/Sim-to-Real-SO-101-Workshop/source teleop \
  bash -c "/usr/local/bin/python -m sim_to_real_so101.scripts.generate_dataset \
    --config sim_to_real_so101/configs/datagen/so101_vials_lang_v1.yaml > ../outputs/datagen_lang_v1.log 2>&1"
```

[generate_dataset.py](../source/sim_to_real_so101/scripts/generate_dataset.py) does the following:

1. Records `<run>_train_only`, then `<run>_val`, each with `ik_pick_place_agent.py --plan <config> --split
   train|val`.
2. Merges them into `<run>` with LeRobot's `aggregate_datasets`.
3. Runs the checks.

The logs are `<output_root>/<run>_train.log` and `_val.log`. Their throughput lines end with the plan's
progress (`plan: 120/600 saved; by vials on the table 1: …`).

To keep datasets on another disk, make the repo's `datasets` a link to a folder there and restart the
`teleop` container (Docker resolves the link when it mounts the folder; the disk must be mounted before the
container starts). Then `output_root: datasets` writes there.

**If the sim crashes, start the same config again.** A run that stops part-way resumes: a split folder that
already has episodes keeps them, the quotas count them, and the scenes continue after the last saved scene, so
no scene seed is used twice. A split whose recording crashes (exit code < 0, or 139, 134 or 135 from Isaac Sim's
crash reporter) is resumed automatically, up to `--retries` times (default 5); its later logs are `<run>_train.retry1.log` and so on, and
`meta/datagen_report.json` gets a `resumed` entry. A split whose folder has `meta/datagen_report.json` is
finished and is skipped. Resuming refuses if the config differs from `<output_root>/<run>.config.yaml`, the one
the folders were recorded with. On the page, press "Save and start" again with the config unchanged.

For a quick test, override the size: `--episodes 30 --validation_fraction 0.3333333333 --run_name test
--output_root outputs`. With `--skip_recording`, it merges and checks existing split folders again.

**The planner.** [utils/datagen.py](../source/sim_to_real_so101/utils/datagen.py), `Planner`, is the
controller's `target_fn`. Before each pick it does this:

1. It takes the scene snapshot and lists what each vial can be called (`InstructionLabeler.all_references`).
2. It chooses the open row the quotas need most, with rows that can serve only the current vial count first.
3. Within that row, it prefers the cap colour and side seen least so far.

If the current vial count is already full but a smaller count still needs episodes, the planner asks for a
**transit pick**. The arm moves a vial into the rack and returns home, as in any other pick, but nothing is
recorded; the next episode starts from the smaller table. A 1-vial episode can only come after the picks at 3
and 2 vials, so without transits the last 1-vial quota could never be filled. The next episode's `pick_index`
counts the transit picks too. If everything still open at this vial count is in flight in other envs, the
env waits at home and asks again (an episode in flight may still fail). Otherwise, if the scene can't serve any
open quota, the planner ends the scene.

An episode counts once it is saved. A discarded one (rack moved, out of attempts) frees its quota for another
try. The report (`meta/datagen_report.json`) lists, per split:

- the quotas and saved episodes;
- the balance of target cap and side within each row;
- the scenes ended without a fitting task;
- the transit picks;
- the instruction mismatches, which must be 0.

## Checks

The checks are in `meta/datagen_checks.json` of both datasets ([utils/datagen_checks.py](../source/sim_to_real_so101/utils/datagen_checks.py)):

| Check | Passes when |
|---|---|
| `home_to_home` | Every episode's first and last frame are within 2 units of home on every arm joint |
| `no_first_frame_leakage` | No episode's frame 0 differs from frame 2 by much more than frame 2 from frame 4 (a stale render) |
| `instruction_names_one_vial` | The instruction is its row's, the requested reference was valid, and the words fit the target and no other vial in the episode's scene snapshot |
| `quotas` | Every task and every vial count exactly at its quota, in both splits |
| `seed_ranges` | Every scene seed in its split's range, none in the test range, no seed or start layout shared by training and validation |
| `eval_split_holds_out_validation` | For every task, the last `ceil(n × eval_split)` episodes are exactly the validation copy |
| `one_video_file_per_episode` | No mp4 holds more than one episode (otherwise the Hub's viewer plays past an episode's end into the next one) |
| `metadata` | Every episode has its start and end layout and attempt count; every recording has a code version; the run config is saved |

The generator exits with code 1 if a check fails, and `datagen_push.py` refuses to push.

## Publish it

On the host, with LeRobot (with its `dataset` extra), `huggingface_hub` and matplotlib. One way to make that
interpreter, which the page's `--push-python` also takes:

```bash
uv venv ~/.venvs/lerobot-push --python 3.12
uv pip install --python ~/.venvs/lerobot-push/bin/python "lerobot[dataset]" matplotlib
```

First hand the folders to your user, because the container writes them as root:

```bash
docker exec teleop chown -R $(id -u):$(id -g) /workspace/Sim-to-Real-SO-101-Workshop/datasets/<run> \
  /workspace/Sim-to-Real-SO-101-Workshop/datasets/<run>_val
python source/sim_to_real_so101/scripts/datagen_push.py --root datasets/<run>          # card and plots only
python source/sim_to_real_so101/scripts/datagen_push.py --root datasets/<run> --push   # and push both
```

`--repo_id <user>/<name>` pushes to other repos than the config's (the validation one becomes `<name>_val`), for
example a scaled-down test run that must not land in the real dataset's repo.

Both cards get an "How this dataset was generated" section and link to each other. The section contains:

- the splits and seed ranges;
- the episodes per instruction and per vial count;
- the episodes per vials on the table / in the rack at their start (3/0, 2/1, 1/2: every scene has all 3 vials),
  and how the rack vials got there: placed by an earlier pick in the scene, or spawned in a slot at reset;
- the share of episodes with a retry;
- the checks;
- the full run config;
- the recording commands and code version;
- a chart of the start layouts in the robot frame (`plots/layouts.png`);
- a chart of episodes per task (`plots/tasks.png`).

To update only the cards of datasets that are already pushed (after a change to the card), `--card_only` renders
them from `meta/` alone and replaces the section in `README.md` and `meta/datagen_card.md`. `meta/` can come from
the Hub when the local folders aren't at hand:

```bash
hf download <user>/<run> --repo-type dataset --include "meta/*" --local-dir /tmp/cards/<run>
hf download <user>/<run>_val --repo-type dataset --include "meta/*" --local-dir /tmp/cards/<run>_val
python source/sim_to_real_so101/scripts/datagen_push.py --root /tmp/cards/<run> --card_only
```

## The page

[datagen_page.py](../source/sim_to_real_so101/scripts/datagen_page.py) is a small page to fill a config and
start a run. Start it on the host only when you need it; it listens on 127.0.0.1:

```bash
uv run --with fastapi --with uvicorn --with pyyaml --with python-multipart \
  python source/sim_to_real_so101/scripts/datagen_page.py --push-python <python with LeRobot>
```

- **Settings.** Choose a config and edit the run name, repo ids, episode count, validation fraction, seed,
  envs and output folder (`datasets/…` or `outputs/…`: the only folders the container can write to). "Save as" writes a new config file.
- **Total episodes.** Training + validation episodes. Change it instead of "Training episodes" to size a run by
  its total: the page sets the training episodes so that training + validation comes to that total (or the
  nearest total the validation fraction allows) and preferring an exact per-task split, e.g. 1,100 → 1,000 + 100.
  If both fields change, the total wins.
- **Task matrix.** The matrix is a list of checkboxes, with the train + validation quota next to each row.
  Ticking a row uncomments its line in the config; unticking comments it out. Settings are rewritten in place,
  so hand edits and comments survive.
- **Recovery demos.** The field is disabled until the controller supports deliberate misses (#30).
- **Save and start.** It saves the config and starts `generate_dataset.py` in the container, one run at a time.
  The page then shows the progress lines and the checks.
- **Upload.** If "Upload" is ticked and every check passes, the page pushes both datasets with
  `datagen_push.py`.

## Lessons learned

**The machine runs out of memory and reboots about 80 minutes into a run; the train log's throughput lines show
`writer backlog` climbing (3, 9, 13, 20, ... 39).** Cause: a finished episode waits in RAM until the writer thread
has encoded its videos and saved it, about 1.1 GB per episode (700 frames, two cameras). The 11-task language
config produced about 160 episodes an hour, faster than the writer saves them (about 130 an hour), so the queue
grew without limit: 39 waiting episodes were about 43 GB, on top of Isaac Sim. The ACT config was slower (about
96 an hour) and its backlog stayed at 0–2. Fix: the agent pauses the sim while `--max_writer_backlog` episodes
(default 6) wait, until half are written. The sim only advances in `env.step`, so the pause changes nothing in the
episodes. The throughput line says how long it has paused (`paused for the writer N s`). The run resumed from its
173 saved episodes; the half-written `data/chunk-000/file-173.parquet` ("Parquet magic bytes not found in footer")
was removed by the resume.

**Recording and merge finish, then the checks fail with `OSError: [Errno 24] Too many open files:
'.../videos/observation.images.ego/chunk-000/file-510.mp4'`, and nothing is uploaded.** Cause: LeRobot keeps an
open decoder and file handle for every mp4 it has read (`_default_decoder_cache`). With one file per episode and
camera, the 660-episode dataset has 1,320 files, more than the container's limit of 1,024 open files. The upload
runs only after the checks pass, so it never started. Fix: the leakage check clears that cache after each
episode. To finish a run that stopped there, rerun with `--skip_recording` (it merges and checks again) and push.

**`[DATAGEN] train recording failed (exit code -11)` after hours, and the split log ends in a crash report with
`libomni.syntheticdata.plugin.so` at the top of the backtrace.** Cause: Isaac Sim segfaulted in its camera
(synthetic data) graph, 4.3 hours into the 600-episode training split, at 414 saved episodes. The kit log had
shown `[omni.syntheticdata.plugin] OgnSdOnNewFrame : frames [...] discarded` a few times before. It is a crash
inside Isaac Sim, not in our code. Until then a run could not continue after a crash, so it lost the split. The saved episodes were intact (the recorder finalizes the
dataset after every episode). Fix: the split resumes from what it saved, automatically after a crash (above).

**`[DATAGEN] train recording failed (exit code 139)` and the split log ends in the same
`libomni.syntheticdata.plugin.so` crash report, with `terminating this process with exit code 139.`** Cause: the
same Isaac Sim crash (2.4 hours into resuming `so101_vials_lang_big_v1`, at 476 saved episodes), but this time its
crash reporter finished and exited with 128 + SIGSEGV = 139 instead of the process dying from the signal (-11).
The automatic resume only treated exit codes < 0 as crashes, so it gave up. Fix: exit codes 139, 134 and 135
count as crashes too, and `--retries` defaults to 5, since a long run can crash more than twice.

**Resuming fails within seconds with `ValueError: ...: 476 episodes in meta/info.json, 476 in meta/episodes, 475
label lines in meta/scene_labels.jsonl; they must agree to resume.`** Cause: the sim crashed after the recorder
had saved and finalized episode 475 but before it appended that episode's line to `meta/scene_labels.jsonl`. The
label holds the scene layout and the request, which can't be rebuilt from the saved episode. Fix: on resume, an
episode with no label line that is the last one is dropped: its data, video and `meta/episodes` files are removed,
`meta/info.json` is updated, and `meta/stats.json` is re-aggregated from the other episodes' per-episode stats
(the same result as LeRobot's running aggregate, to 4e-8). The log says
`[PLAN] episode 475 was saved but its label line wasn't (the sim crashed in between): dropping it`.

**The run finishes and the checks pass, but the page's push ends in `ImportError: 'datasets' is required but not
installed. Install it with: pip install 'lerobot[dataset]'`.** Cause: the `--push-python` interpreter had plain
`lerobot` (0.6.1), which no longer brings the Hugging Face `datasets` package without its `dataset` extra. The
page only starts the push once, so it doesn't retry. Fix: `uv pip install --python <push python> "lerobot[dataset]"`,
then run the push by hand: `<push python> source/sim_to_real_so101/scripts/datagen_push.py --root
datasets/<run> --push`.

**The page says "not running" right after "Save and start", and there is no log.** Cause: `output_root` was an
absolute host path (`/media/...`). The sim container only mounts the repo's `datasets/` and `outputs/`, so the
command to start the run failed inside it. Fix: the config is now rejected unless `output_root` is `datasets`,
`outputs` or a subfolder; copy the finished dataset elsewhere, or add a mount to the container.

**In the Hub's dataset viewer, the last seconds of an episode flicker between two robot colours (white and teal),
as if another scene leaked into it.** Cause: `aggregate_datasets` packed the merged dataset's episodes into a few
long mp4 files (its default 200 MB per file). The viewer plays each episode as a time window in that file and runs
past its end into the next episode, recorded in another env with another robot colour. The frames LeRobot decodes
for training are right (checked against the mp4: the other colour starts exactly at the episode's end time).
Fix: merge with `video_files_size_in_mb=1e-3`, so every episode keeps its own file as recorded; the
`one_video_file_per_episode` check fails otherwise.

**The run ends with `[PLAN] NOT all quotas filled: 26/30 saved; by vials on the table 1: 8/12, 2: 9/9, 3: 9/9`.**
Cause: a 1-vial episode needs the picks at 3 and 2 vials first. Once those counts were full, the planner ended
every new scene at its first pick, so no scene reached 1 vial again, and the run stopped at its scene limit.
Fix: transit picks (above).

**`AttributeError: module 'torchvision.io' has no attribute 'VideoReader'` in the leakage check.** Cause: in
LeRobot 0.4.3 the `pyav` video backend goes through torchvision's `VideoReader`, which the container's
torchvision doesn't have. Fix: the check decodes with `torchcodec` (installed in the container).

**Near the end of a split, most envs reset scene after scene (`placed [], 31 steps, 5 s wall`), and the run
nearly hits its scene limit.** Cause: the last open quotas were in flight in other envs, so every new scene had
nothing to record and ended at once. Fix: the planner answers "wait", and the env holds at home and asks again.

**The throughput line says `23 episodes saved` but `plan: 16/30 saved`, with no 3-vial episode counted.**
Cause: after placing a vial, the controller asks `target_fn` for the next one in the same step as it reports the
success; the recorder sees the success only after `env.step`. The planner kept one open choice per env, so the
new choice released the old one as unsaved and the save was then counted against the new one. Fix: the planner
keeps its open choices per env and vial, and releases one only when the vial was skipped before its first
attempt, or when the env starts a new scene.

**`layout_end` of a scene's last pick shows another scene: rack at z 0.06, every vial `lying` at z 0.05.**
Seen in `so101_vials_lang_big_v1` (375 of 1100 episodes) and `so101_vials_act_v1` (300 of 660): exactly the
episodes that end a scene. Cause: the controller reports the success and finishes the scene in the same step;
the env resets inside that `env.step`, and the recorder read the layout only after it, so it got the next scene
mid-spawn. Fix: `VialEpisodeRecorder.before_step` reads the layout of an env that reported a success before
`env.step`. Datasets recorded before this: the end of a scene's last pick is only in its video; for the other
picks, the next pick's `layout_start` shows where the vial came to rest.

**A demo whose vial ended on the rack's rim was saved as a success.** Cause and fix: the in-rack test, see
`docs/policy-evaluation.md` ("A vial left standing on the rack's rim counts as placed"). In the datasets recorded
before the fix, one episode is affected among the picks that can be checked: validation episode 30 of
`so101_vials_lang_big_v1` (1030 in the training repo's copy). Episode 40 (1040) starts with that vial on the rim.

**`{"detail":[{"type":"missing","loc":["query","request"],...}]}` (HTTP 422) when saving from the page.**
Cause: `from __future__ import annotations` turns the `Request` annotation into a string, and FastAPI can't
resolve it because it is imported inside the function. Fix: the page doesn't use the future import.
