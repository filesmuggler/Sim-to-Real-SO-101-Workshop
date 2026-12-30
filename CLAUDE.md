# CLAUDE.md

This is a fork of NVIDIA's SO-101 sim-to-real workshop, ported to Isaac Lab 3.0. The Isaac Lab extension
`sim_to_real_so101` (in `source/`) has the SO-101 vial-to-rack tasks, a scripted IK agent for demonstrations,
LeRobot recording, and policy evaluation in sim. `docker/real/` holds the real-robot container. Training and
MLOps (MLflow, S3, the GPU instance) live in the sibling repo `merry-n-pippin-training`.

## Task router: read these first

| When you work on | Code | Read |
|---|---|---|
| Container, drivers, Python env, dependency pins | `docker/sim/`, `docker/utils.sh` | `docs/docker-and-environment.md` |
| Isaac Lab 3.0 API changes (xyzw quaternions, `ProxyArray`, launcher) | anywhere in `source/` | `docs/isaac-lab-3-port.md` |
| Task and env configs, resets, randomization | `tasks/*_env_cfg.py`, `mdp/` | `docs/domain-randomization.md` |
| Scripted demos, multi-env, IK | `scripts/ik_pick_place_agent.py`, `utils/vial_pick_place.py`, `utils/so101_kinematics.py`, `utils/multi_env_render.py` | `docs/ik-pick-place.md` |
| Balanced dataset generation from a task config, its checks, page and push | `scripts/generate_dataset.py`, `utils/datagen.py`, `utils/datagen_checks.py`, `scripts/datagen_push.py`, `scripts/datagen_page.py`, `configs/datagen/` | `docs/dataset-generation.md` |
| Recording datasets, relabeling, pushing to the Hub | `utils/lerobot_recorder.py`, `scripts/lerobot_agent.py`, `scripts/lerobot_push_dataset.py`, `scripts/relabel_dataset.py`, `utils/vial_instructions.py` | `docs/recording-and-upload.md` |
| Policy eval in sim, frozen eval scenes, language-grounding protocol, eval datasets and cards | `scripts/lerobot_eval.py`, `utils/test_episodes.py`, `scripts/make_scene_manifest.py`, `utils/scene_manifest.py`, `utils/language_trials.py`, `utils/language_metrics.py`, `scripts/language_summary.py`, `utils/eval_scene.py`, `scripts/eval_push.py`, `scripts/eval_compare.py`, `utils/eval_stats.py`, `scripts/eval_predictions_offline.py`, `gr00t_client/` | `docs/policy-evaluation.md` |
| Real robot: calibration, control, eval rollout | `docker/real/scripts/` | `docker/README.md` |
| Real demonstrations: recording to the dataset standard, table grid, finalize/check | `source/so101_real/`, `utils/dataset_spec.py` | `docs/real-recording.md` |

Paths in the Code column are relative to `source/sim_to_real_so101/` unless they start with `docker/` or `source/`.

## Running things

- Sim code runs inside the `teleop` container (`docker/README.md`) with `/usr/local/bin/python`, the Isaac Lab
  wrapper. Plain `python` fails with "Isaac Sim not found". There is no `--headless` flag: runs are headless
  unless `--visualizer` is given.
- Host-side tools (`eval_push.py`, `eval_predictions_offline.py`; `eval_compare.py` needs only Python) need LeRobot, `huggingface_hub` and matplotlib.
  The container writes `outputs/` as root, so `chown` the run folder before writing to it from the host.
- After any change to tasks, `mdp/` or `utils/`, run the smoke test over all eight tasks (command in
  `docs/README.md`). Every task must print `SMOKE DONE`.
- Lint: `flake8` with the repo's `.flake8` (line length 120).

## Rules

- **Every eval is reproducible from its card.** Launch with
  `-e SIM2REAL_CODE_VERSION=$(git describe --always --dirty --abbrev=12)`. Record with `--repo_id/--repo_root`,
  push with `eval_push.py --card card.json --push`, then run `/eval-check`. The card needs:
  - the commands and every parameter value
  - the env seed
  - per-episode layouts
  - predicted chunks and trajectory plots
  - checkpoint and training details
  - results

  An eval is only comparable with another if task, seed, episode count, episode length and action horizon
  match, or the card says why they differ. Checkpoints of a generated dataset are compared on one frozen
  validation scene manifest (`--scenes`); the same manifest hash means the same starting scenes and lighting.
- **Check successes.** A vial can spawn in the rack and trigger a false success. Before counting a success,
  check the episode's `layout` for `in_rack` and watch the video.
- **Never mix test with validation or train.** Splits are separated by scene-seed range: train `seed + i`,
  validation `seed + 1_000_000 + i`, test `seed + 2_000_000 + i`.
  - Validation is used for `eval/eval_loss` and for choosing the checkpoint.
  - Test is the closed-loop sim eval only, and it has no recorded demos.
  - Never train on test scenes, never choose a checkpoint or tune on test results, and never generate data
    from test seeds.
  - Report final results only from the test range.
  - Real data (`so101-real`): the same seed offsets pick each split's planned layouts. Train and validation are
    separate recording sessions on the training cells; the held-out grid cells are test only, the start cells of
    the targets in the real-robot eval, never recorded as demos.
- **Lessons go in the matching `docs/<area>.md`** as symptom → cause → fix, with the exact error text.
  New areas get a page and a row in `docs/README.md`.
- **Present every eval and experiment result as a claude.ai artifact page**, never as a long chat answer or a
  local image path. The chat reply is a short summary and the link. The page has:
  - the finding as its title, and the key figures;
  - the charts (success with Wilson bars, or the loss curves);
  - a frame strip per episode, with its instruction, scene seed, target and the phase it reached;
  - eval speed;
  - the run details (checkpoint, code version, manifest hash, seed, parameters);
  - what's next.

  The HF card is still required; the page doesn't replace it. No account ids, ARNs or bucket names on the page.
  Also file it as a page in the Notion Diary, dated the day of the run, with Type Result and the code versions
  in Commits. Put a text summary of the key figures first, then the page's HTML uploaded and embedded, then
  the run details.
- **Plans go in Notion, not the repo.** Plans, designs, backlogs and acceptance criteria belong in the
  project's Notion Tasks database. `docs/` is for how things work and how to run them.
- **This repo is public.** No account ids, instance ids, IPs, key paths, tokens or private links in tracked
  files. The HF token stays on the host (`~/.cache/huggingface/token`), never in the image.
- **Scratch work goes in `.local/`**, which is gitignored. Never put probes in `source/` or `scripts/`.
- Work goes on a branch and is merged through a PR. Commit subjects follow `Area: what changed`, e.g.
  `IK agent: ...`, `lerobot_eval: ...`, `Docs: ...`.

## Skills for this project

- `/grill-task SIM2R-NN`: stress-test a Notion task's plan before a run.
- `/eval-check outputs/<run>`: check that an eval dataset and its HF card document the run.
- `/improve-setup`: end-of-session retro that turns corrections into memory, this file or docs.
