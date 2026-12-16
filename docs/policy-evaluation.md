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
| `eval_results.jsonl` | One line per episode: success, terminated, truncated, env steps, duration, seed, instruction, model, action horizon, `eval_run`, and `layout` |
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
