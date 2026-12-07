# Recording datasets and uploading them to the Hugging Face Hub

How `lerobot_agent.py` records LeRobot datasets in sim, the traps that leave you with empty datasets,
and how to upload a finished one.

## How recording works

```bash
python -m sim_to_real_so101.scripts.lerobot_agent \
  --task Lerobot-So101-Teleop-Vials-To-Rack-DR --viz kit \
  --port $TELEOP_PORT --robot_id $TELEOP_ID \
  --repo_id filesmuggler/<name> --repo_root datasets/<name> \
  --task_name "Pick up the vial and place it in the rack"
```

Recording is only on when `--repo_id`, `--repo_root` **and** `--task_name` are all given. At startup the
script creates `datasets/<name>/meta/info.json` with `total_episodes: 0`. That file alone is not a recording.

Keys (only while the **Isaac Sim window has focus**, which requires `--viz kit`):

| Key | Effect | Log line |
|---|---|---|
| `S` | start recording | `[INFO]: Started recording.` |
| `S` again | stop and queue the episode for saving | `Stopped recording.` → `Episode added to queue.` |
| `R` | reset the world (also stops and saves a running recording) | `Reset world...` |
| `C` | cancel the running recording and discard it | `Episode cancelled.` |

Saving runs in a background thread: `[ASYNC] received episode from queue...`, a `Processing frames`
progress bar, then **`[INFO]: Episode N saved.`** Only then is the episode on disk. The thread is a daemon:
**Ctrl+C before that line kills the save** and the episode is lost. Buffers hold up to 2 minutes (3600 frames
at 30 fps) per episode; frames beyond that are skipped.

### Scripted demos (no leader arm)

`ik_pick_place_agent.py` records the same dataset format without a leader arm: one episode per vial, with
retries kept in and given-up vials discarded. See
[ik-pick-place.md](ik-pick-place.md#recording-demonstrations).

## Lessons learned

**Empty datasets (`total_episodes: 0`).**
Cause: no episode was ever stopped and saved. Either the keys went to another window, S was only pressed
once, C was used, or the script was killed before `Episode N saved.`
Check: `python3 -c "import json; print(json.load(open('datasets/<name>/meta/info.json'))['total_episodes'])"`.

**"Failed to initialize dataset. folder already exists".**
Cause: an *empty* dataset folder can't be reopened. LeRobot finds no local episodes, falls back to the Hub,
and fails (`RepositoryNotFoundError 401`). A folder that already has episodes reopens fine, and new episodes
are appended.
Fix: delete the empty folder, or record under a new name. Folders written by the container are root-owned,
so delete them from inside the container: `rm -rf datasets/<name>`.

**Recording works on Isaac Lab 3.0.** It was verified headless on 2026-12-04 by pushing 60 frames from
`Vials-To-Rack` and sending the same stop event the S key sends. Result: `total_episodes: 1`, data parquet,
stats, and one MP4 per camera (`ego`, `external_D455`). RGB observations are `uint8` 0–255; the `float32`
in the printed Gym observation space is only the declared space.

## Uploading to the Hugging Face Hub

### Authenticate: keep the token on the host

The container runs with `--rm`, so a login made inside it (`hf auth login`) is gone when it stops. Keep the
token on the host and hand it to the container instead. Create a token with **Write** access at
https://huggingface.co/settings/tokens, then save it once, on the host:

```bash
mkdir -p ~/.cache/huggingface
read -rs -p "HF token: " T && printf '%s' "$T" > ~/.cache/huggingface/token && chmod 600 ~/.cache/huggingface/token; unset T
```

Either way below, the token reaches the container as `HF_TOKEN`, which `huggingface_hub` and LeRobot pick up:

- **Per session:** `docker exec -it -e HF_TOKEN="$(cat ~/.cache/huggingface/token)" teleop bash`
- **For every session:** the `docker run` command in [docker/README.md](../docker/README.md) passes
  `-e HF_TOKEN="$(cat ~/.cache/huggingface/token 2>/dev/null)"`. Without a token file it passes an empty value,
  which is ignored.

Check with `hf auth whoami`: it should print your Hub username.

Notes:
- **Don't put the token in `docker/env`.** That file is tracked in Git.
- **Pass it as `-e`, not `-v`.** Mounting `~/.cache/huggingface/token` with `-v` would make Docker create a
  root-owned *directory* named `token` on the host if the file doesn't exist yet.
- **It's visible to the container's inspector.** An environment variable shows up in `docker inspect teleop`.
  Use the per-session form if that matters on a shared machine.

### Push

Recording only writes the dataset to `datasets/<name>`. Nothing is uploaded until you push it. Before pushing:
- **The recording has finished.** Its last line is `[RECORD] N episode(s) written` (IK agent) or
  `Episode N saved.` (teleop).
- **You're logged in.** `hf auth whoami` in the container prints your Hub username (see "Authenticate" above).

Then, in the teleop container:

```bash
docker exec -it teleop bash
cd /workspace/Sim-to-Real-SO-101-Workshop

# repo id is <your Hub user>/<dataset name>, whatever --repo_id was used while recording
python -c "
from lerobot.datasets.lerobot_dataset import LeRobotDataset
LeRobotDataset('<hub-user>/<name>', root='datasets/<name>').push_to_hub(private=False)
"
```

- **Public or private.** `private=False` makes the dataset public: anyone can see and download it.
  `private=True` keeps it visible only to you (and your organisation). You can change this later in the
  dataset's settings on the Hub.
- **Use `push_to_hub`, not a plain `hf upload`.** It also creates the `v3.0` codebase-version tag that LeRobot
  needs to load the dataset from the Hub, plus a dataset card. Useful options: `tags=[...]`,
  `push_videos=False` (data only) and `upload_large_folder=True` (resumable).
- **The "large folder" warning is harmless.** `push_to_hub` prints "It seems you are trying to upload a large
  folder at once" even for a few hundred MB; it went through fine for 425 MB. For multi-GB datasets, or if
  an upload fails part-way, rerun with `upload_large_folder=True`.
- **Pushing again updates the dataset.** After recording more episodes into the same folder, push again with
  the same repo id.

Check that it's there and loads, from the container:

```bash
python -c "
from huggingface_hub import HfApi
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
api, repo = HfApi(), '<hub-user>/<name>'
print('private:', api.dataset_info(repo).private, '| tags:', [t.name for t in api.list_repo_refs(repo, repo_type='dataset').tags])
m = LeRobotDatasetMetadata(repo, root='/tmp/hub_check', force_cache_sync=True)
print(m.total_episodes, 'episodes,', m.total_frames, 'frames,', m.fps, 'fps')
"
```

It should show `tags: ['v3.0']` and the same episode count as `datasets/<name>/meta/info.json`. The dataset page
is `https://huggingface.co/datasets/<hub-user>/<name>`, and elsewhere it loads with
`LeRobotDataset('<hub-user>/<name>')`.

Verified on 2026-12-07: `filesmuggler/so101_vials_ik_test`, 51 IK-agent episodes (30,457 frames, 425 MB),
public, `v3.0` tag, and it reloads from the Hub with 51 episodes at 30 fps.

- **A login made inside the container doesn't survive it stopping** (`--rm`, and only the calibration
  subfolder of `~/.cache/huggingface` is mounted). That's why the token lives on the host; see
  "Authenticate" above.
