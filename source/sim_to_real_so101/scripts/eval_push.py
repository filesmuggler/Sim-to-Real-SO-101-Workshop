# SPDX-License-Identifier: Apache-2.0
"""Validate an eval dataset recorded by lerobot_eval.py, plot it, push it, and document the run in its HF card.

Runs on the host (no Isaac Sim): needs lerobot, huggingface_hub and matplotlib.

    python source/sim_to_real_so101/scripts/eval_push.py --root outputs/<run> --repo-id <user>/<name> \\
        --card card.json [--push | --card-only]

Without --push / --card-only it only validates, writes the plots and prints the card section.

* Validation: loads the dataset with LeRobot, decodes frames of the first and last episode, and checks that
  meta/eval_results.jsonl has one line per episode.
* Plots (plots/episode_<index>.png): per joint, the observed state, the executed action, every predicted chunk
  from meta/eval_predictions/ (recorded by lerobot_eval.py, or rebuilt by eval_predictions_offline.py), and a
  marker for each server query; the title gives the action horizon and the episode outcome.
* Card: a marked "Evaluation run" section (replaced in place on re-runs) with the exact commands, every
  parameter value, code and package versions (from meta/eval_runs.jsonl), what --card adds (checkpoint,
  training config, policy server command, notes), per-episode results and the plots.

--card JSON (all keys optional): summary, result_notes, notes (list), policy (dict) or policy_path (a
pretrained_model/ dir; its train_config.json fills the policy table), server_command, server_params (dict),
and for datasets recorded before eval_runs.jsonl existed: eval_command, eval_params, code, environment.
"""
import argparse
import json
from pathlib import Path

import numpy as np

START, END = "<!-- eval-run:start -->", "<!-- eval-run:end -->"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


# ---------------------------------------------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------------------------------------------
def validate(repo_id: str, root: Path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id, root=root, video_backend="pyav")
    meta = ds.meta
    print(f"{repo_id}: {meta.total_episodes} episodes, {meta.total_frames} frames, {meta.fps} fps, "
          f"cameras {meta.video_keys}, version {meta.info['codebase_version']}")
    eps = meta.episodes
    for e in sorted({0, meta.total_episodes - 1}):
        for i in (eps["dataset_from_index"][e], eps["dataset_to_index"][e] - 1):
            item = ds[int(i)]
            assert all(item[k].ndim == 3 for k in meta.video_keys), f"bad frame {i}"
    res = read_jsonl(root / "meta" / "eval_results.jsonl")
    assert len(res) == meta.total_episodes, f"eval_results.jsonl has {len(res)} lines, {meta.total_episodes} episodes"
    print(f"  frames decode; eval_results.jsonl: {sum(r['success'] is True for r in res)}/{len(res)} flagged success")
    return ds


# ---------------------------------------------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------------------------------------------
def episode_arrays(root: Path):
    import pandas as pd

    df = pd.concat(pd.read_parquet(f) for f in sorted((root / "data").glob("*/*.parquet")))
    out = {}
    for e, d in df.groupby("episode_index"):
        d = d.sort_values("frame_index")
        out[int(e)] = (np.stack(d["observation.state"].values), np.stack(d["action"].values))
    return out


def plot_episodes(root: Path, repo_id: str, out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fps = json.loads((root / "meta" / "info.json").read_text())["fps"]
    results = {r["episode_index"]: r for r in read_jsonl(root / "meta" / "eval_results.jsonl")}
    runs = {r["eval_run"]: r for r in read_jsonl(root / "meta" / "eval_runs.jsonl")}
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for e, (state, action) in episode_arrays(root).items():
        res = results.get(e, {})
        run = runs.get(res.get("eval_run"), {})
        pred_path = root / "meta" / "eval_predictions" / f"episode_{e:06d}.npz"
        pred = np.load(pred_path) if pred_path.exists() else None
        stride = int(pred["record_every_n_env_steps"]) if pred is not None else \
            run.get("resolved", {}).get("record_every_n_env_steps", 2)
        dt = run.get("resolved", {}).get("env_step_dt", 1.0 / (fps * stride))
        t = np.arange(len(state)) / fps

        fig, axes = plt.subplots(6, 1, figsize=(16, 17), sharex=True)
        if pred is not None:
            q, chunks = pred["query_env_step"], pred["chunks"]
            horizon = int(pred["action_horizon"])
            for j, ax in enumerate(axes):
                for k in range(len(q)):
                    tc = (q[k] + np.arange(chunks.shape[1])) * dt
                    ax.plot(tc, chunks[k, :, j], color="tab:green", lw=0.8, alpha=0.45,
                            label="predicted chunks" if k == 0 else None)
                    if horizon > 0:  # the part of this chunk that was executed
                        n = min(horizon, chunks.shape[1])
                        ax.plot(tc[:n], chunks[k, :n, j], color="tab:green", lw=2.0, alpha=0.9,
                                label="executed part of each chunk" if k == 0 else None)
                for k, qs in enumerate(q):
                    ax.axvline(qs * dt, color="0.55", lw=0.6, alpha=0.5, ls=":",
                               label="new prediction (server query)" if k == 0 else None)
            pred_desc = (f"{len(q)} queries, chunk {chunks.shape[1]} env steps ({chunks.shape[1] / stride:.0f} frames), "
                         f"executed {horizon} env steps ({horizon / stride:.0f} frames) per query; "
                         f"predictions: {str(pred['source'])}")
        else:
            horizon = res.get("action_horizon")
            pred_desc = "no predictions recorded"
        for j, ax in enumerate(axes):
            ax.plot(t, state[:, j], color="tab:blue", lw=1.3, label="observation.state")
            ax.plot(t, action[:, j], color="tab:red", lw=1.0, ls="--", label="action (executed)")
            # dataset units: arm joints map their range onto -100..100 (about 1 deg per unit, 1.6 for wrist_roll),
            # gripper 0..100
            ax.set_ylabel(JOINTS[j] + (" (0..100)" if j == 5 else " (-100..100)"))
            ax.grid(alpha=0.25)
        axes[-1].set_xlabel("time (s)")
        axes[0].legend(loc="upper right", fontsize=8, ncol=5)
        outcome = "SUCCESS" if res.get("success") else "no success"
        if "success" in res and res["success"] is None:  # a control trial: no named vial
            outcome = f"control trial, placed {res.get('placed') or 'nothing'}"
        fig.suptitle(f"{repo_id}  -  episode {e}: {outcome} after {res.get('duration_s', len(t) / fps)} s  -  "
                     f"action_horizon = {horizon} env steps\n{pred_desc}", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        p = out_dir / f"episode_{e:06d}.png"
        fig.savefig(p, dpi=70)
        plt.close(fig)
        paths.append(p)
    print(f"  {len(paths)} plots in {out_dir}")
    return paths


RACK_SIZE = 0.12  # m, square footprint (utils/vial_pick_place.py)
VIAL_LEN = 0.10  # m, drawn length of a lying vial


def plot_layouts(root: Path, repo_id: str, out_dir: Path) -> Path | None:
    """Top-down view of where the rack and vials started in every episode (from eval_results.jsonl "layout").

    Drawn as seen from behind the robot: +x (away from the robot) up, +y (the robot's left) to the left.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    res = [r for r in read_jsonl(root / "meta" / "eval_results.jsonl") if (r.get("layout") or {}).get("vials")]
    if not res:
        return None

    def P(x, y):  # env (x, y) -> plot (horizontal, vertical); the horizontal axis is inverted below
        return y, x

    caps = {"pink": "#d63384", "blue": "#1f52cf"}
    fig, ax = plt.subplots(figsize=(9, 9))
    for r in res:
        lay, e, ok = r["layout"], r["episode_index"], r["success"]
        edge = "tab:green" if ok else "0.35"
        if lay.get("rack"):
            cx, cy = lay["rack"]["xy"]
            a = np.radians(lay["rack"]["yaw_deg"])
            rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            corners = (rot @ (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]).T * RACK_SIZE / 2)).T + [cx, cy]
            ax.add_patch(Polygon([P(*c) for c in corners], closed=True, fill=False, ec=edge,
                                 lw=2.2 if ok else 1, alpha=0.8))
            ax.annotate(f"R{e}", P(cx, cy), fontsize=7, ha="center", va="center", color=edge)
        for v in lay["vials"]:
            x, y = v["xy"]
            col = caps.get(v.get("cap"), "0.4")
            if v["state"] == "lying":
                d = np.array([np.cos(np.radians(v["yaw_deg"])), np.sin(np.radians(v["yaw_deg"]))]) * VIAL_LEN / 2
                (u0, w0), (u1, w1) = P(x - d[0], y - d[1]), P(x + d[0], y + d[1])
                ax.plot([u0, u1], [w0, w1], color=col, lw=3, alpha=0.7, solid_capstyle="round")
                ax.plot(u1, w1, "o", color=col, ms=4)  # cap end
            else:
                hollow = v["state"] == "in_rack"
                ax.plot(*P(x, y), "s" if hollow else "o", color=col, ms=7, mfc="none" if hollow else col)
            ax.annotate(str(e), P(x, y), fontsize=6, xytext=(3, 3), textcoords="offset points", color="0.2")
    base = next((r["layout"]["robot_base"] for r in res if r["layout"].get("robot_base")), None)
    if base:
        ax.plot(*P(*base["xy"]), marker="^", color="k", ms=12)
        ax.annotate("robot base", P(*base["xy"]), xytext=(8, -4), textcoords="offset points")
    ax.set_aspect("equal")
    ax.invert_xaxis()  # +y (the robot's left) to the left
    ax.set_xlabel("y (m): robot's left <-")
    ax.set_ylabel("x (m): away from the robot ->")
    ax.grid(alpha=0.3)
    ax.set_title(f"{repo_id}: start layout of {len(res)} episodes, seen from behind the robot\n"
                 "rack = square, R<episode> (green: successful episode); lying vial = bar, dot at the cap\n"
                 "standing vial = dot; already in rack = hollow square; colour = cap; small numbers = episode",
                 fontsize=9)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "layout.png"
    fig.tight_layout()
    fig.savefig(p, dpi=80)
    plt.close(fig)
    return p


# ---------------------------------------------------------------------------------------------------------------
# card
# ---------------------------------------------------------------------------------------------------------------
def table(rows: dict) -> str:
    out = ["| Parameter | Value |", "|---|---|"]
    for k, v in rows.items():
        v = "*(not set)*" if v is None or v == "" else "`" + (json.dumps(v) if isinstance(v, (dict, list)) else str(v)) + "`"
        out.append(f"| `{k}` | {v} |")
    return "\n".join(out)


def policy_from_checkpoint(path: Path) -> dict:
    cfg = json.loads((path / "train_config.json").read_text())
    p, ds = cfg["policy"], cfg["dataset"]
    keys = ["type", "chunk_size", "n_action_steps", "temporal_ensemble_coeff", "use_vae", "kl_weight",
            "optimizer_lr", "vision_backbone"]
    return {"training job": cfg.get("job_name"), "training steps (total)": cfg.get("steps"),
            "batch_size": cfg.get("batch_size"), "training seed": cfg.get("seed"),
            "training dataset": f"{ds['repo_id']} (eval_split={ds.get('eval_split', 0.0)})",
            "MLflow / W&B run id": (cfg.get("wandb") or {}).get("run_id"), **{k: p.get(k) for k in keys}}


def layout_table(res: list[dict]) -> list[str]:
    rows = [r for r in res if (r.get("layout") or {}).get("vials")]
    if not rows:
        return []
    names = sorted({v["name"] for r in rows for v in r["layout"]["vials"]})
    out = ["| Episode | Success | Rack centre x, y (m) / yaw | " + " | ".join(names) + " |",
           "|---|---|---|" + "---|" * len(names)]
    for r in rows:
        lay = r["layout"]
        rack = lay.get("rack")
        rc = f"{rack['xy'][0]:.3f}, {rack['xy'][1]:.3f} / {rack['yaw_deg']:.0f}°" if rack else ""
        vials = {v["name"]: v for v in lay["vials"]}
        cells = []
        for n in names:
            v = vials.get(n)
            cells.append("" if v is None else f"{v['xy'][0]:.3f}, {v['xy'][1]:.3f} · {v['state']}"
                         + (f" ({v['yaw_deg']:.0f}°)" if v["state"] == "lying" else "") + f" · {v.get('cap')}")
        out.append(f"| {r['episode_index']} | {r['success']} | {rc} | " + " | ".join(cells) + " |")
    return out


CLOSED_LOOP_SPLITS = {"test": "test", "val": "validation"}


def _sky(r: dict) -> str:
    """The episode's dome light (HDRI, exposure, colour temperature) from its recorded start state."""
    lights = (r.get("start") or {}).get("lights") or {}
    sky = next((v for v in lights.values() if v.get("texture")), None)
    if sky is None:
        return ""
    ev, k = sky.get("exposure"), sky.get("color_temperature")
    return " · ".join([sky["texture"], *([f"{ev:+.2f} EV"] if ev is not None else []),
                       *([f"{k:.0f} K"] if k is not None else [])])


def test_results(res: list[dict]) -> list[str]:
    """Card section for a --test_plan / --scenes eval: named / any vial rates, overall, by vials on the table and by
    task, and one row per episode."""
    test = [r for r in res if r.get("split") in CLOSED_LOOP_SPLITS]
    if not test:
        return []
    split = CLOSED_LOOP_SPLITS[test[0]["split"]]
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # source/, for the package's pure-Python modules
    from sim_to_real_so101.utils.eval_stats import PHASES, phase_pmf, rate

    def rates(rows):  # named-vial success counts only trials that name a vial (controls may not)
        n, any_ = len(rows), sum(r["success_any"] for r in rows)
        with_target = [r for r in rows if r["success"] is not None]
        nt, named = len(with_target), sum(r["success"] for r in with_target)
        named_txt = f"{named}/{nt} ({100 * named / nt:.0f}%)" if nt else "–"
        return f"{named_txt} | {any_}/{n} ({100 * any_ / n:.0f}%)"

    out = [f"### {split.capitalize()} results", "",
           f"Closed-loop eval of the dataset config's {split} scenes (`--test_plan` or `--scenes`): each episode is its "
           f"own scene from the config's {split} seed range, with 3, 2 or 1 vials on the table (the others start "
           "standing in the rack) "
           "and an instruction from the config's task rows, in the training data's shares. **Named vial**: the vial "
           "the instruction names was placed: seated cap-up in a slot with the gripper clear of it for 1 s. **Any vial**: some "
           "vial that started on the table did. Vials that started in the rack never count.", "",
           "| Episodes | Named vial | Any vial |", "|---|---|---|", f"| all {len(test)} | {rates(test)} |", ""]
    named = [r for r in test if r["success"] is not None]
    if named:
        w = rate(sum(r["success"] for r in named), len(named))
        out += [f"Named vial: {w['k']}/{w['n']}, 95% Wilson interval {100 * w['wilson_low']:.1f}–"
                f"{100 * w['wilson_high']:.1f}%, standard error {100 * w['se']:.1f} points. To compare checkpoints "
                "evaluated on the same manifest, pair their episodes with `eval_compare.py`.", ""]
    out += ["| Vials on the table | Episodes | Named vial | Any vial |", "|---|---|---|---|"]
    for c in sorted({r["vials_on_table"] for r in test}, reverse=True):
        rows = [r for r in test if r["vials_on_table"] == c]
        out.append(f"| {c} | {len(rows)} | {rates(rows)} |")
    out += ["", "| Instruction | Episodes | Named vial | Any vial |", "|---|---|---|---|"]
    for ins in sorted({r["instruction"] for r in test}):
        rows = [r for r in test if r["instruction"] == ins]
        out.append(f"| {ins} | {len(rows)} | {rates(rows)} |")
    failed = [r for r in named if not r["success"] and r.get("phase")]
    if failed:
        pmf = phase_pmf(failed)
        out += ["", f"**Failures by the deepest phase the named vial reached** ({len(failed)} failed episodes): "
                "`not_lifted` never lifted 3 cm; `lifted` lifted, never over the rack; `over_rack` held over the "
                "rack, never in a slot; `in_slot` centre below the rack's top, never seated; `seated` seated at some "
                "step (cap-down, still held, or let go but not for 1 s), never placed.", "",
                "| Deepest phase | Episodes | Share |", "|---|---|---|"]
        out += [f"| {ph} | {pmf[ph]['k']} | {100 * pmf[ph]['share']:.0f}% |" for ph in PHASES if ph != "placed"]
    out += ["", "| Episode | Scene seed | Vials on the table | Instruction | Target (cap, side) | Sky | First lifted | "
            "Placed | Phase | Named | Any |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {r['episode_index']} | {r['scene_seed']} | {r['vials_on_table']} | \"{r.get('instruction')}\" | "
            + (f"{r['target']} ({r.get('target_cap')}, {r.get('target_side')})" if r.get("target") else "–")
            + f" | {_sky(r)} | {r.get('first_lifted') or ''} | {r.get('placed') or ''} | {r.get('phase') or ''} "
            f"| {'–' if r['success'] is None else r['success']} | {r['success_any']} |" for r in test]
    return out + [""] + language_results(res)


def language_results(res: list[dict]) -> list[str]:
    """Card section of a language-grounding eval (lerobot_eval.py --scenes <--language manifest>)."""
    if not any(r.get("language") for r in res):
        return []
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # source/, for the package's pure-Python modules
    from sim_to_real_so101.utils.language_metrics import card_section, summarize

    return card_section(summarize(res))


def render_card(repo_id: str, root: Path, spec: dict, plots: list[Path], layout_plot: Path | None = None) -> str:
    res = read_jsonl(root / "meta" / "eval_results.jsonl")
    runs = read_jsonl(root / "meta" / "eval_runs.jsonl")
    tp_path = root / "meta" / "eval_throughput.json"  # lerobot_eval.py --scenes: envs, wall time and rates per run
    throughput = json.loads(tp_path.read_text()) if tp_path.exists() else {}
    n_ok = sum(r["success"] is True for r in res)
    s = [START, "## Evaluation run", ""]
    s += [spec.get("summary", "Policy evaluation recorded with `lerobot_eval.py`: every episode, success or not."), ""]
    closed = [r["split"] for r in res if r.get("split") in CLOSED_LOOP_SPLITS]
    if closed:
        n_any = sum(r.get("success_any", False) for r in res)
        split = CLOSED_LOOP_SPLITS[closed[0]]
        n_named = sum(r.get("success") is not None for r in res)  # control trials without a target don't count
        s += [f"**Result: the named vial in the rack in {n_ok}/{n_named} {split} episodes that name one; any vial "
              f"in {n_any}/{len(res)}** (see {split.capitalize()} results"
              + (" and Language grounding" if any(r.get("language") for r in res) else "") + ").", ""]
    else:
        s += [f"**Result: {n_ok}/{len(res)} episodes flagged successful** by the env's success termination.", ""]
    if spec.get("result_notes"):
        s += [spec["result_notes"], ""]
    seeds = sorted({r["seed"] for r in res if r.get("seed") is not None} | {r["args"]["seed"] for r in runs if "seed" in r.get("args", {})})
    plans = [r["test_plan"] for r in runs if r.get("test_plan")]
    if plans:
        p = plans[0]
        s += [f"**Test scenes: scene seeds from {p['first_scene_seed']}**, the test range of `{p['dataset']}` "
              f"(config `{p['config']}`, never used for demos); each episode's seed is in its row below. Quotas: "
              f"{p['row_quota']}, by vials on the table {p['count_quota']}.", ""]
    manifests = [r["scenes"] for r in runs if r.get("scenes")]
    for m in {m["sha256"]: m for m in manifests}.values():
        s += [f"**Scenes: manifest `{m['file']}`** (sha256 `{m['sha256']}`, in `meta/eval_scenes/`): {m['episodes']} "
              f"{CLOSED_LOOP_SPLITS.get(m['split'], m['split'])} episodes from scene seed {m['first_scene_seed']} of "
              f"`{m['dataset']}`, written {m['created_utc']} at code version `{m.get('code_version')}`. Every episode "
              "was reset from its seed and its start (rack and vial poses, lights, cameras, colours, joints) checked "
              "against the manifest before the policy ran; evals with the same manifest hash start from the same "
              "scenes." + "".join(f" Run `{r['eval_run']}` played every episode {r['args']['repeats']} times "
                                  "(`--repeats`)." for r in runs if r.get("scenes", {}).get("sha256") == m["sha256"]
                                  and r.get("args", {}).get("repeats", 1) > 1), ""]
        drift = [d for r in runs if r.get("scenes", {}).get("sha256") == m["sha256"] for d in r["scenes"].get("drift", [])]
        if drift:
            s += ["Changed since the manifest was written (the start states still matched): "
                  + "; ".join(sorted(set(drift))) + ".", ""]
    if seeds and not plans and not manifests:
        s += [f"**Isaac Lab env seed: {', '.join(map(str, seeds))}** (`--seed`: sets `env_cfg.seed` and seeds Python, "
              "NumPy and Torch before the env is created; the episodes are consecutive resets of that seeded env, "
              "so domain randomization and the start layouts below follow from it).", ""]
    policy = spec.get("policy") or (policy_from_checkpoint(Path(spec["policy_path"])) if spec.get("policy_path") else None)
    if policy:
        s += ["### Policy", "", table(policy), ""]
    if spec.get("server_command"):
        s += ["### Policy server", "", "```bash", spec["server_command"], "```", ""]
        if spec.get("server_params"):
            s += [table(spec["server_params"]), ""]
    for run in runs:  # recorded by lerobot_eval.py
        s += [f"### Eval run `{run['eval_run']}` (started {run['started_at']}, first episode {run['first_episode_index']})", "",
              "Command, as recorded:", "", "```bash", run["command"], "```", "",
              "Resolved at run time:", "", table(run["resolved"]), ""]
        tp = throughput.get(run["eval_run"])
        if tp:
            s += [f"Throughput: {tp['episodes']} episodes on {tp['num_envs']} env(s) in {tp['wall_s'] / 60:.1f} min of "
                  f"wall time, **{tp['episodes_per_hour']:.0f} episodes/h**, {tp['env_steps_per_s']:.1f} env-steps/s "
                  f"(the sim waited {tp['paused_for_writer_s']:.0f} s for the video writer; GPU `{tp.get('gpu')}`).",
                  ""]
        s += [f"Code version: `{run.get('code_version') or 'unknown'}`; GPU: `{run.get('gpu')}`; "
              f"versions: `{json.dumps(run.get('versions'))}`", "",
              "<details><summary>All argument values</summary>", "", table(run["args"]), "", "</details>", ""]
    if not runs:  # older datasets: documented by hand in the spec
        for title, key in [("Code", "code"), ("Environment", "environment")]:
            if spec.get(key):
                s += [f"### {title}", "", table(spec[key]), ""]
        if spec.get("eval_command"):
            s += ["### Eval client (Isaac Lab)", "", "```bash", spec["eval_command"], "```", ""]
        if spec.get("eval_params"):
            s += ["All parameter values, including defaults that were not passed:", "", table(spec["eval_params"]), ""]
    s += test_results(res)
    s += ["### Per-episode results", "",
          "| Episode | Success | Terminated | Truncated | Env steps | Duration (s) | Action horizon | Run |",
          "|---|---|---|---|---|---|---|---|"]
    s += [f"| {r['episode_index']} | {r['success']} | {r['terminated']} | {r['truncated']} | {r['env_steps']} | "
          f"{r['duration_s']} | {r.get('action_horizon')} | {r.get('eval_run', '')} |" for r in res]
    s += ["", "Per-episode metadata is in [meta/eval_results.jsonl](meta/eval_results.jsonl); run parameters in "
          "`meta/eval_runs.jsonl`; every predicted chunk in `meta/eval_predictions/`."]
    lt = layout_table(res)
    if lt or layout_plot:
        s += ["", "### Scene layouts (start of each episode)", "",
              "Recorded at the first policy query (env step 10, after the vials settle). Env frame, metres: +x away "
              "from the robot over the table, +y the robot's left. Vial cells: centre x, y · state "
              "(lying with its heading) · cap colour. A vial `in_rack` at the start can trigger a false success.", ""]
        if layout_plot:
            s += [f"![start layouts](https://huggingface.co/datasets/{repo_id}/resolve/main/plots/{layout_plot.name})", ""]
        s += lt
    elif res:
        s += ["", "### Scene layouts", "", "Not recorded for this dataset (recorded by `lerobot_eval.py` since the "
              "`layout` field was added to `eval_results.jsonl`)."]
    if spec.get("notes"):
        s += ["", "### Notes", ""] + [f"- {x}" for x in spec["notes"]]
    if plots:
        s += ["", "### Trajectories", "",
              "Per joint: observed state (blue), executed action (red, dashed), every predicted chunk (thin green), "
              "the executed part of each chunk (thick green), and a dotted line at each new prediction.", ""]
        s += [f"![episode {p.stem}](https://huggingface.co/datasets/{repo_id}/resolve/main/plots/{p.name})" for p in plots]
    s += [END]
    return "\n".join(s)


def update_card(repo_id: str, section: str):
    from huggingface_hub import HfApi, hf_hub_download

    card = Path(hf_hub_download(repo_id, "README.md", repo_type="dataset", force_download=True)).read_text()
    if START in card:
        card = card[: card.index(START)] + section + card[card.index(END) + len(END):]
    elif "## Dataset Structure" in card:
        card = card.replace("## Dataset Structure", section + "\n\n## Dataset Structure", 1)
    else:
        card += "\n\n" + section
    HfApi().upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo_id,
                        repo_type="dataset", commit_message="Card: evaluation run parameters, commands, results, plots")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path, help="Local eval dataset (the --repo_root of lerobot_eval.py)")
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--card", type=Path, default=None, help="JSON with what the dataset can't know (see above)")
    ap.add_argument("--private", action="store_true", help="Create the HF repo as private")
    ap.add_argument("--tags", nargs="*", default=["eval", "so101", "isaac-lab", "sim"])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--push", action="store_true", help="Push the dataset (with plots), then update the card")
    mode.add_argument("--card-only", action="store_true", help="Upload only plots/ and the card section")
    args = ap.parse_args()

    spec = json.loads(args.card.read_text()) if args.card else {}
    ds = validate(args.repo_id, args.root)
    plots = plot_episodes(args.root, args.repo_id, args.root / "plots")
    layout_plot = plot_layouts(args.root, args.repo_id, args.root / "plots")
    section = render_card(args.repo_id, args.root, spec, plots, layout_plot)
    if args.push:
        ds.push_to_hub(private=args.private, tags=args.tags)  # uploads everything except images/, incl. plots/
        update_card(args.repo_id, section)
    elif args.card_only:
        from huggingface_hub import HfApi

        HfApi().upload_folder(folder_path=str(args.root / "plots"), path_in_repo="plots", repo_id=args.repo_id,
                              repo_type="dataset", commit_message="Trajectory plots")
        pred_dir = args.root / "meta" / "eval_predictions"
        if pred_dir.exists():
            HfApi().upload_folder(folder_path=str(pred_dir), path_in_repo="meta/eval_predictions",
                                  repo_id=args.repo_id, repo_type="dataset", commit_message="Predicted chunks")
        update_card(args.repo_id, section)
    else:
        print(section)
        return
    print(f"done: https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
