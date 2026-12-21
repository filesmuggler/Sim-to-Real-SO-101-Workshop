# SPDX-License-Identifier: Apache-2.0
"""Document a dataset from generate_dataset.py in its HF card, and push it with its validation dataset.

Runs on the host, with LeRobot, huggingface_hub and matplotlib (the HF token stays on the host):

    python source/sim_to_real_so101/scripts/datagen_push.py --root datasets/<run> [--push]

``--root`` is the training dataset (training episodes + the validation copy); its validation dataset is
``<root>_val``. Draws ``plots/layouts.png`` (where the rack and vials started, robot frame) and
``plots/tasks.png`` (episodes per task and vial count) into both, writes the card section to
``<root>/meta/datagen_card.md`` (and the validation one), and with ``--push`` pushes both datasets and puts the
section in each card. Refuses to push if ``meta/datagen_checks.json`` has a failed check.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

START, END = "<!-- datagen:start -->", "<!-- datagen:end -->"
CAP_RGB = {"blue": "#1f52d0", "pink": "#d01f77", "red": "#d01f1f", None: "#888888"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()] if path.exists() else []


def plot_layouts(rows: list[dict], out: Path, title: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    for ax, split in zip(axes, ("train", "val")):
        sel = [r for r in rows if r.get("split", "train") == split and r.get("pick_index") == 0]
        for r in sel:  # one point per scene: its first episode's start layout
            lay = r.get("layout_start") or {}
            rack = lay.get("rack")
            if rack:
                ax.scatter(-rack["xy"][1], rack["xy"][0], marker="s", s=28, c="#e8c000", edgecolors="none", alpha=0.5)
            for v in lay.get("vials", []):
                m = "^" if v.get("state") == "in_rack" else "o"
                ax.scatter(-v["xy"][1], v["xy"][0], marker=m, s=12, c=CAP_RGB.get(v.get("cap"), "#888"), alpha=0.6)
        ax.scatter([0], [0], marker="*", s=160, c="k")
        ax.set_title(f"{split}: {len(sel)} scenes")
        ax.set_xlabel("robot's left  <-  y (m)  ->  robot's right   (seen from behind the robot)")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("x ahead of the base yaw axis (m)")
    fig.suptitle(f"{title}: start layouts (rack = yellow squares, vials by cap colour, triangles = in the rack)")
    fig.tight_layout()
    path = out / "layouts.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_tasks(rows: list[dict], out: Path, title: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks = sorted({r["instruction"] for r in rows})
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(tasks) + 1.5))
    for k, split in enumerate(("train", "val")):
        counts = [sum(r["instruction"] == t and r.get("split", "train") == split for r in rows) for t in tasks]
        ax.barh([i + 0.4 * k for i in range(len(tasks))], counts, height=0.4, label=split)
    ax.set_yticks([i + 0.2 for i in range(len(tasks))], tasks, fontsize=8)
    ax.set_xlabel("episodes")
    ax.legend()
    ax.set_title(f"{title}: episodes per instruction")
    fig.tight_layout()
    path = out / "tasks.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _table(header, rows) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def scene_start_table(rows: list[dict]) -> list[str]:
    """Episodes by vials on the table / in the rack at their start, per split, and how the rack vials got there:
    placed by an earlier pick in the same scene (``pick_index`` of them) or spawned standing in a slot at reset."""
    combos, splits, spawned_ks = {}, [], set()
    for r in rows:
        states = [v["state"] for v in r["layout_start"]["vials"]]
        rack = states.count("in_rack")
        d = combos.setdefault((len(states) - rack, rack), {})
        sp = r.get("split") or (r.get("request") or {}).get("split")
        if sp not in splits:
            splits.append(sp)
        d[sp] = d.get(sp, 0) + 1
        if rack:
            k = rack - int(r.get("pick_index") or 0)  # rack vials that were spawned there
            spawned_ks.add(k)
            d[("spawned", k)] = d.get(("spawned", k), 0) + 1
    names = {"train": "train", "val": "validation"}
    ks = sorted(spawned_ks)
    how = {0: "Rack vials all placed by earlier picks", 1: "One spawned in the rack at reset",
           2: "Two spawned in the rack at reset"}
    header = ["On the table", "In the rack"] + [names.get(sp, sp) for sp in splits] + [how.get(k, f"{k} spawned") for k in ks]
    body = [[table, rack] + [d.get(sp, 0) for sp in splits] + [d.get(("spawned", k), 0) if rack else "–" for k in ks]
            for (table, rack), d in sorted(combos.items(), reverse=True)]
    return _table(header, body)


def render_card(root: Path, which: str) -> str:
    meta = root / "meta"
    split = json.load(open(meta / "datagen_split.json"))
    rows = read_jsonl(meta / "scene_labels.jsonl")
    if which == "validation":
        rows = [{**r, "split": "val"} for r in rows]
    checks = json.load(open(meta / "datagen_checks.json")) if (meta / "datagen_checks.json").exists() else None
    runs = read_jsonl(meta / "recording_runs.jsonl")
    cfg_text = (meta / "datagen_config.yaml").read_text()
    other = split["val_repo_id"] if which == "training" else split["training_repo_id"]
    out = [START, "## How this dataset was generated", ""]
    if which == "training":
        out += [f"Scripted IK demonstrations of the SO-101 vials-to-rack task in Isaac Lab, generated by "
                f"`scripts/generate_dataset.py` from the run config below. This repo holds the "
                f"{split['train_episodes']} training episodes followed by a copy of the {split['val_episodes']} "
                f"validation episodes of [{other}](https://huggingface.co/datasets/{other}), so that LeRobot's "
                f"`--dataset.eval_split={split['eval_split']:.6f}` holds out exactly those, per task.", ""]
    else:
        out += [f"The validation episodes of [{other}](https://huggingface.co/datasets/{other}), alone: "
                f"{split['val_episodes']} episodes from their own scene seeds. The training repo ends with a copy "
                f"of them.", ""]
    out += ["- Every episode starts and ends at the arm's home pose; several vials can be picked from one scene, "
            "one episode each, with the arm home in between.",
            "- Every instruction names the one vial to move (cap colour, position from the robot's left or right, "
            "nearest the robot); with one vial on the table it is \"Put the vial in the rack\".",
            "- Natural retries are kept: an episode can contain a missed grasp, the recovery home and the retry "
            "(`attempts` in the metadata).", ""]
    rng = split["seed_ranges"]
    out += ["### Splits and seeds", ""] + _table(
        ["Split", "Scene seeds", "Episodes", "Where"],
        [["train", f"{rng['train'][0]}..", split["train_episodes"], split["training_repo_id"]],
         ["validation", f"{rng['val'][0]}..", split["val_episodes"], f"{split['val_repo_id']} (and copied to the "
                                                                     f"end of the training repo)"],
         ["test", f"{rng['test'][0]}..", 0, "reserved for the final closed-loop sim eval; no demos"]]) + [""]
    tasks = sorted({r["instruction"] for r in rows})
    out += ["### Episodes per instruction", ""] + _table(
        ["Instruction", "train", "validation"],
        [[t, sum(r["instruction"] == t and r.get("split") == "train" for r in rows),
          sum(r["instruction"] == t and r.get("split") == "val" for r in rows)] for t in tasks]) + [""]
    counts = sorted({(r.get("request") or {}).get("vials_on_table") for r in rows}, key=str)
    out += ["By vials on the table when the episode starts: " + ", ".join(
        f"{c}: {sum((r.get('request') or {}).get('vials_on_table') == c for r in rows)}" for c in counts), ""]
    out += ["### Vials on the table and in the rack", "",
            "Every scene has all 3 vials. The ones not on the table stand in the rack when the episode starts: "
            "placed there by an earlier pick in the same scene (with the arm home in between), or spawned standing "
            "in a slot when the scene was reset (the domain-randomized reset does that in about 1 scene in 3). "
            "From `layout_start` and `pick_index` in `meta/scene_labels.jsonl`; episodes per row.", ""] + scene_start_table(rows) + [""]

    retried = sum((r.get("attempts") or 1) > 1 for r in rows)
    out += [f"Episodes with a retry: {retried} of {len(rows)} ({100 * retried / max(len(rows), 1):.0f}%).", ""]
    if checks:
        out += ["### Checks", ""] + _table(["Check", "Result", "Detail"], [
            [k, "PASS" if v["ok"] else "FAIL", v["detail"].replace("|", "/")] for k, v in checks["checks"].items()]) + [""]
    out += ["### Run config", "", "```yaml", cfg_text.strip(), "```", ""]
    out += ["### Commands", ""]
    for r in runs:
        out += [f"- {r.get('split', '')}: `{r['command']}` (code `{r.get('code_version')}`, "
                f"{(r.get('packages') or {}).get('lerobot')} LeRobot, {r.get('gpu')})"]
    out += ["", "### Plots", "", "![start layouts](plots/layouts.png)", "", "![episodes per task](plots/tasks.png)", "",
            "### Per-episode metadata", "",
            "`meta/scene_labels.jsonl`, one line per episode: `episode_index`, `vial`, `scene`, `env_id`, "
            "`scene_seed`, `pick_index`, `vials_off_rack`, `attempts`, `instruction`, `ref_type`, `side`, `request` "
            "(task row, split, target cap and side), `layout_start` and `layout_end` (rack and vials in the robot "
            "frame: origin on the base yaw axis, +x ahead, +y the robot's left, with distance and bearing), and "
            "`segments` (the scene snapshot the instruction was made from). `meta/recording_runs.jsonl`: the "
            "commands, arguments and code version of each recording; `meta/datagen_*`: config, split, report, "
            "checks.", END]
    return "\n".join(out)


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
                        repo_type="dataset", commit_message="Card: how this dataset was generated")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="The training dataset folder (<run>)")
    ap.add_argument("--val_root", type=Path, default=None, help="Default: <root>_val")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--repo_id", default=None, help="Push the training dataset here instead (e.g. a test run)")
    ap.add_argument("--val_repo_id", default=None, help="Default with --repo_id: <repo_id>_val")
    ap.add_argument("--card_only", action="store_true",
                    help="Update only the cards (README.md and meta/datagen_card.md) of both pushed datasets. The "
                         "folders need only meta/ (e.g. downloaded from the Hub); no data or plots are pushed")
    args = ap.parse_args()
    val_root = args.val_root or args.root.with_name(args.root.name + "_val")
    if args.repo_id:  # record the new names in both datasets, so the cards link to each other
        for root in (args.root, val_root):
            path = root / "meta" / "datagen_split.json"
            split = json.load(open(path))
            split.update(training_repo_id=args.repo_id, val_repo_id=args.val_repo_id or f"{args.repo_id}_val")
            json.dump(split, open(path, "w"), indent=1)
    checks = json.load(open(args.root / "meta" / "datagen_checks.json"))
    all_rows = read_jsonl(args.root / "meta" / "scene_labels.jsonl")
    title = args.root.name
    for which, root in (("training", args.root), ("validation", val_root)):
        plots = root / "plots"
        if not args.card_only:
            plots.mkdir(exist_ok=True)
            plot_layouts(all_rows, plots, title)
            plot_tasks(all_rows, plots, title)
        section = render_card(root, which)
        (root / "meta" / "datagen_card.md").write_text(section)
        print(f"[PUSH] {which}: card section in {root / 'meta' / 'datagen_card.md'}"
              + ("" if args.card_only else f", plots in {plots}"))
    if args.card_only:
        from huggingface_hub import HfApi

        for which, root in (("training", args.root), ("validation", val_root)):
            split = json.load(open(root / "meta" / "datagen_split.json"))
            repo_id = split["training_repo_id"] if which == "training" else split["val_repo_id"]
            update_card(repo_id, (root / "meta" / "datagen_card.md").read_text())
            HfApi().upload_file(path_or_fileobj=root / "meta" / "datagen_card.md", path_in_repo="meta/datagen_card.md",
                                repo_id=repo_id, repo_type="dataset", commit_message="meta: card section")
            print(f"[PUSH] {which}: card updated, https://huggingface.co/datasets/{repo_id}")
        return
    if args.push:
        if not checks["ok"]:
            raise SystemExit("[PUSH] refusing to push: meta/datagen_checks.json has failed checks")
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        for which, root in (("training", args.root), ("validation", val_root)):
            split = json.load(open(root / "meta" / "datagen_split.json"))
            repo_id = split["training_repo_id"] if which == "training" else split["val_repo_id"]
            ds = LeRobotDataset(repo_id, root=root)
            ds.push_to_hub(private=args.private, tags=["so101", "sim", "isaac-lab", "vials", split["run_name"]])
            update_card(repo_id, (root / "meta" / "datagen_card.md").read_text())
            print(f"[PUSH] {which}: https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    main()
