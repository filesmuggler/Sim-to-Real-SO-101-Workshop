# SPDX-License-Identifier: Apache-2.0
"""Balanced dataset generation for the vials-to-rack tasks: the task matrix, the run config and the planner.

A run config (YAML, see ``configs/datagen/``) lists every task the generator can produce, one row per instruction.
Enabled rows are plain YAML lines; disabled rows are commented out (the web page ticks and unticks them by
commenting the line). The generator turns the enabled rows into exact episode quotas, per split:

- ``vials_on_table`` gives the share of episodes by the number of vials off the rack when the episode starts.
- A row is feasible only for some vial counts: "the vial" (``only``) only for 1, "the third vial from the left"
  only for 3, the others for 2 and 3. Rows that share a count split its episodes by their ``weight``.
- Validation gets ``validation_fraction`` of each row's training quota, so that LeRobot's ``--dataset.eval_split``
  (the last ``ceil(n x split)`` episodes of each task) holds out exactly the validation episodes once they are
  appended to the training set.

:class:`Planner` is the IK controller's ``target_fn``: before each pick it looks at the scene, lists what each
vial can be called (``InstructionLabeler.all_references``), and chooses the row and vial that the quotas need
most, or ends the scene when the scene can't serve any open quota. Episodes count once saved.
"""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field

import yaml

from .vial_instructions import InstructionLabeler, put_task, reference_text, reorient_task

CAP_COLORS = ("blue", "red", "pink")
CONTAINER_MOUNTS = ("datasets", "outputs")  # repo folders the sim container mounts: the only places it can write to


def output_root_problem(output_root: str) -> str | None:
    """Why the sim container can't write datasets to this folder (relative to the repo), or None."""
    from pathlib import PurePosixPath

    p = PurePosixPath(str(output_root))
    if p.is_absolute() or ".." in p.parts or not p.parts or p.parts[0] not in CONTAINER_MOUNTS:
        return (f"output_root {output_root!r} is not reachable from the sim container: it can only write to the "
                f"repo's {' or '.join(CONTAINER_MOUNTS)} folders or a subfolder (e.g. datasets/act_v1); anything "
                f"else would stay inside the container. To write to another disk, make datasets/ a link to it (the "
                f"web page then accepts that disk's path), or copy the dataset after the run.")
    return None


SEED_OFFSETS = {"train": 0, "val": 1_000_000, "test": 2_000_000}


# ---------------------------------------------------------------------------------------------- the task matrix
def task_matrix() -> list[dict]:
    """Every task row the generator knows, in config order. ``supported`` is False for rows it can't produce yet."""
    rows = []

    def add(rid, ref, vials, text, verb="put", supported=True, note=None):
        rows.append({"id": rid, "instruction": (put_task if verb == "put" else reorient_task)(text), "ref": ref,
                     "vials_on_table": vials, "supported": supported and verb == "put", "group": ref["ref_type"],
                     "verb": verb, "note": note})

    for verb in ("put", "reorient"):
        p = "put" if verb == "put" else "reorient"
        note = None if verb == "put" else "needs reorient-only episodes (#27)"
        for cap in CAP_COLORS:
            add(f"{p}_color_{cap}", {"ref_type": "color", "cap": cap}, [2, 3],
                reference_text("color", cap=cap), verb, note=note)
        for side in ("left", "right"):
            for k in range(3):
                add(f"{p}_ord{k + 1}_{side}", {"ref_type": "ordinal", "side": side, "k": k}, [3] if k == 2 else [2, 3],
                    reference_text("ordinal", k=k, side=side), verb, note=note)
        add(f"{p}_nearest", {"ref_type": "nearest"}, [2, 3], reference_text("nearest"), verb, note=note)
        add(f"{p}_reorient", {"ref_type": "reorient"}, [2, 3], reference_text("reorient"), verb,
            supported=False, note="not a row in the first collection (SIM2R-68)")
        add(f"{p}_generic", {"ref_type": "generic"}, [2, 3], reference_text("generic"), verb,
            supported=False, note="baseline without a named vial")
        if verb == "put":
            add("put_only", {"ref_type": "only"}, [1], reference_text("only"), verb,
                note="the only vial on the table: every 1-vial episode")
    return rows


MATRIX = {r["id"]: r for r in task_matrix()}
_ROW_RE = re.compile(r"^(\s*)(#\s*)?(-\s*\{\s*id:\s*([A-Za-z0-9_]+)\b.*)$")


def row_line(row: dict, indent: str = "  ") -> str:
    """One task row as the single YAML line the config uses (the page comments it out to disable it)."""
    return f'{indent}- {{id: {row["id"]}, instruction: "{row["instruction"]}"}}'


GROUP_TITLES = {
    "color": "by cap colour (only when that colour is unique among the vials off the rack)",
    "ordinal": "by position, from the robot's point of view",
    "nearest": "by distance (at least 3 cm closer to the robot than any other vial)",
    "reorient": "the one vial that needs a regrasp",
    "generic": "no vial named (baseline for comparison)",
    "only": "the only vial on the table (every 1-vial episode)",
}

CONFIG_HEADER = """# Dataset generation run (SIM2R-68). Written by scripts/datagen_page.py or by hand.
# Run it inside the sim container:
#   python -m sim_to_real_so101.scripts.generate_dataset --config <this file>
"""

SETTINGS_ORDER = [
    ("run_name", "dataset folder name under output_root"),
    ("repo_id", "training dataset on the Hub (training episodes + a copy of the validation episodes)"),
    ("val_repo_id", "validation episodes alone"),
    ("upload_to_hf", "push both datasets when generation and checks finish"),
    ("private", None),
    ("seed", "scene seed = seed + seed_offsets[split] + scene number"),
    ("task_env", None),
    ("episodes", "training episodes"),
    ("validation_fraction", "validation episodes = episodes x this, per task"),
    ("seed_offsets", "train / validation / test scene seed ranges; test is only for the final closed-loop eval"),
    ("max_picks_per_scene", "consecutive picks in one scene, arm home between them"),
    ("vials_on_table", "share of episodes by vials off the rack when the episode starts"),
    ("cap_colors", "drawn per vial, duplicates allowed"),
    ("generic_prob", "every instruction names its vial"),
    ("label_mode", "one instruction per episode, regrasp included"),
    ("recovery_demo_fraction", "deliberate miss and retry (needs #30); natural retries are always kept"),
    ("balance_over", "secondary balance within each task"),
    ("num_envs", "parallel envs in the sim"),
    ("output_root", "where the datasets are written (inside the container's repo folder)"),
    ("max_scenes_factor", "stop a split after this many scenes per quota episode"),
]


def _yaml_value(v) -> str:
    return yaml.safe_dump(v, default_flow_style=True, width=1000).strip().removesuffix("...").strip()


def render_config(values: dict, enabled: set[str]) -> str:
    """A full config file: the settings, then every row of the task matrix (the ones not enabled commented out)."""
    lines = [CONFIG_HEADER]
    for key, comment in SETTINGS_ORDER:
        if key not in values:
            continue
        line = f"{key}: {_yaml_value(values[key])}"
        lines.append(f"{line:<60} # {comment}" if comment else line)
    lines += ["", "# Every task the generator can produce. Ticked in the web page = uncommented here.",
              "# Rows that can serve the same vial counts split those episodes equally; add `weight:` to change a share.",
              "tasks:"]
    group = None
    for row in task_matrix():
        title = GROUP_TITLES[row["group"]]
        head = f"{row['verb'].capitalize()}, {title}"
        if head != group:
            group = head
            lines.append(f"  # --- {head}" + ("" if row["supported"] else f"  [not available yet: {row['note']}]"))
        line = row_line(row)
        lines.append(line if row["id"] in enabled and row["supported"] else line.replace("  - ", "  # - ", 1))
    return "\n".join(lines) + "\n"


def set_settings(text: str, values: dict) -> str:
    """Rewrite top-level settings in a config's text (adding missing ones before ``tasks:``), keeping every
    other line, its comments and the task rows."""
    out, done = [], set()
    for line in text.splitlines():
        key = line.split(":", 1)[0].strip() if ":" in line and not line.startswith((" ", "#", "-")) else None
        if key == "tasks":
            for k, v in values.items():
                if k not in done:
                    out.append(f"{k}: {_yaml_value(v)}")
                    done.add(k)
        if key in values and key not in done:
            comment = line[line.index(" #"):].strip() if " #" in line else ""
            new = f"{key}: {_yaml_value(values[key])}"
            line = f"{new:<60} {comment}".rstrip() if comment else new
            done.add(key)
        out.append(line)
    return "\n".join(out) + "\n"


def toggle_rows(text: str, enabled: set[str]) -> str:
    """Comment out the task rows not in ``enabled`` and uncomment the ones in it; every other line is kept."""
    out = []
    for line in text.splitlines():
        m = _ROW_RE.match(line)
        if m:
            indent, _, body, rid = m.groups()
            line = f"{indent}{body}" if rid in enabled else f"{indent}# {body}"
        out.append(line)
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


def rows_in_text(text: str) -> dict[str, bool]:
    """Task row ids in a config's text, and whether each is enabled (not commented out)."""
    out = {}
    for line in text.splitlines():
        m = _ROW_RE.match(line)
        if m:
            out[m.group(4)] = m.group(2) is None
    return out


# ------------------------------------------------------------------------------------------------ the run config
@dataclass
class RunConfig:
    run_name: str
    repo_id: str
    tasks: list[dict]
    val_repo_id: str | None = None
    upload_to_hf: bool = False
    private: bool = False
    seed: int = 2026
    task_env: str = "Lerobot-So101-Teleop-Vials-To-Rack-NoWalls-DR"
    episodes: int = 600
    validation_fraction: float = 0.1
    seed_offsets: dict = field(default_factory=lambda: dict(SEED_OFFSETS))
    max_picks_per_scene: int = 3
    vials_on_table: dict = field(default_factory=lambda: {3: 1 / 3, 2: 1 / 3, 1: 1 / 3})
    cap_colors: list = field(default_factory=lambda: list(CAP_COLORS))
    generic_prob: float = 0.0
    label_mode: str = "single"
    recovery_demo_fraction: float = 0.0
    balance_over: list = field(default_factory=lambda: ["target_cap", "target_side", "vials_on_table"])
    num_envs: int = 8
    output_root: str = "datasets"
    max_scenes_factor: float = 3.0  # stop a split after this many scenes per quota episode (unfillable rows)

    @classmethod
    def load(cls, path) -> "RunConfig":
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        raw["vials_on_table"] = {int(k): float(v) for k, v in (raw.get("vials_on_table") or {3: 1, 2: 1, 1: 1}).items()}
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"{path}: unknown keys {unknown}")
        cfg = cls(**raw)
        cfg.val_repo_id = cfg.val_repo_id or f"{cfg.repo_id}_val"
        cfg.validate()
        return cfg

    def validate(self):
        problem = output_root_problem(self.output_root)
        if problem:
            raise ValueError(problem)
        if self.recovery_demo_fraction:
            raise ValueError("recovery_demo_fraction > 0 needs the recovery-demo controller (#30)")
        if self.label_mode != "single":
            raise ValueError("label_mode must be single (one instruction per episode, regrasp included)")
        if set(self.cap_colors) - set(CAP_COLORS):
            raise ValueError(f"cap_colors must be among {CAP_COLORS}")
        offsets = self.seed_offsets
        if offsets.get("test") in (offsets.get("train"), offsets.get("val")):
            raise ValueError("the test seed range must differ from the train and validation ranges")
        ids = [t["id"] for t in self.tasks]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate task ids")
        for t in self.tasks:
            row = MATRIX.get(t["id"])
            if row is None:
                raise ValueError(f"unknown task id {t['id']!r} (see datagen.task_matrix())")
            if not row["supported"]:
                raise ValueError(f"task {t['id']!r} can't be generated yet: {row['note']}")
            if t.get("instruction", row["instruction"]) != row["instruction"]:
                raise ValueError(f"task {t['id']!r}: instruction must be {row['instruction']!r}")
        for n in self.vials_on_table:
            if not any(n in MATRIX[t["id"]]["vials_on_table"] for t in self.tasks):
                raise ValueError(f"no enabled task fits {n} vial(s) on the table (e.g. put_only for 1)")

    def split_seed_offset(self, split: str) -> int:
        return self.seed + self.seed_offsets[split]

    @property
    def val_episodes(self) -> int:
        return round(self.episodes * self.validation_fraction)


def episodes_for_total(total: int, validation_fraction: float) -> int:
    """The training episode count whose training + validation episodes come to ``total``, or nearest to it.

    Among counts that hit ``total``, one where training is a whole multiple of validation is preferred: then
    every task's validation share is exact (see :func:`quotas`).
    """
    guess = round(total / (1 + validation_fraction))

    def score(e):
        v = round(e * validation_fraction)
        return abs(e + v - total), not (v > 0 and e % v == 0), abs(e - guess)

    return min(range(max(1, guess - 10), guess + 11), key=score)


# ------------------------------------------------------------------------------------------------------ quotas
def _largest_remainder(total: int, weights: dict) -> dict:
    s = sum(weights.values())
    if total == 0 or s <= 0:
        return {k: 0 for k in weights}
    raw = {k: total * w / s for k, w in weights.items()}
    out = {k: math.floor(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[: total - sum(out.values())]:
        out[k] += 1
    return out


def draw_quotas(cfg: RunConfig, total: int) -> dict:
    """``total`` episodes split by vials on the table and task row: {"rows": {id: n}, "counts": {vials: n}}.

    ``counts``: episodes by vials on the table, from ``vials_on_table``. Rows are grouped by the vial counts they
    can serve (``put_only``: 1; the others: 2 and 3, the third-from rows only 3); each group splits the episodes of
    its counts by the rows' ``weight``. The planner then steers which count each row's episodes come from.
    """
    counts = _largest_remainder(total, cfg.vials_on_table)
    groups = {}  # frozenset of counts a row serves -> {row: weight}
    for t in cfg.tasks:
        serves = frozenset(MATRIX[t["id"]]["vials_on_table"]) & set(counts)
        groups.setdefault(serves, {})[t["id"]] = float(t.get("weight", 1.0))
    # merge groups that overlap (e.g. {2, 3} and {3}): they share the episodes of their counts
    merged = []
    for serves, rows in groups.items():
        for m in merged:
            if m[0] & serves:
                m[0] |= serves
                m[1].update(rows)
                break
        else:
            merged.append([set(serves), dict(rows)])
    rows = {}
    for serves, w in merged:
        rows.update(_largest_remainder(sum(counts[c] for c in serves), w))
    for c, n in counts.items():  # rows that can only serve count c must fit in it
        only_c = sum(rows[t["id"]] for t in cfg.tasks if set(MATRIX[t["id"]]["vials_on_table"]) & set(counts) == {c})
        if only_c > n:
            raise ValueError(f"rows that need {c} vial(s) on the table want {only_c} episodes, but only {n} have {c}")
    return {"rows": rows, "counts": counts}


def quotas(cfg: RunConfig) -> dict:
    """Exact episode counts per split: {"val"|"train": {"rows": {id: n}, "counts": {vials: n}}, ...}.

    Each split is drawn with :func:`draw_quotas`. Validation quotas come first, from ``val_episodes``; training is
    ``episodes / val_episodes`` times each, so every task's validation share is exactly ``validation_fraction``
    (with an integer ratio; otherwise training is drawn the same way from ``episodes`` and the per-task split is
    approximate).
    """
    def draw(total):
        return draw_quotas(cfg, total)

    out = {"val": draw(cfg.val_episodes)}
    ratio = cfg.episodes / cfg.val_episodes if cfg.val_episodes else None
    exact = ratio is not None and abs(ratio - round(ratio)) < 1e-9
    if exact:
        k = round(ratio)
        out["train"] = {"rows": {r: n * k for r, n in out["val"]["rows"].items()},
                        "counts": {c: n * k for c, n in out["val"]["counts"].items()}}
    else:
        out["train"] = draw(cfg.episodes)
    out["exact_eval_split"] = exact
    out["eval_split"] = cfg.val_episodes / (cfg.episodes + cfg.val_episodes) if cfg.val_episodes else 0.0
    return out


# ----------------------------------------------------------------------------------------------------- planner
class Planner:
    """``target_fn`` for VialPickPlaceController that fills the quotas of one split.

    Counts: ``done`` (saved episodes) and ``inflight`` (chosen, not yet saved or dropped). The recorder reports
    each episode's end through :meth:`on_episode_end`.
    """

    def __init__(self, cfg: RunConfig, split: str, labeler: InstructionLabeler | None = None, quota: dict | None = None):
        self.cfg, self.split = cfg, split
        q = quota if quota is not None else quotas(cfg)[split]
        self.row_quota = dict(q["rows"])
        self.count_quota = {int(c): n for c, n in q["counts"].items()}
        self.labeler = labeler or InstructionLabeler(instructions="scene", generic_prob=0.0)
        self.done = {r: 0 for r in self.row_quota}
        self.inflight = {r: 0 for r in self.row_quota}
        self.count_done = {c: 0 for c in self.count_quota}
        self.count_inflight = {c: 0 for c in self.count_quota}
        self.balance = {}  # (row, "cap"|"side", value) -> saved episodes
        self.pending = {}  # (env id, vial) -> (row, count, cap, side): chosen, episode not yet saved or dropped
        self.ended_scenes = 0  # scenes ended because they couldn't serve an open quota
        self.waits = 0  # times an env waited for other envs' episodes to finish
        self.transits = 0  # unrecorded picks that took a scene down to a vial count that still needs episodes
        self.mismatch = 0  # saved episodes whose instruction differs from their row's (must stay 0)

    @property
    def total(self) -> int:
        return sum(self.row_quota.values())

    def need_row(self, r):
        return self.row_quota[r] - self.done[r] - self.inflight[r]

    def need_count(self, c):
        return self.count_quota.get(c, 0) - self.count_done.get(c, 0) - self.count_inflight.get(c, 0)

    @property
    def finished(self) -> bool:
        return all(self.done[r] >= self.row_quota[r] for r in self.row_quota)

    def _matches(self, row, refs, vial) -> bool:
        ref = row["ref"]
        rt = ref["ref_type"]
        if rt == "ordinal":
            return refs.get(f"ordinal_{ref['side']}") == reference_text("ordinal", k=ref["k"], side=ref["side"])
        if rt == "color":
            return refs.get("color") == reference_text("color", cap=ref["cap"])
        return rt in refs

    def __call__(self, ctrl, candidates):
        # a choice that never became an episode (skipped before its first attempt, e.g. no reachable slot): release
        # it. A placed vial's choice stays: the controller asks for the next vial in the same step as it reports
        # the success, before the recorder has seen it.
        for env, vial in [k for k in self.pending if k[0] == ctrl.env_id]:
            if vial in ctrl.skipped and not ctrl.attempts.get(vial):
                self.on_episode_end(env, vial, saved=False)
        snap = ctrl.scene_snapshot(None)
        c = len(snap["vials"])
        choice = self._choose(ctrl, candidates, snap, c) if self.need_count(c) > 0 else None
        if choice is not None:
            return choice
        # nothing to record at this count: if fewer vials still need episodes, move a vial into the rack without
        # recording it (a transit pick, home to home like any other), so the next episode starts from that table
        picks_left = self.cfg.max_picks_per_scene - len(ctrl.placed)
        if any(self.need_count(k) > 0 for k in range(1, c)) and picks_left > 1:
            easy = [v["name"] for v in snap["vials"] if v["name"] in candidates and not v.get("regrasp")]
            self.transits += 1
            return (easy or list(candidates))[0], {"record": False, "transit": True, "split": self.split}
        # what's left at this count or fewer is in flight in other envs: wait here, holding still, in case one of
        # them fails (instead of ending scene after scene); a scene that can't serve an open need ends
        if not any(self.need_count(k) > 0 for k in range(1, c + 1)) and any(self.count_inflight.values()):
            self.waits += 1
            return "wait"
        self.ended_scenes += 1
        return None

    def _choose(self, ctrl, candidates, snap, c):
        """The row and vial the quotas need most at this vial count, or None."""
        refs = self.labeler.all_references(snap)
        by_name = {v["name"]: v for v in snap["vials"]}
        options = []  # (urgency, tiebreak, row id, vial)
        rng = random.Random(f"{ctrl.scene_seed}/{len(ctrl.placed)}/plan")
        for rid in self.row_quota:
            row = MATRIX[rid]
            if c not in row["vials_on_table"] or self.need_row(rid) <= 0:
                continue
            vials = [n for n in candidates if self._matches(row, refs.get(n, {}), n)]
            if not vials:
                continue
            # how much of the row is left, against the vial counts where it can still be served
            room = sum(max(self.need_count(k), 0) for k in row["vials_on_table"])
            urgency = self.need_row(rid) / max(room, 1)

            def secondary(n):  # least represented cap and side within the row first
                v = by_name[n]
                side = "left" if (v.get("robot_bearing") or 0.0) > 0 else "right"
                return (self.balance.get((rid, "cap", v.get("cap")), 0) + self.balance.get((rid, "side", side), 0),
                        rng.random())

            options.append((urgency, rng.random(), rid, min(vials, key=secondary)))
        if not options:
            return None
        _, _, rid, vial = max(options)
        v = by_name[vial]
        side = "left" if (v.get("robot_bearing") or 0.0) > 0 else "right"
        self.inflight[rid] += 1
        self.count_inflight[c] = self.count_inflight.get(c, 0) + 1
        self.pending[(ctrl.env_id, vial)] = (rid, c, v.get("cap"), side)
        ref = MATRIX[rid]["ref"]
        request = {"task_id": rid, "ref_type": ref["ref_type"], "split": self.split, "vials_on_table": c,
                   "target_cap": v.get("cap"), "target_side": side}
        if ref["ref_type"] == "ordinal":
            request["side"] = ref["side"]
        return vial, request

    def release_env(self, env_id: int):
        """A new scene starts in this env: whatever was chosen in its last scene and not saved is not coming."""
        for env, vial in [k for k in self.pending if k[0] == env_id]:
            self.on_episode_end(env, vial, saved=False)

    def on_episode_end(self, env_id: int, vial: str, saved: bool, instruction: str | None = None):
        p = self.pending.pop((env_id, vial), None)
        if p is None:
            return
        rid, c, cap, side = p
        self.inflight[rid] -= 1
        self.count_inflight[c] -= 1
        if saved:
            self.done[rid] += 1
            self.count_done[c] = self.count_done.get(c, 0) + 1
            self.balance[(rid, "cap", cap)] = self.balance.get((rid, "cap", cap), 0) + 1
            self.balance[(rid, "side", side)] = self.balance.get((rid, "side", side), 0) + 1
            if instruction is not None and instruction != MATRIX[rid]["instruction"]:
                self.mismatch += 1

    def resume(self, rows: list[dict]) -> int:
        """Count the episodes an earlier, interrupted recording of this split already saved. Returns how many."""
        for r in rows:
            req = r.get("request") or {}
            rid, c = req.get("task_id"), req.get("vials_on_table")
            if req.get("split") != self.split or rid not in self.row_quota:
                raise ValueError(f"episode {r.get('episode_index')} of the dataset doesn't belong to this plan "
                                 f"(split {req.get('split')!r}, task {rid!r}); is it the right folder?")
            self.done[rid] += 1
            self.count_done[c] = self.count_done.get(c, 0) + 1
            for k, v in (("cap", req.get("target_cap")), ("side", req.get("target_side"))):
                self.balance[(rid, k, v)] = self.balance.get((rid, k, v), 0) + 1
        return len(rows)

    def report(self) -> dict:
        return {
            "split": self.split,
            "rows": {r: {"quota": self.row_quota[r], "saved": self.done[r]} for r in self.row_quota},
            "vials_on_table": {str(c): {"quota": self.count_quota[c], "saved": self.count_done.get(c, 0)}
                               for c in self.count_quota},
            "balance": {f"{r}/{k}/{v}": n for (r, k, v), n in sorted(self.balance.items(), key=str)},
            "scenes_ended_without_a_fitting_task": self.ended_scenes,
            "transit_picks": self.transits,
            "waits": self.waits,
            "instruction_mismatches": self.mismatch,
            "finished": self.finished,
        }

    def progress(self) -> str:
        return (f"{sum(self.done.values())}/{self.total} saved; by vials on the table "
                + ", ".join(f"{c}: {self.count_done.get(c, 0)}/{n}" for c, n in sorted(self.count_quota.items())))


class TestPlan(Planner):
    """The closed-loop test episodes of a run config, in the training data's shares: vial counts from
    ``vials_on_table`` and task rows as the generator would split ``episodes`` of them (:func:`draw_quotas`).

    Scenes come from the config's test seed range (``seed + seed_offsets["test"] + i``), or with ``split="val"`` its
    validation range (for choosing a checkpoint, never the test range), one episode per scene, in
    one env. :meth:`next_count` says how many vials the next scene should have on the table (the eval starts it
    with the other vials standing in the rack, see ``mdp.reset_vials_rack_random_layout``); :meth:`choose` picks
    the episode's task row and target vial from the scene, like the generator. A scene that can't serve the count
    or any open row (e.g. no unambiguous nearest vial) is skipped and the next seed is tried.

    ``first_scene`` starts at scene number ``first_scene`` of the range instead of 0, e.g. past the scenes the
    validation demos were recorded from, so closed-loop scenes are new layouts.
    """

    def __init__(self, cfg: RunConfig, episodes: int, labeler: InstructionLabeler | None = None, split: str = "test",
                 first_scene: int = 0):
        if split not in ("val", "test"):
            raise ValueError(f"closed-loop episodes come from the val or test range, not {split!r}")
        if not 0 <= first_scene < 1_000_000:  # a split's seed range is 1,000,000 scenes (see check_seeds)
            raise ValueError(f"first_scene must be in 0..999999, not {first_scene}")
        super().__init__(cfg, split, labeler, quota=draw_quotas(cfg, episodes))
        self.first_scene = first_scene
        self.first_seed = cfg.split_seed_offset(split) + first_scene
        self.skipped: list[dict] = []  # {"scene_seed", "vials_on_table", "why"}

    def next_count(self) -> int | None:
        """Vials on the table for the next scene: the count with the most episodes still open (None: all done)."""
        open_ = {c: self.need_count(c) for c in self.count_quota if self.need_count(c) > 0}
        return max(open_, key=lambda c: (open_[c], c)) if open_ else None

    def choose(self, ctrl, count: int) -> tuple[str, dict] | str:
        """(target vial, request) for the scene ``ctrl`` sees, or the reason it can't serve an episode.

        ``ctrl`` is a VialPickPlaceController used as a sensor (scene snapshot), reset with the scene's seed."""
        snap = ctrl.scene_snapshot(None)
        if len(snap["vials"]) != count:
            return f"{len(snap['vials'])} vials off the rack, wanted {count}"
        candidates = [v["name"] for v in snap["vials"] if v["state"] == "lying"]
        if len(candidates) != count:
            return f"only {len(candidates)} of the {count} vials off the rack lie on the table"
        choice = self._choose(ctrl, candidates, snap, count)
        return choice if choice is not None else "no open task row fits this scene"

    def report(self) -> dict:
        return {**super().report(), "first_seed": self.first_seed, "skipped_scenes": self.skipped}


def recorded_so_far(root) -> tuple[list[dict], list]:
    """What an interrupted recording left in ``root``: its episodes' label rows, and files no episode uses.

    The recorder finalizes the dataset after every episode and then appends the episode's line to
    ``meta/scene_labels.jsonl``, so after a crash the episodes in ``meta/episodes`` and the label lines must agree.
    A crash between the two leaves the last episode without a label line: that episode is dropped.
    A crash while an episode was being saved can leave its data or video file without an episode: those are
    returned as unused (the next episode would otherwise be written into them).
    """
    import glob
    import json
    from pathlib import Path

    import pyarrow.parquet as pq

    root = Path(root)
    labels = root / "meta" / "scene_labels.jsonl"
    rows = [json.loads(line) for line in open(labels) if line.strip()] if labels.exists() else []
    tables = [pq.read_table(f) for f in sorted(glob.glob(str(root / "meta" / "episodes" / "*" / "*.parquet")))]
    episodes = [r for t in tables for r in t.to_pylist()]
    n = json.load(open(root / "meta" / "info.json"))["total_episodes"] if (root / "meta" / "info.json").exists() else 0
    if (len(episodes) == n == len(rows) + 1 and n > 1
            and sorted(r["episode_index"] for r in rows) == list(range(n - 1))):
        # the crash came after the last episode was saved but before its label line was written: drop that episode
        _drop_last_episode(root, episodes)
        return recorded_so_far(root)
    if not (len(episodes) == n == len(rows)) or sorted(r["episode_index"] for r in rows) != list(range(n)):
        raise ValueError(f"{root}: {n} episodes in meta/info.json, {len(episodes)} in meta/episodes, {len(rows)} "
                         f"label lines in meta/scene_labels.jsonl; they must agree to resume. Move the folder away "
                         f"and record the split again.")
    used = {f for e in episodes for f in _episode_files(root, e)}
    files = [Path(f) for f in glob.glob(str(root / "data" / "*" / "*.parquet"))
             + glob.glob(str(root / "videos" / "*" / "*" / "*.mp4"))]
    return rows, sorted(f for f in files if f not in used)


def _episode_files(root, e) -> list:
    """The data, video and meta/episodes files an episode row points to."""
    from pathlib import Path

    root = Path(root)
    files = [root / "data" / f"chunk-{e['data/chunk_index']:03d}" / f"file-{e['data/file_index']:03d}.parquet",
             root / "meta" / "episodes" / f"chunk-{e['meta/episodes/chunk_index']:03d}"
             / f"file-{e['meta/episodes/file_index']:03d}.parquet"]
    for k in e:
        if k.startswith("videos/") and k.endswith("/file_index"):
            key = k[len("videos/"):-len("/file_index")]
            files.append(root / "videos" / key / f"chunk-{e[f'videos/{key}/chunk_index']:03d}" / f"file-{e[k]:03d}.mp4")
    return files


def _drop_last_episode(root, episodes: list[dict]) -> None:
    """Remove the last saved episode: its files, its share of meta/info.json, and meta/stats.json recomputed.

    Only for an episode that has its files to itself (the recorder writes one data, video and meta/episodes file per
    episode); otherwise it raises. The stats are re-aggregated from the other episodes' per-episode stats, which is
    what LeRobot's running aggregate gives too.
    """
    import json
    from pathlib import Path

    import numpy as np
    from lerobot.datasets.compute_stats import aggregate_stats
    from lerobot.datasets.utils import unflatten_dict, write_info, write_stats

    root = Path(root)
    last = max(episodes, key=lambda e: e["episode_index"])
    rest = [e for e in episodes if e is not last]
    mine = _episode_files(root, last)
    shared = set(mine) & {f for e in rest for f in _episode_files(root, e)}
    if shared:
        raise ValueError(f"{root}: episode {last['episode_index']} has no label line but shares {sorted(shared)} with "
                         f"other episodes, so it can't be dropped. Move the folder away and record the split again.")
    print(f"[PLAN] episode {last['episode_index']} was saved but its label line wasn't (the sim crashed in between): "
          f"dropping it", flush=True)
    stats = aggregate_stats([
        {feat: {s: np.array(v) for s, v in d.items()}
         for feat, d in unflatten_dict({k[len("stats/"):]: v for k, v in e.items() if k.startswith("stats/")}).items()}
        for e in rest])
    info = json.load(open(root / "meta" / "info.json"))
    info["total_episodes"] -= 1
    info["total_frames"] -= int(last["length"])
    info["splits"] = {"train": f"0:{info['total_episodes']}"}
    write_stats(stats, root)
    write_info(info, root)
    for f in mine:
        f.unlink(missing_ok=True)
