# SPDX-License-Identifier: Apache-2.0
"""Metrics of the language-grounding protocol from an eval's ``meta/eval_results.jsonl`` (pure Python, for host
tools: scripts/language_summary.py and the card of scripts/eval_push.py).

An episode is one trial (see utils/language_trials.py): its line has ``language`` (kind, control, trial, positions,
named position, repeat), ``target``, ``first_lifted`` and ``placed``. The **picked** vial is the first vial lifted
off the table (the policy's choice, also when it then fails to place it).

| Metric | Definition |
|---|---|
| Target accuracy | named trials where the picked vial is the named one; chance = mean of 1 / vials on the table |
| Named success | named trials where the named vial ended up in the rack |
| Task success | trials where any vial that started on the table ended up in the rack |
| Instruction sensitivity | (scene, reference type, repeat) groups whose trials name different vials and pick at least two: share where the picked vial changes. 0 = always the same vial. Its chance level is what a policy picking at random would score (a group of m picks among n vials changes with probability 1 - n^(1-m)) |
| Mirror rate | ordinal trials naming the left or right vial, with a pick: share where the mirrored vial was picked |

**Intervals (95%).** The independent unit is the scene: a scene's trials share one layout, so they aren't
independent attempts. Every rate gets an interval by how many of its outcomes a scene contributes:

- at most one per scene (each control, "nearest", instruction sensitivity per reference type, with one repeat):
  the Wilson score interval, as for one-episode-per-scene evals (utils/eval_stats.py);
- several per scene (target accuracy overall and per in-turn reference type, mirror rate, task success): a scene
  bootstrap. Whole scenes are drawn with replacement :data:`BOOTSTRAP_DRAWS` times; the rate of each draw is its
  successes over its outcomes, and the interval is the 2.5th to 97.5th percentile. At 0% or 100% every draw gives
  the same rate, so the interval falls back to Wilson over the scenes (all of a scene's outcomes are then equal).

**Conclusion rule** (SIM2R-24): the policy uses the instruction if the lower end of the target-accuracy interval is
above chance. If the interval includes chance, the named vial is picked no more often than at random; instruction
sensitivity then says whether the policy takes the same vial whatever the instruction (near 0) or a varying one (near
its chance level).
"""
from __future__ import annotations

from collections import Counter, defaultdict

from .eval_stats import wilson

POSITION_ORDER = ("left", "middle", "right")
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 0  # the same results give the same interval


def _rate(outcomes: list[tuple]) -> dict:
    """Rate of (scene, outcome) pairs with its 95% interval (see the module docstring)."""
    n = len(outcomes)
    k = sum(bool(o) for _, o in outcomes)
    out = {"n": n, "k": k, "rate": (k / n) if n else None, "low": None, "high": None, "interval": None,
           "scenes": len({s for s, _ in outcomes})}
    if not n:
        return out
    by_scene = defaultdict(lambda: [0, 0])
    for s, o in outcomes:
        by_scene[s][0] += bool(o)
        by_scene[s][1] += 1
    if max(v[1] for v in by_scene.values()) == 1:
        out["low"], out["high"] = wilson(k, n)
        out["interval"] = "wilson"
    elif k in (0, n):
        out["low"], out["high"] = wilson(sum(v[0] > 0 for v in by_scene.values()), len(by_scene))
        out["interval"] = "wilson_scenes"
    else:
        out["low"], out["high"] = _scene_bootstrap(list(by_scene.values()))
        out["interval"] = "bootstrap"
    return out


def _scene_bootstrap(per_scene: list[list[int]], draws: int = BOOTSTRAP_DRAWS) -> tuple[float, float]:
    """2.5th and 97.5th percentiles of sum(k) / sum(n) over draws of whole scenes with replacement."""
    import numpy as np

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    kn = np.asarray(per_scene, dtype=np.int64)
    idx = rng.integers(0, len(kn), size=(draws, len(kn)))
    rates = kn[idx, 0].sum(axis=1) / kn[idx, 1].sum(axis=1)
    lo, hi = np.percentile(rates, [2.5, 97.5])
    return float(lo), float(hi)


def _fmt(r: dict) -> str:
    if not r["n"]:
        return "–"
    ci = "" if r.get("low") is None else f", {100 * r['low']:.0f}–{100 * r['high']:.0f}%"
    return f"{r['k']}/{r['n']} ({100 * r['rate']:.0f}%{ci})"


def language_rows(res: list[dict]) -> list[dict]:
    return [r for r in res if r.get("language")]


def summarize(res: list[dict]) -> dict:
    rows = language_rows(res)
    named = [r for r in rows if r["language"]["kind"] == "named"]
    controls = [r for r in rows if r["language"]["kind"] == "control"]

    def picked(r):
        return r.get("first_lifted")

    def pos(r, vial):
        return (r["language"].get("positions") or {}).get(vial) if vial else None

    out = {"trials": len(rows), "named_trials": len(named), "control_trials": len(controls),
           "scenes": len({r["scene_seed"] for r in rows}),
           "repeats": max((r["language"].get("repeat", 0) for r in rows), default=-1) + 1}

    def by_scene(rr, fn):
        return [(r["scene_seed"], fn(r)) for r in rr]

    def hit(r):
        return picked(r) == r["target"]

    def named_ok(r):
        return r.get("placed") == r["target"]

    out["target_accuracy"] = _rate(by_scene(named, hit))
    out["chance"] = (sum(1 / len(r["language"]["positions"]) for r in named) / len(named)) if named else None
    out["named_success"] = _rate(by_scene(named, named_ok))
    out["task_success"] = _rate(by_scene(named, lambda r: r.get("placed") is not None))
    out["no_pick"] = _rate(by_scene(named, lambda r: picked(r) is None))

    groups = defaultdict(list)
    for r in named:
        groups[(r["scene_seed"], r["ref_type"], r["language"].get("repeat", 0))].append(r)
    sens = []  # (scene, reference type, changed) per usable group
    for (scene, rt, _), g in groups.items():
        with_pick = [r for r in g if picked(r) is not None]
        if len({r["target"] for r in with_pick}) < 2:
            continue  # a single named vial (nearest), or fewer than two trials with a pick
        n_vials = len(with_pick[0]["language"]["positions"])
        sens.append((scene, rt, len({picked(r) for r in with_pick}) > 1, 1 - n_vials ** (1 - len(with_pick))))
    out["instruction_sensitivity"] = _rate([(s, c) for s, _, c, _ in sens])
    out["sensitivity_chance"] = (sum(p for *_, p in sens) / len(sens)) if sens else None
    out["sensitivity_groups_without_two_picks"] = sum(
        1 for g in groups.values() if len({r["target"] for r in g}) >= 2) - len(sens)

    by_type = {}
    for rt in sorted({r["ref_type"] for r in named}):
        rr = [r for r in named if r["ref_type"] == rt]
        by_type[rt] = {"target_accuracy": _rate(by_scene(rr, hit)),
                       "named_success": _rate(by_scene(rr, named_ok)),
                       "instruction_sensitivity": _rate([(s, c) for s, t, c, _ in sens if t == rt])}
    out["by_ref_type"] = by_type

    mirror = [r for r in named if (r["ref_type"] or "").startswith("ordinal") and picked(r) is not None
              and r["language"]["named_position"] in ("left", "right")]
    out["mirror_rate"] = _rate(by_scene(mirror, lambda r: pos(r, picked(r)) == {"left": "right", "right": "left"}[
        r["language"]["named_position"]]))

    confusion = defaultdict(Counter)
    for r in named:
        confusion[r["language"]["named_position"]][pos(r, picked(r)) or "none"] += 1
    out["confusion"] = {k: dict(v) for k, v in confusion.items()}

    ctl = {}
    for c in sorted({r["language"]["control"] for r in controls}):
        rr = [r for r in controls if r["language"]["control"] == c]
        d = {"trials": len(rr),
             "picked_any": _rate(by_scene(rr, lambda r: picked(r) is not None)),
             "placed_any": _rate(by_scene(rr, lambda r: r.get("placed") is not None)),
             "picked_position": dict(Counter(pos(r, picked(r)) or "none" for r in rr)),
             "instructions": sorted({r["instruction"] for r in rr})}
        if any(r.get("target") for r in rr):
            d["target_accuracy"] = _rate(by_scene(rr, hit))
        ctl[c] = d
    out["controls"] = ctl
    out["verdict"] = verdict(out)
    return out


def verdict(s: dict) -> str | None:
    """The conclusion rule's first step (see the module docstring); None without named trials."""
    ta, chance = s["target_accuracy"], s["chance"]
    if not ta["n"] or chance is None:
        return None
    if ta["low"] > chance:
        return "uses the instruction (target accuracy above chance)"
    if ta["high"] < chance:
        return "below chance (the named vial is picked less often than at random)"
    return "not shown: the target-accuracy interval includes chance (see instruction sensitivity)"


def card_section(s: dict) -> list[str]:
    """Markdown for the eval card (and for scripts/language_summary.py)."""
    if not s["trials"]:
        return []
    out = ["### Language grounding", "",
           f"Protocol \"same scene, different instructions\": {s['scenes']} scenes, {s['named_trials']} named and "
           f"{s['control_trials']} control trials, {s['repeats']} repeat(s) each. Every trial of a scene starts from "
           "the same frozen state. **Picked** = the first vial lifted off the table. Chance target accuracy is "
           f"{100 * s['chance']:.0f}% (1 / vials on the table)." if s["chance"] is not None else "", "",
           "Each value is successes/outcomes (rate, 95% interval). Intervals count scenes, not trials: Wilson where "
           "a scene gives at most one outcome, a scene bootstrap (whole scenes resampled "
           f"{BOOTSTRAP_DRAWS:,} times) where it gives several.", ""]
    if s.get("verdict"):
        out += [f"**Conclusion rule:** {s['verdict']}.", ""]
    out += ["| Metric | Value |", "|---|---|",
            f"| Target accuracy (picked = named) | {_fmt(s['target_accuracy'])} |",
            f"| Named vial in the rack | {_fmt(s['named_success'])} |",
            f"| Task success (any vial in the rack) | {_fmt(s['task_success'])} |",
            f"| No vial picked | {_fmt(s['no_pick'])} |",
            f"| Instruction sensitivity (picked vial changes with the named one) | "
            f"{_fmt(s['instruction_sensitivity'])}"
            + (f"; a random picker: {100 * s['sensitivity_chance']:.0f}%" if s.get("sensitivity_chance") else "")
            + " |",
            f"| Mirror rate (ordinal: picked the mirrored vial) | {_fmt(s['mirror_rate'])} |", ""]
    if s["sensitivity_groups_without_two_picks"]:
        out += [f"{s['sensitivity_groups_without_two_picks']} scene/reference groups had fewer than two picks and "
                "don't count towards instruction sensitivity.", ""]
    out += ["| Reference type | Trials | Target accuracy | Named vial in the rack | Instruction sensitivity |",
            "|---|---|---|---|---|"]
    for rt, d in s["by_ref_type"].items():
        out.append(f"| {rt} | {d['target_accuracy']['n']} | {_fmt(d['target_accuracy'])} | {_fmt(d['named_success'])} "
                   f"| {_fmt(d['instruction_sensitivity'])} |")
    cols = [p for p in POSITION_ORDER if any(p in v for v in s["confusion"].values())] + ["none"]
    out += ["", "Confusion by position, from the robot's point of view (rows: named, columns: picked):", "",
            "| Named \\ Picked | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for p in POSITION_ORDER:
        if p in s["confusion"]:
            out.append(f"| {p} | " + " | ".join(str(s["confusion"][p].get(c, 0)) for c in cols) + " |")
    if s["controls"]:
        out += ["", "| Control | Instruction(s) | Trials | Picked a vial | Placed a vial | Picked position | "
                "Target accuracy |", "|---|---|---|---|---|---|---|"]
        for c, d in s["controls"].items():
            ins = "; ".join(f"\"{i}\"" for i in d["instructions"][:3]) + (" …" if len(d["instructions"]) > 3 else "")
            posn = ", ".join(f"{k} {v}" for k, v in sorted(d["picked_position"].items()))
            out.append(f"| {c} | {ins} | {d['trials']} | {_fmt(d['picked_any'])} | {_fmt(d['placed_any'])} | {posn} | "
                       f"{_fmt(d['target_accuracy']) if 'target_accuracy' in d else '–'} |")
    return out + [""]
