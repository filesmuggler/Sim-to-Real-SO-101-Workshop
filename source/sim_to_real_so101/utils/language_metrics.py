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
| Instruction sensitivity | (scene, reference type, repeat) groups whose trials name different vials and pick at least two: share where the picked vial changes. Near 0 = language ignored |
| Mirror rate | ordinal trials naming the left or right vial, with a pick: share where the mirrored vial was picked |
"""
from __future__ import annotations

from collections import Counter, defaultdict

POSITION_ORDER = ("left", "middle", "right")


def _rate(k: int, n: int) -> dict:
    return {"n": n, "k": k, "rate": (k / n) if n else None}


def _fmt(r: dict) -> str:
    return "–" if not r["n"] else f"{r['k']}/{r['n']} ({100 * r['rate']:.0f}%)"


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
    out["target_accuracy"] = _rate(sum(picked(r) == r["target"] for r in named), len(named))
    out["chance"] = (sum(1 / len(r["language"]["positions"]) for r in named) / len(named)) if named else None
    out["named_success"] = _rate(sum(r.get("placed") == r["target"] for r in named), len(named))
    out["task_success"] = _rate(sum(r.get("placed") is not None for r in named), len(named))
    out["no_pick"] = _rate(sum(picked(r) is None for r in named), len(named))

    by_type = {}
    for rt in sorted({r["ref_type"] for r in named}):
        rr = [r for r in named if r["ref_type"] == rt]
        by_type[rt] = {"target_accuracy": _rate(sum(picked(r) == r["target"] for r in rr), len(rr)),
                       "named_success": _rate(sum(r.get("placed") == r["target"] for r in rr), len(rr))}
    out["by_ref_type"] = by_type

    groups = defaultdict(list)
    for r in named:
        groups[(r["scene_seed"], r["ref_type"], r["language"].get("repeat", 0))].append(r)
    usable = changed = 0
    for g in groups.values():
        with_pick = [r for r in g if picked(r) is not None]
        if len({r["target"] for r in with_pick}) < 2:
            continue  # a single named vial (nearest), or fewer than two trials with a pick
        usable += 1
        changed += len({picked(r) for r in with_pick}) > 1
    out["instruction_sensitivity"] = _rate(changed, usable)
    out["sensitivity_groups_without_two_picks"] = sum(
        1 for g in groups.values() if len({r["target"] for r in g}) >= 2) - usable

    mirror = [r for r in named if (r["ref_type"] or "").startswith("ordinal") and picked(r) is not None
              and r["language"]["named_position"] in ("left", "right")]
    out["mirror_rate"] = _rate(sum(pos(r, picked(r)) == {"left": "right", "right": "left"}[
        r["language"]["named_position"]] for r in mirror), len(mirror))

    confusion = defaultdict(Counter)
    for r in named:
        confusion[r["language"]["named_position"]][pos(r, picked(r)) or "none"] += 1
    out["confusion"] = {k: dict(v) for k, v in confusion.items()}

    ctl = {}
    for c in sorted({r["language"]["control"] for r in controls}):
        rr = [r for r in controls if r["language"]["control"] == c]
        d = {"trials": len(rr),
             "picked_any": _rate(sum(picked(r) is not None for r in rr), len(rr)),
             "placed_any": _rate(sum(r.get("placed") is not None for r in rr), len(rr)),
             "picked_position": dict(Counter(pos(r, picked(r)) or "none" for r in rr)),
             "instructions": sorted({r["instruction"] for r in rr})}
        if any(r.get("target") for r in rr):
            d["target_accuracy"] = _rate(sum(picked(r) == r["target"] for r in rr), len(rr))
        ctl[c] = d
    out["controls"] = ctl
    return out


def card_section(s: dict) -> list[str]:
    """Markdown for the eval card (and for scripts/language_summary.py)."""
    if not s["trials"]:
        return []
    out = ["### Language grounding", "",
           f"Protocol \"same scene, different instructions\": {s['scenes']} scenes, {s['named_trials']} named and "
           f"{s['control_trials']} control trials, {s['repeats']} repeat(s) each. Every trial of a scene starts from "
           "the same frozen state. **Picked** = the first vial lifted off the table. Chance target accuracy is "
           f"{100 * s['chance']:.0f}% (1 / vials on the table)." if s["chance"] is not None else "", "",
           "| Metric | Value |", "|---|---|",
           f"| Target accuracy (picked = named) | {_fmt(s['target_accuracy'])} |",
           f"| Named vial in the rack | {_fmt(s['named_success'])} |",
           f"| Task success (any vial in the rack) | {_fmt(s['task_success'])} |",
           f"| No vial picked | {_fmt(s['no_pick'])} |",
           f"| Instruction sensitivity (picked vial changes with the named one) | {_fmt(s['instruction_sensitivity'])} |",
           f"| Mirror rate (ordinal: picked the mirrored vial) | {_fmt(s['mirror_rate'])} |", ""]
    if s["sensitivity_groups_without_two_picks"]:
        out += [f"{s['sensitivity_groups_without_two_picks']} scene/reference groups had fewer than two picks and "
                "don't count towards instruction sensitivity.", ""]
    out += ["| Reference type | Trials | Target accuracy | Named vial in the rack |", "|---|---|---|---|"]
    for rt, d in s["by_ref_type"].items():
        out.append(f"| {rt} | {d['target_accuracy']['n']} | {_fmt(d['target_accuracy'])} | {_fmt(d['named_success'])} |")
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
