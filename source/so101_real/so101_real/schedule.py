# SPDX-License-Identifier: Apache-2.0
"""The pre-drawn plan of a real split: for every episode, where the rack and the vials go and what to say.

A split's plan is drawn once, from the sim datagen config the real data follows (``configs/datagen/big.yaml``: its
task rows, the share of episodes by vials on the table and the cap colours), the table grid and the physical vials:

- Episode quotas per task row and per vial count come from ``datagen.draw_quotas``, as in the sim.
- The episodes are ordered so every prefix keeps each row's share: the k-th episode of a row with n episodes sits at
  (k + 0.5) x total / n. In a 50-episode plan every row has at least 3 episodes, so each one appears in the first 20.
- Each episode's scene is drawn from its own seed, ``seed + seed_offsets[split] + i`` (the sim's split ranges):
  a rack cell, then the vials on the table on distinct cells with a cap direction, checked against the sim's layout
  rules (``grid.py``). Train and validation use only the training cells. In a test scene the target vial starts on
  a held-out cell and the other vials anywhere (held-out cells alone can't fit three vials and the rack).
- The target vial must be named unambiguously by the row's instruction in that scene: the same check the sim uses
  (``InstructionLabeler.all_references``, from the vials' bearing and distance to the yaw axis and their caps).
  Among valid targets, the least used cap and side within the row come first.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

from sim_to_real_so101.utils import datagen
from sim_to_real_so101.utils.datagen import MATRIX, SEED_OFFSETS, RunConfig, draw_quotas
from sim_to_real_so101.utils.vial_instructions import InstructionLabeler, reference_text

from .grid import Grid, RackCell

SIM_CONFIGS = Path(datagen.__file__).parents[1] / "configs"
DEFAULT_DATAGEN_CONFIG = SIM_CONFIGS / "datagen" / "big.yaml"
SPLITS = ("train", "val", "test")


@dataclass
class Vial:
    name: str
    cap: str


def row_matches(row: dict, refs: dict) -> bool:
    """The row's instruction names this vial unambiguously (``refs``: one vial's ``all_references``)."""
    ref = row["ref"]
    rt = ref["ref_type"]
    if rt == "ordinal":
        return refs.get(f"ordinal_{ref['side']}") == reference_text("ordinal", k=ref["k"], side=ref["side"])
    if rt == "color":
        return refs.get("color") == reference_text("color", cap=ref["cap"])
    return rt in refs


def episode_rows(cfg: RunConfig, total: int, rng: random.Random) -> list[tuple[str, int]]:
    """(row id, vials on the table) for each episode, in recording order."""
    q = draw_quotas(cfg, total)
    rows, need = q["rows"], dict(q["counts"])
    items = sorted(((k + 0.5) * total / n, rng.random(), rid) for rid, n in rows.items() for k in range(n))
    order = [rid for _, _, rid in items]

    def allowed(rid):
        return [c for c in MATRIX[rid]["vials_on_table"] if c in need]

    # episodes still to come that can only take one count reserve it
    reserved = {c: 0 for c in need}
    for rid in order:
        a = allowed(rid)
        if len(a) == 1:
            reserved[a[0]] += 1
    out = []
    for rid in order:
        a = allowed(rid)
        if len(a) == 1:
            c = a[0]
            reserved[c] -= 1
        else:
            c = max(a, key=lambda c: (need[c] - reserved[c], rng.random()))
        if need[c] <= 0:
            raise ValueError(f"no episodes left with {c} vial(s) on the table for row {rid}")
        need[c] -= 1
        out.append((rid, c))
    return out


def _snapshot(placed: list[dict]) -> dict:
    """The scene snapshot InstructionLabeler reads (``robot_bearing``/``robot_dist`` from the yaw axis)."""
    return {"vials": [{"name": v["name"], "cap": v["cap"], "state": "lying", "table_xy": v["xy"],
                       "robot_dist": math.hypot(*v["xy"]), "robot_bearing": math.atan2(v["xy"][1], v["xy"][0]),
                       "regrasp": False} for v in placed]}


def draw_layout(grid: Grid, vials: list[Vial], count: int, cells: list, rng: random.Random):
    """A rack cell and ``count`` vials on distinct ``cells``, cap directions included, that follow the layout rules."""
    for _ in range(200):
        rack: RackCell = rng.choice(grid.rack_cells)
        picked = rng.sample(vials, count)
        order = rng.sample(cells, len(cells))
        placed = []
        for v in picked:
            for cell in order:
                if any(p["cell"] == cell.id for p in placed):
                    continue
                caps = rng.sample(grid.cap_degs, len(grid.cap_degs))
                cap_deg = next((d for d in caps if grid.vial_ok(cell.xy, d) and grid.clear_of_rack(cell.xy, d, rack)
                                and all(grid.clear_of_vial(cell.xy, d, p["xy"], p["cap_deg"]) for p in placed)), None)
                if cap_deg is not None:
                    placed.append({"name": v.name, "cap": v.cap, "cell": cell.id, "xy": list(cell.xy),
                                   "cap_deg": cap_deg})
                    break
            else:
                break
        if len(placed) == count:
            return rack, placed
    return None


def plan_split(cfg: RunConfig, grid: Grid, vials: list[Vial], split: str, episodes: int, seed: int,
               prefixes=(20, 50), layouts_per_episode: int = 12) -> dict:
    """The full plan of one split (see the module docstring)."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    caps = {v.cap for v in vials}
    for t in cfg.tasks:
        ref = MATRIX[t["id"]]["ref"]
        if ref["ref_type"] == "color" and ref["cap"] not in caps:
            raise ValueError(f"row {t['id']} needs a vial with a {ref['cap']} cap; the vials are {sorted(caps)}")
    if max(cfg.vials_on_table) > len(vials):
        raise ValueError(f"episodes with {max(cfg.vials_on_table)} vials on the table need that many vials")
    offset = seed + SEED_OFFSETS[split]
    rows = episode_rows(cfg, episodes, random.Random(f"{offset}/order"))
    for p in prefixes:
        if split == "train" and p <= episodes:
            missing = sorted({r for r, _ in rows} - {r for r, _ in rows[:p]})
            if missing:
                raise ValueError(f"the first {p} train episodes miss rows {missing}: more episodes needed")
    labeler = InstructionLabeler(instructions="scene", generic_prob=0.0)
    cells = grid.vial_cells if split == "test" else grid.cells(held_out=False)
    held = {c.id for c in grid.cells(held_out=True)}
    balance: dict = {}
    out = []
    for i, (rid, count) in enumerate(rows):
        scene_seed = offset + i
        rng = random.Random(scene_seed)
        row = MATRIX[rid]
        options = []
        for _ in range(layouts_per_episode * 20):
            layout = draw_layout(grid, vials, count, cells, rng)
            if layout is None:
                break
            rack, placed = layout
            refs = labeler.all_references(_snapshot(placed))
            for v in placed:
                if row_matches(row, refs[v["name"]]) and (split != "test" or v["cell"] in held):
                    options.append((rack, placed, v))
            if len(options) >= layouts_per_episode:
                break
        if not options:
            raise ValueError(f"episode {i} ({rid}, {count} vials): no layout on the {split} cells serves the row")

        def score(o):
            v = o[2]
            side = "left" if v["xy"][1] > 0 else "right"
            return balance.get((rid, "cap", v["cap"]), 0) + balance.get((rid, "side", side), 0)

        best = min(score(o) for o in options)
        rack, placed, target = rng.choice([o for o in options if score(o) == best])
        side = "left" if target["xy"][1] > 0 else "right"
        balance[(rid, "cap", target["cap"])] = balance.get((rid, "cap", target["cap"]), 0) + 1
        balance[(rid, "side", side)] = balance.get((rid, "side", side), 0) + 1
        on_table = {p["name"] for p in placed}
        layout_vials = [dict(p, state="lying", dist=round(math.hypot(*p["xy"]), 4),
                             bearing_deg=round(math.degrees(math.atan2(p["xy"][1], p["xy"][0])), 1)) for p in placed]
        layout_vials += [{"name": v.name, "cap": v.cap, "state": "in_rack"} for v in vials if v.name not in on_table]
        ref = row["ref"]
        request = {"task_id": rid, "ref_type": ref["ref_type"], "split": split, "vials_on_table": count,
                   "target_cap": target["cap"], "target_side": side}
        if ref["ref_type"] == "ordinal":
            request["side"] = ref["side"]
        out.append({
            "schedule_index": i,
            "scene_seed": scene_seed,
            "task_id": rid,
            "instruction": row["instruction"],
            "vial": target["name"],
            "vials_off_rack": count,
            "request": request,
            "layout_start": {
                "frame": "robot (m): origin on the base yaw axis, +x ahead, +y robot's left",
                "grid": grid.name,
                "rack": {"cell": rack.id, "xy": list(rack.xy), "yaw_deg": rack.yaw_deg},
                "vials": sorted(layout_vials, key=lambda v: v["name"]),
            },
        })
    plan = {"split": split, "seed": seed, "seed_offset": SEED_OFFSETS[split], "episodes": episodes,
            "grid": grid.name, "datagen_config": cfg.run_name, "tasks": [t["id"] for t in cfg.tasks],
            "vials": [v.__dict__ for v in vials], "prefixes": list(prefixes), "plan": out}
    plan["plan_hash"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:16]
    return plan


def summary(plan: dict) -> str:
    """Episodes per row and per vial count, and the first episode of each row."""
    from collections import Counter
    rows = Counter(e["task_id"] for e in plan["plan"])
    counts = Counter(e["vials_off_rack"] for e in plan["plan"])
    first = {}
    for e in plan["plan"]:
        first.setdefault(e["task_id"], e["schedule_index"])
    lines = [f"{plan['split']}: {plan['episodes']} episodes, seed {plan['seed']} + {plan['seed_offset']}, grid "
             f"{plan['grid']}, plan {plan['plan_hash']}",
             "vials on the table: " + ", ".join(f"{c}: {n}" for c, n in sorted(counts.items()))]
    for rid, n in sorted(rows.items(), key=lambda x: first[x[0]]):
        lines.append(f"  {rid:<16} {n:>3}  first at episode {first[rid]}")
    return "\n".join(lines)
