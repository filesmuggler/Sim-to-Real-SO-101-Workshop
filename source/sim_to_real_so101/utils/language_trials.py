# SPDX-License-Identifier: Apache-2.0
"""Trials of the language-grounding protocol for one scene (Notion: "Language grounding: same scene, different
instructions").

One scene gets several trials, each replaying the same start state with another instruction:

- **named** trials (protocol part 1): every vial on the table named in turn, one reference type at a time (by cap
  colour, ordinal from the left, ordinal from the right), with the exact wording of the training rows. "nearest"
  names one vial, so it gets one trial when the scene has an unambiguous nearest vial.
- **control** trials (part 3): ``empty`` (""), ``generic`` ("Put a vial in the rack"), ``absent`` (a cap colour
  no vial has: "Put the vial with the green cap in the rack"), ``paraphrase`` (unseen wording that names a vial
  by its cap, e.g. "Grab the pink one and put it in the rack"), and ``custom`` (any text given on the command
  line). Only ``paraphrase`` has a target.

Every trial records each vial's position from the robot's point of view (``left``, ``middle``, ``right``), so the
eval can report confusion by position and the mirror rate (part 2). Part 4 (reorient vs put) needs models trained
with phase labels and reorient episodes, which the generator doesn't make yet.

A scene is used only if 2 or 3 vials lie on the table, the neighbours are far enough apart in bearing to have
ordinals, and every vial can be named by each requested "in turn" type (unique cap colours for ``color``).
"""
from __future__ import annotations

import random

from .datagen import MATRIX
from .vial_instructions import ORDINALS, InstructionLabeler, put_task, reference_text

IN_TURN_TYPES = ("color", "ordinal_left", "ordinal_right")  # every vial named in turn
REF_TYPES = (*IN_TURN_TYPES, "nearest")
CONTROLS = ("empty", "generic", "absent", "paraphrase")
ABSENT_CAP = "green"  # never a cap colour (CAP_COLORS: blue, red, pink)
PARAPHRASE = "Grab the {cap} one and put it in the rack"  # unseen wording; names the vial by its cap
POSITIONS = {2: ("left", "right"), 3: ("left", "middle", "right")}
MIRROR = {"left": "right", "right": "left", "middle": "middle"}


def row_id(ref_type: str, vial_ref: str | None = None, cap: str | None = None) -> str | None:
    """The training row whose instruction this reference produces (None if no row has it)."""
    if ref_type == "color":
        return f"put_color_{cap}"
    if ref_type.startswith("ordinal_"):
        side = ref_type.split("_", 1)[1]
        k = next(i for i in range(len(ORDINALS)) if vial_ref == reference_text("ordinal", k=i, side=side))
        return f"put_ord{k + 1}_{side}"
    if ref_type == "nearest":
        return "put_nearest"
    return None


def scene_trials(snap: dict, enabled_rows: set[str], ref_types=REF_TYPES, controls=CONTROLS,
                 custom: list[str] | tuple = (), rng: random.Random | None = None,
                 labeler: InstructionLabeler | None = None) -> list[dict] | str:
    """The trials of one scene, or why the scene can't serve the protocol.

    ``snap`` is ``VialPickPlaceController.scene_snapshot(None)`` (the vials off the rack). ``enabled_rows`` are the
    dataset config's task rows: a named trial uses only instructions the model was trained on.
    """
    labeler = labeler or InstructionLabeler(instructions="scene", generic_prob=0.0)
    rng = rng or random.Random(0)
    vials = snap["vials"]
    n = len(vials)
    if n not in POSITIONS:
        return f"{n} vial(s) off the rack, the protocol needs 2 or 3"
    if any(v["state"] != "lying" for v in vials):
        return "a vial off the rack isn't lying on the table"
    order = labeler.left_to_right(vials)
    if order is None:
        return "two vials too close in bearing to tell left from right"
    positions = dict(zip(order, POSITIONS[n]))
    refs = labeler.all_references(snap)
    by_name = {v["name"]: v for v in vials}

    def side_of(name):
        return "left" if (by_name[name].get("robot_bearing") or 0.0) > 0 else "right"

    trials = []
    for rt in ref_types:
        named = [name for name in order if rt in refs[name]]
        if rt in IN_TURN_TYPES and len(named) != n:
            what = "unique cap colours" if rt == "color" else "ordinals"
            return f"not every vial can be named by {rt} (needs {what})"
        for name in named:
            rid = row_id(rt, refs[name][rt], by_name[name].get("cap"))
            if rid not in enabled_rows:
                continue
            trials.append({"kind": "named", "control": None, "ref_type": rt, "task_id": rid,
                           "instruction": MATRIX[rid]["instruction"], "target": name,
                           "target_cap": by_name[name].get("cap"), "target_side": side_of(name),
                           "named_position": positions[name]})
    if not trials:
        return "no named trial uses an enabled task row"
    for c in controls:
        t = {"kind": "control", "control": c, "ref_type": None, "task_id": None, "target": None,
             "target_cap": None, "target_side": None, "named_position": None}
        if c == "empty":
            t["instruction"] = ""
        elif c == "generic":
            t["instruction"] = put_task(reference_text("generic"))
        elif c == "absent":
            t["instruction"] = put_task(reference_text("color", cap=ABSENT_CAP))
        elif c == "paraphrase":
            name = rng.choice(order)
            if "color" not in refs[name]:
                continue  # its cap isn't unique: the paraphrase would be ambiguous
            cap = by_name[name].get("cap")
            t.update(ref_type="color", instruction=PARAPHRASE.format(cap=cap), target=name, target_cap=cap,
                     target_side=side_of(name), named_position=positions[name])
        else:
            raise ValueError(f"unknown control {c!r} (known: {', '.join(CONTROLS)})")
        trials.append(t)
    for text in custom:
        trials.append({"kind": "control", "control": "custom", "ref_type": None, "task_id": None, "target": None,
                       "target_cap": None, "target_side": None, "named_position": None, "instruction": text})
    for i, t in enumerate(trials):
        t["trial"] = i
        t["positions"] = positions
    return trials
