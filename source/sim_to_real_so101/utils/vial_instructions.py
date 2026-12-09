"""Language instructions for recorded vials-to-rack episodes.

The IK controller (utils/vial_pick_place.py) emits a ``("phase", vial, "reorient" | "place", scene)`` event as each
phase of a vial's episode begins; ``scene`` is its privileged snapshot of the vials off the rack (cap colour,
position in the external camera's image and on the table (env frame), whether a straight-down grasp reaches it).
:class:`InstructionLabeler` turns those into the task string of each frame.

``mode``:
    ``single``: one instruction for the whole episode, "Put <vial> in the rack" (a regrasp included).
    ``phase``: the regrasp gets "Reorient <vial>", the straight-down pick and insert "Put <vial> in the rack".
``instructions``:
    ``fixed``: the fixed strings ``task`` / ``reorient_task`` ("the vial").
    ``scene``: the target vial is named by a reference that is unambiguous in that scene:
        - ``only``: "the vial" when it is the only vial off the rack;
        - ``color``: "the vial with the pink cap", when no other vial off the rack has that cap colour;
        - ``ordinal``: "the second vial from the left" (or "... from the right"), when neighbouring vials are at
          least ``min_gap`` apart (left/right as seen by the external camera, or from the robot with
          ``left_right="robot"``);
        - ``nearest``: "the vial nearest the robot", when it is at least ``min_gap_dist`` closer to the arm's yaw
          axis than any other vial (after a regrasp the vial lies close to the robot, so this one often stays
          valid when the others don't);
        - ``reorient``: "the vial that needs reorienting", when it is the only vial lying out of a straight-down
          grasp's reach (as the controller sees it, which is only roughly visible);
        - ``generic``: "a vial" (with probability ``generic_prob``, or when no reference is unambiguous).
      An episode keeps its reference type across phases while it stays unambiguous (the vial moves in a regrasp,
      so the reference is re-evaluated on the scene of each phase); otherwise another valid one is drawn.
"""

from __future__ import annotations

import random

ORDINALS = ("first", "second", "third", "fourth", "fifth")
REF_TYPES = ("color", "ordinal", "nearest", "reorient")


def _target(scene):
    return next(v for v in scene["vials"] if v["name"] == scene["target"])


class EpisodeLabels:
    """The instruction of one episode as it goes; ``task`` is the current one (None before the first phase)."""

    def __init__(self, labeler: InstructionLabeler):
        self.l = labeler
        self.task: str | None = None
        self.ref_type: str | None = None
        self.side = labeler.rng.choice(("left", "right"))  # ordinals count from this side, for the whole episode
        self.segments: list[dict] = []  # {"phase", "task", "ref", "frame", "scene"} each time the task changes

    def on_phase(self, phase: str, scene: dict | None, frame: int) -> str:
        """Update the instruction as a phase begins at dataset frame ``frame`` of the episode; returns it."""
        l = self.l
        if l.mode == "single" and self.task is not None:
            return self.task  # one instruction for the whole episode
        reorient = l.mode == "phase" and phase == "reorient"
        ref = None
        if l.instructions == "fixed" or scene is None:
            task = l.reorient_task if reorient else l.task
        else:
            ref, text = self._reference(scene)
            task = f"Reorient {text}" if reorient else f"Put {text} in the rack"
        if task != self.task:
            self.segments.append({"phase": phase, "task": task, "ref": ref, "frame": frame, "scene": scene})
            self.task = task
        return task

    def _reference(self, scene) -> tuple[str, str]:
        refs = self.l.references(scene, self.side)
        if self.ref_type is None:  # first phase of the episode: draw the reference type
            if "only" in refs:
                self.ref_type = "only"
            elif self.l.rng.random() < self.l.generic_prob or not refs:
                self.ref_type = "generic"
            else:
                self.ref_type = self.l.rng.choice(sorted(refs))
        elif self.ref_type not in refs and self.ref_type != "generic":
            # no longer unambiguous (the vial was moved, or the others): draw again among the valid ones
            self.ref_type = "only" if "only" in refs else (self.l.rng.choice(sorted(refs)) if refs else "generic")
        if self.ref_type == "generic":
            return "generic", "a vial" if len(scene["vials"]) > 1 else "the vial"
        return self.ref_type, refs[self.ref_type]

    def meta(self) -> dict:
        return {"ref_type": self.ref_type, "side": self.side, "segments": self.segments}


class InstructionLabeler:
    def __init__(self, mode: str = "single", instructions: str = "fixed", task: str = "Put the vial in the rack",
                 reorient_task: str = "Reorient the vial", generic_prob: float = 0.2, left_right: str = "camera",
                 min_gap_image: float = 0.05, min_gap_robot: float = 0.03, min_gap_dist: float = 0.03,
                 seed: int | None = None):
        if mode not in ("single", "phase"):
            raise ValueError(f"mode must be single or phase, not {mode!r}")
        if instructions not in ("fixed", "scene"):
            raise ValueError(f"instructions must be fixed or scene, not {instructions!r}")
        if left_right not in ("camera", "robot"):
            raise ValueError(f"left_right must be camera or robot, not {left_right!r}")
        self.mode, self.instructions = mode, instructions
        self.task, self.reorient_task = task, reorient_task
        self.generic_prob = generic_prob
        self.left_right = left_right
        # image_x is x/depth (about 0.05 is 1/20 of the D455's half-width); base y is in metres
        self.min_gap = min_gap_image if left_right == "camera" else min_gap_robot
        self.min_gap_dist = min_gap_dist  # m, how much closer to the robot the "nearest" vial must be
        self.rng = random.Random(seed)

    def episode(self) -> EpisodeLabels:
        return EpisodeLabels(self)

    def left_to_right(self, vials) -> list[str] | None:
        """Vial names from left to right, or None if two neighbours are too close to tell apart."""
        if self.left_right == "camera":
            keys = [v.get("image_x") for v in vials]
        else:  # from the robot's point of view: its left is +y in the env frame (the camera faces the robot, so
            # this is mirrored from the camera's left/right)
            keys = [None if v.get("table_xy") is None else -v["table_xy"][1] for v in vials]
        if any(k is None for k in keys):
            return None
        order = sorted(zip(keys, (v["name"] for v in vials)))
        if any(b[0] - a[0] < self.min_gap for a, b in zip(order, order[1:])):
            return None
        return [n for _, n in order]

    def references(self, scene, side="left") -> dict[str, str]:
        """Unambiguous references to the scene's target vial, by type (see the module docstring)."""
        vials = scene["vials"]
        t = _target(scene)
        if len(vials) == 1:
            return {"only": "the vial"}
        refs = {}
        caps = [v.get("cap") for v in vials]
        if t.get("cap") and caps.count(t["cap"]) == 1:
            refs["color"] = f"the vial with the {t['cap']} cap"
        order = self.left_to_right(vials)
        if order is not None and len(order) <= len(ORDINALS):
            k = order.index(t["name"]) if side == "left" else len(order) - 1 - order.index(t["name"])
            refs["ordinal"] = f"the {ORDINALS[k]} vial from the {side}"
        dists = [v.get("robot_dist") for v in vials]
        if all(d is not None for d in dists):
            others = [v["robot_dist"] for v in vials if v["name"] != t["name"]]
            if t["robot_dist"] + self.min_gap_dist <= min(others):
                refs["nearest"] = "the vial nearest the robot"
        if t.get("regrasp") and sum(bool(v.get("regrasp")) for v in vials) == 1:
            refs["reorient"] = "the vial that needs reorienting"
        return refs
