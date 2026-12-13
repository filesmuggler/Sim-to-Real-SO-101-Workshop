"""Language instructions for recorded vials-to-rack episodes.

The IK controller (utils/vial_pick_place.py) emits a ``("phase", vial, "reorient" | "place", scene)`` event as each
phase of a vial's episode begins; ``scene`` is its privileged snapshot of the vials off the rack (cap colour,
position on the table, bearing and distance from the arm's yaw axis, whether a straight-down grasp reaches it).
:class:`InstructionLabeler` turns those into the task string of each frame.

``mode``:
    ``single``: one instruction for the whole episode, "Put <vial> in the rack" (a regrasp included).
    ``phase``: the regrasp gets "Reorient <vial>", the straight-down pick and insert "Put <vial> in the rack".
``instructions``:
    ``fixed``: the fixed strings ``task`` / ``reorient_task`` ("the vial").
    ``scene``: the target vial is named by a reference that is unambiguous in that scene:
        - ``only``: "the vial" when it is the only vial off the rack;
        - ``color``: "the vial with the pink cap", when no other vial off the rack has that cap colour;
        - ``ordinal``: "the second vial from the left" (or "... from the right"), always from the robot's point of
          view: vials are ordered by their bearing around the arm's yaw axis (the robot's left is
          counter-clockwise, +y on the table), and neighbours must be at least ``min_gap_bearing`` apart. The
          external camera faces the robot, so in its image the robot's left is on the right;
        - ``nearest``: "the vial nearest the robot", when it is at least ``min_gap_dist`` closer to the arm's yaw
          axis than any other vial (after a regrasp the vial lies close to the robot, so this one often stays
          valid when the others don't);
        - ``reorient``: "the vial that needs reorienting", when it is the only vial lying out of a straight-down
          grasp's reach (as the controller sees it, which is only roughly visible);
        - ``generic``: "a vial" (with probability ``generic_prob``, or when no reference is unambiguous).
      An episode keeps its reference type across phases while it stays unambiguous (the vial moves in a regrasp,
      so the reference is re-evaluated on the scene of each phase); otherwise another valid one is drawn.

A dataset generator can request the reference of an episode instead of drawing it:
``labeler.episode(request={"ref_type": "ordinal", "side": "right"})``. :meth:`InstructionLabeler.all_references`
lists what each vial of a scene can be called, to choose a request that is valid. A vial alone off the rack is
always "the vial" (``only``), whatever is requested.
"""

from __future__ import annotations

import math
import random

ORDINALS = ("first", "second", "third", "fourth", "fifth")
REF_TYPES = ("color", "ordinal", "nearest", "reorient")


def reference_text(ref_type: str, cap: str | None = None, k: int | None = None, side: str | None = None) -> str:
    """The words naming a vial, by reference type (``k``: 0-based ordinal counted from ``side``)."""
    if ref_type == "only":
        return "the vial"
    if ref_type == "color":
        return f"the vial with the {cap} cap"
    if ref_type == "ordinal":
        return f"the {ORDINALS[k]} vial from the {side}"
    if ref_type == "nearest":
        return "the vial nearest the robot"
    if ref_type == "reorient":
        return "the vial that needs reorienting"
    if ref_type == "generic":
        return "a vial"
    raise ValueError(f"unknown reference type {ref_type!r}")


def put_task(text: str) -> str:
    return f"Put {text} in the rack"


def reorient_task(text: str) -> str:
    return f"Reorient {text}"


def _target(scene):
    return next(v for v in scene["vials"] if v["name"] == scene["target"])


def robot_bearing(v) -> float | None:
    """Bearing of a vial around the arm's yaw axis (rad, 0 straight ahead, + to the robot's left). Snapshots
    recorded before ``robot_bearing`` existed use their table position (the yaw axis is at the env origin)."""
    if v.get("robot_bearing") is not None:
        return v["robot_bearing"]
    if v.get("table_xy") is not None:
        return math.atan2(v["table_xy"][1], v["table_xy"][0])
    return None


class EpisodeLabels:
    """The instruction of one episode as it goes; ``task`` is the current one (None before the first phase).

    ``request``: the reference type (and ``side`` for an ordinal) to use, instead of drawing one; if it doesn't
    identify the target in the scene of the first phase, a valid one is drawn and ``request_ok`` is False.
    ``rng``: the episode's own random generator (default: the labeler's), e.g. seeded per scene and pick.
    """

    def __init__(self, labeler: InstructionLabeler, request: dict | None = None, rng: random.Random | None = None):
        self.l = labeler
        self.rng = rng or labeler.rng
        self.request = dict(request) if request else None
        self.request_ok: bool | None = None
        self.task: str | None = None
        self.ref_type: str | None = None
        side = (self.request or {}).get("side")
        # ordinals count from this side, for the whole episode
        self.side = side if side in ("left", "right") else self.rng.choice(("left", "right"))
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
            task = reorient_task(text) if reorient else put_task(text)
        if task != self.task:
            self.segments.append({"phase": phase, "task": task, "ref": ref, "frame": frame, "scene": scene})
            self.task = task
        return task

    def _reference(self, scene) -> tuple[str, str]:
        refs = self.l.references(scene, self.side)
        wanted = (self.request or {}).get("ref_type")
        if self.ref_type is None and wanted is not None:  # first phase, a requested reference
            if "only" in refs:
                self.ref_type = "only"
            elif wanted in refs or wanted == "generic":
                self.ref_type = wanted
            self.request_ok = self.ref_type is not None
        if self.ref_type is None:  # first phase of the episode: draw the reference type
            if "only" in refs:
                self.ref_type = "only"
            elif self.rng.random() < self.l.generic_prob or not refs:
                self.ref_type = "generic"
            else:
                self.ref_type = self.rng.choice(sorted(refs))
        elif self.ref_type not in refs and self.ref_type != "generic":
            # no longer unambiguous (the vial was moved, or the others): draw again among the valid ones
            self.ref_type = "only" if "only" in refs else (self.rng.choice(sorted(refs)) if refs else "generic")
        if self.ref_type == "generic":
            return "generic", reference_text("generic") if len(scene["vials"]) > 1 else reference_text("only")
        return self.ref_type, refs[self.ref_type]

    def meta(self) -> dict:
        m = {"ref_type": self.ref_type, "side": self.side, "segments": self.segments}
        if self.request is not None:
            m.update(request=self.request, request_ok=self.request_ok)
        return m


class InstructionLabeler:
    def __init__(self, mode: str = "single", instructions: str = "fixed", task: str = "Put the vial in the rack",
                 reorient_task: str = "Reorient the vial", generic_prob: float = 0.2, min_gap_bearing: float = 0.15,
                 min_gap_dist: float = 0.03, seed: int | None = None):
        if mode not in ("single", "phase"):
            raise ValueError(f"mode must be single or phase, not {mode!r}")
        if instructions not in ("fixed", "scene"):
            raise ValueError(f"instructions must be fixed or scene, not {instructions!r}")
        self.mode, self.instructions = mode, instructions
        self.task, self.reorient_task = task, reorient_task
        self.generic_prob = generic_prob
        self.min_gap_bearing = min_gap_bearing  # rad (0.15 is about 9 deg), between neighbours for an ordinal
        self.min_gap_dist = min_gap_dist  # m, how much closer to the robot the "nearest" vial must be
        self.rng = random.Random(seed)

    def episode(self, request: dict | None = None, rng: random.Random | None = None) -> EpisodeLabels:
        return EpisodeLabels(self, request=request, rng=rng)

    def left_to_right(self, vials) -> list[str] | None:
        """Vial names from the robot's left to its right, or None if two neighbours are too close to tell apart."""
        bearings = [robot_bearing(v) for v in vials]
        if any(b is None for b in bearings):
            return None
        order = sorted(zip((-b for b in bearings), (v["name"] for v in vials)))  # largest bearing (leftmost) first
        if any(b[0] - a[0] < self.min_gap_bearing for a, b in zip(order, order[1:])):
            return None
        return [n for _, n in order]

    def references(self, scene, side="left") -> dict[str, str]:
        """Unambiguous references to the scene's target vial, by type (see the module docstring)."""
        vials = scene["vials"]
        t = _target(scene)
        if len(vials) == 1:
            return {"only": reference_text("only")}
        refs = {}
        caps = [v.get("cap") for v in vials]
        if t.get("cap") and caps.count(t["cap"]) == 1:
            refs["color"] = reference_text("color", cap=t["cap"])
        order = self.left_to_right(vials)
        if order is not None and len(order) <= len(ORDINALS):
            k = order.index(t["name"]) if side == "left" else len(order) - 1 - order.index(t["name"])
            refs["ordinal"] = reference_text("ordinal", k=k, side=side)
        dists = [v.get("robot_dist") for v in vials]
        if all(d is not None for d in dists):
            others = [v["robot_dist"] for v in vials if v["name"] != t["name"]]
            if t["robot_dist"] + self.min_gap_dist <= min(others):
                refs["nearest"] = reference_text("nearest")
        if t.get("regrasp") and sum(bool(v.get("regrasp")) for v in vials) == 1:
            refs["reorient"] = reference_text("reorient")
        return refs

    def all_references(self, scene) -> dict[str, dict[str, str]]:
        """What each vial of a snapshot can be called, unambiguously: {vial: {key: text}}.

        Keys are the reference types of :meth:`references`, with the ordinal split by side (``ordinal_left``,
        ``ordinal_right``); the snapshot's own ``target`` is ignored. A vial alone off the rack has only ``only``.
        """
        out = {}
        for v in scene["vials"]:
            s = dict(scene, target=v["name"])
            refs = {}
            for side in ("left", "right"):
                for k, text in self.references(s, side).items():
                    refs[f"ordinal_{side}" if k == "ordinal" else k] = text
            out[v["name"]] = refs
        return out
