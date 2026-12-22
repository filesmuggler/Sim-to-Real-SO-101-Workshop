# SPDX-License-Identifier: Apache-2.0
"""The marked cells on the real table where the rack and the vials go, and the geometry rules they must follow.

Frame: the robot frame of the sim layouts (``meta/scene_labels.jsonl``): metres, origin on the arm's base yaw axis,
+x straight ahead, +y the robot's left. A lying vial's direction is ``cap_deg``: where its cap points, in degrees
from +x towards +y (0 away from the robot, 90 to the robot's left).

The rules mirror the sim's random layout (``mdp/resets.py``, ``reset_vials_rack_random_layout`` with the NoWalls-DR
parameters), so real scenes fall inside the sim's scene distribution:

- every point along a vial lies 0.17 to 0.30 m (plus half a vial) from the yaw axis, within +-1.3 rad of +x;
- the vial and the rack stay on the sim's table area (shifted into this frame, see ``table_x`` and ``table_y``);
- a vial keeps ``gap`` of free table to the rack and to every other vial.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml

# mdp/resets.py: Vial_opaque.usda body from z = -0.017 to 0.0995, radius 0.017; Vial_rack_simple.usda 0.12 square
VIAL_LENGTH = 0.0995 + 0.017
VIAL_RADIUS = 0.017
RACK_SIZE = 0.12

DEFAULT_GRID = Path(__file__).parent / "configs" / "grid_v1.yaml"


@dataclass
class Cell:
    id: str
    xy: tuple[float, float]
    held_out: bool = False

    @property
    def dist(self) -> float:
        return math.hypot(*self.xy)

    @property
    def bearing(self) -> float:
        return math.atan2(self.xy[1], self.xy[0])


@dataclass
class RackCell:
    id: str
    xy: tuple[float, float]
    yaw_deg: float


@dataclass
class Grid:
    name: str
    vial_cells: list[Cell]
    rack_cells: list[RackCell]
    cap_degs: list[float]
    vial_radius_range: tuple[float, float] = (0.17, 0.30)
    bearing_range: tuple[float, float] = (-1.3, 1.3)
    table_x: tuple[float, float] = (0.037, 0.317)
    table_y: tuple[float, float] = (-0.241, 0.199)
    gap: float = 0.035
    notes: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path=DEFAULT_GRID) -> "Grid":
        raw = yaml.safe_load(Path(path).read_text())
        return cls(
            name=raw["name"],
            vial_cells=[Cell(c["id"], tuple(c["xy"]), bool(c.get("held_out", False))) for c in raw["vial_cells"]],
            rack_cells=[RackCell(c["id"], tuple(c["xy"]), float(c["yaw_deg"])) for c in raw["rack_cells"]],
            cap_degs=[float(d) for d in raw["cap_degs"]],
            vial_radius_range=tuple(raw["vial_radius_range"]),
            bearing_range=tuple(raw["bearing_range"]),
            table_x=tuple(raw["table_x"]),
            table_y=tuple(raw["table_y"]),
            gap=float(raw["gap"]),
            notes=list(raw.get("notes") or []),
        )

    def cell(self, cid: str) -> Cell:
        return next(c for c in self.vial_cells if c.id == cid)

    def rack(self, cid: str) -> RackCell:
        return next(c for c in self.rack_cells if c.id == cid)

    def cells(self, held_out: bool) -> list[Cell]:
        return [c for c in self.vial_cells if c.held_out == held_out]

    # ------------------------------------------------------------------------------------------- geometry
    def vial_points(self, xy, cap_deg, n: int = 11) -> list[tuple[float, float]]:
        """Points along a lying vial's axis; its footprint is these points inflated by the vial radius."""
        a = math.radians(cap_deg)
        half = VIAL_LENGTH / 2
        return [(xy[0] + t * math.cos(a), xy[1] + t * math.sin(a))
                for t in (-half + i * VIAL_LENGTH / (n - 1) for i in range(n))]

    def rack_corners(self, rack: RackCell) -> list[tuple[float, float]]:
        a, h = math.radians(rack.yaw_deg), RACK_SIZE / 2
        c, s = math.cos(a), math.sin(a)
        return [(rack.xy[0] + c * x - s * y, rack.xy[1] + s * x + c * y) for x, y in ((-h, -h), (h, -h), (h, h), (-h, h))]

    def _on_table(self, pts, margin: float) -> bool:
        return all(self.table_x[0] + margin <= x <= self.table_x[1] - margin
                   and self.table_y[0] + margin <= y <= self.table_y[1] - margin for x, y in pts)

    def rack_ok(self, rack: RackCell) -> bool:
        return self._on_table(self.rack_corners(rack), 0.0)

    def vial_ok(self, xy, cap_deg) -> bool:
        """A vial lying here, cap towards ``cap_deg``, is inside the sim's vial area."""
        pts = self.vial_points(xy, cap_deg)
        r0, r1 = self.vial_radius_range
        for x, y in pts:
            r, b = math.hypot(x, y), math.atan2(y, x)
            if not (r0 <= r <= r1 + VIAL_LENGTH / 2 and self.bearing_range[0] <= b <= self.bearing_range[1]):
                return False
        return self._on_table(pts, VIAL_RADIUS)

    def clear_of_rack(self, xy, cap_deg, rack: RackCell) -> bool:
        a, h = math.radians(rack.yaw_deg), RACK_SIZE / 2
        c, s = math.cos(a), math.sin(a)
        for x, y in self.vial_points(xy, cap_deg):
            dx, dy = x - rack.xy[0], y - rack.xy[1]
            lx, ly = c * dx + s * dy, -s * dx + c * dy  # in the rack's frame
            if math.hypot(max(abs(lx) - h, 0.0), max(abs(ly) - h, 0.0)) < VIAL_RADIUS + self.gap:
                return False
        return True

    def clear_of_vial(self, xy, cap_deg, other_xy, other_cap_deg) -> bool:
        p, q = self.vial_points(xy, cap_deg), self.vial_points(other_xy, other_cap_deg)
        return min(math.dist(a, b) for a in p for b in q) >= 2 * VIAL_RADIUS + self.gap

    # --------------------------------------------------------------------------------------- printable mat
    def svg(self) -> str:
        """A 1:1 SVG of the cells (units mm) to print or to copy onto the table. Origin: the base yaw axis."""
        x0, x1 = self.table_x[0] - 0.08, self.table_x[1] + 0.02  # leave room for the base marker
        y0, y1 = self.table_y[0] - 0.02, self.table_y[1] + 0.02
        w, h = (y1 - y0) * 1000, (x1 - x0) * 1000

        def px(x, y):  # robot frame -> SVG (robot at the bottom, +x up the page, +y to the left)
            return (y1 - y) * 1000, (x1 - x) * 1000

        out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.0f}mm" height="{h:.0f}mm" '
               f'viewBox="0 0 {w:.0f} {h:.0f}" font-family="sans-serif">',
               f'<rect x="0" y="0" width="{w:.0f}" height="{h:.0f}" fill="white" stroke="none"/>']
        tx0, ty0 = px(self.table_x[1], self.table_y[1])
        out.append(f'<rect x="{tx0:.1f}" y="{ty0:.1f}" width="{(self.table_y[1] - self.table_y[0]) * 1000:.1f}" '
                   f'height="{(self.table_x[1] - self.table_x[0]) * 1000:.1f}" fill="none" stroke="#bbb" '
                   'stroke-dasharray="4 3"/>')
        ox, oy = px(0, 0)
        out.append(f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="3" fill="black"/>'
                   f'<line x1="{ox:.1f}" y1="{oy:.1f}" x2="{ox:.1f}" y2="{oy - 30:.1f}" stroke="black"/>'
                   f'<text x="{ox + 4:.1f}" y="{oy - 4:.1f}" font-size="5">base yaw axis, +x up</text>')
        for r in self.rack_cells:
            pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in (px(*p) for p in self.rack_corners(r)))
            cx, cy = px(*r.xy)
            out.append(f'<polygon points="{pts}" fill="none" stroke="#2a6" stroke-width="0.8"/>'
                       f'<text x="{cx:.1f}" y="{cy:.1f}" font-size="6" fill="#2a6" text-anchor="middle">{r.id}</text>')
        for c in self.vial_cells:
            cx, cy = px(*c.xy)
            color = "#c33" if c.held_out else "black"
            out.append(f'<line x1="{cx - 4:.1f}" y1="{cy:.1f}" x2="{cx + 4:.1f}" y2="{cy:.1f}" stroke="{color}"/>'
                       f'<line x1="{cx:.1f}" y1="{cy - 4:.1f}" x2="{cx:.1f}" y2="{cy + 4:.1f}" stroke="{color}"/>'
                       f'<text x="{cx + 2:.1f}" y="{cy - 2:.1f}" font-size="5" fill="{color}">{c.id}</text>')
        out.append(f'<text x="4" y="{h - 4:.0f}" font-size="5">{self.name}: crosses are vial centres (red: '
                   'held out, test only), green squares rack cells. Print at 100%.</text></svg>')
        return "\n".join(out)


def dump_grid(d: dict) -> str:
    """The grid as YAML: notes as a block list, short lists (xy, ranges) inline."""
    head = "# Real table grid for SO-101 vials recording. Generated by so101_real.grid.make_grid().\n"
    notes = yaml.safe_dump({"notes": d["notes"]}, default_flow_style=False, width=1000, sort_keys=False)
    rest = {k: v for k, v in d.items() if k != "notes"}
    return head + notes + yaml.safe_dump(rest, default_flow_style=None, width=118, sort_keys=False)


def make_grid(name: str = "grid_v1") -> dict:
    """The default grid: three rings of vial cells every 10 deg, five rack cells, a third of the cells held out.

    Kept as code so the committed YAML can be regenerated and every cell is checked against the rules above.
    Cells closer than a vial's clearance can't both hold a vial; the schedule skips such pairs.
    """
    g = Grid(name=name, vial_cells=[], rack_cells=[], cap_degs=[0, 45, 90, 135, 180, 225, 270, 315])
    rings = {"A": 0.19, "B": 0.23, "C": 0.27}
    bearings = list(range(70, -71, -10))  # robot's left (+) to right (-): column 1 is the robot's leftmost
    cells = []
    for ri, (ring, r) in enumerate(rings.items()):
        for bi, b in enumerate(bearings):
            xy = (round(r * math.cos(math.radians(b)), 4), round(r * math.sin(math.radians(b)), 4))
            if not any(g.vial_ok(xy, d) for d in g.cap_degs):
                continue
            cells.append({"id": f"{ring}{bi + 1:02d}", "xy": list(xy), "held_out": (ri + bi) % 3 == 0})
    racks = []
    for i, b in enumerate((30, 15, 0, -15, -30)):
        xy = (round(0.255 * math.cos(math.radians(b)), 4), round(0.255 * math.sin(math.radians(b)), 4))
        rack = next((RackCell(f"R{i + 1}", xy, yaw) for yaw in (float(b), 0.0) if g.rack_ok(RackCell("", xy, yaw))),
                    None)
        if rack is None:
            raise ValueError(f"rack cell at {b} deg doesn't fit on the table")
        racks.append({"id": rack.id, "xy": list(rack.xy), "yaw_deg": rack.yaw_deg})
    return {
        "name": name,
        "notes": [
            "Robot frame of the sim layouts: metres, origin on the base yaw axis, +x ahead, +y the robot's left.",
            "table_x / table_y: the sim's table area (x 0.06..0.34, y -0.22..0.22 around the robot root) shifted by "
            "the yaw axis offset (0.023, 0.021).",
            "Vial cells: rings A/B/C at 0.19/0.23/0.27 m, columns 01..15 every 10 deg from the robot's left (+70 deg) "
            "to its right (-70 deg); cells outside the sim's vial area are left out. held_out cells are the real "
            "test cells: never used for train or validation episodes.",
            "Rack cells: 0.255 m from the yaw axis at +30..-30 deg, a side facing the robot where it fits.",
            "cap_degs: where a lying vial's cap may point, degrees from +x towards +y (0 away from the robot).",
            "Generated by so101_real.grid.make_grid(); regenerate with `so101-real grid --write`.",
        ],
        "vial_radius_range": list(g.vial_radius_range),
        "bearing_range": list(g.bearing_range),
        "table_x": list(g.table_x),
        "table_y": list(g.table_y),
        "gap": g.gap,
        "cap_degs": g.cap_degs,
        "rack_cells": racks,
        "vial_cells": cells,
    }
