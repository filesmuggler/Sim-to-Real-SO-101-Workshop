# SPDX-License-Identifier: Apache-2.0
"""Scene layout of the vials-to-rack tasks, for documenting episodes (where everything started and ended).

``frame="env"`` (default): positions in the env frame, in metres: +x away from the robot over the table, +y to
the robot's left, z up from the env origin. ``frame="robot"``: the same axes, with the origin on the arm's base
yaw axis (the robot is never turned in these tasks), and per object its distance from that axis (``dist``, m)
and bearing around it (``bearing_deg``: 0 straight ahead, + towards the robot's left). Yaw is in degrees around
+z (0 = +x).
"""
from __future__ import annotations

import math

import torch

from .vial_pick_place import RACK_SIZE, VIAL_CENTRE_Z, D, _T


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def _cap_color(env, name: str, env_id: int) -> str | None:
    """Closest VIAL_CAP_COLORS name to the vial's cap shader colour (None if it can't be read)."""
    import isaaclab.sim as sim_utils

    from sim_to_real_so101.mdp.resets import VIAL_CAP_COLORS, _env_prim_path

    try:
        path = _env_prim_path(env.scene[name].cfg.prim_path, env_id) + "/Looks/Vial_cap/Shader"
    except ValueError:
        return None
    prim = sim_utils.get_current_stage().GetPrimAtPath(path)
    attr = prim.GetAttribute("inputs:diffuse_color_constant") if prim.IsValid() else None
    c = attr.Get() if attr else None
    if c is None:
        return None
    return min(VIAL_CAP_COLORS, key=lambda k: sum((a - b) ** 2 for a, b in zip(VIAL_CAP_COLORS[k], c)))


# The base's yaw axis sits this far from the robot's root in x and y (SO-101 USD; as in mdp/resets.py)
YAW_AXIS_OFFSET = (0.023, 0.021)


def robot_yaw_axis_xy(env, env_id: int = 0) -> tuple[float, float]:
    """The arm's base yaw axis, in the env frame (m)."""
    origin = _t(env.scene.env_origins)[env_id].cpu()
    root = _t(env.scene["robot"].data.root_pos_w)[env_id].cpu() - origin
    return float(root[0]) + YAW_AXIS_OFFSET[0], float(root[1]) + YAW_AXIS_OFFSET[1]


def to_robot_frame(layout: dict, axis_xy: tuple[float, float]) -> dict:
    """An env-frame layout (from :func:`scene_layout`) in the robot frame (see the module docstring)."""
    ax, ay = axis_xy

    def move(o):
        if o is None:
            return None
        x, y = o["xy"][0] - ax, o["xy"][1] - ay
        return {**o, "xy": [round(x, 4), round(y, 4)], "dist": round(math.hypot(x, y), 4),
                "bearing_deg": round(math.degrees(math.atan2(y, x)), 1)}

    return {**layout, "frame": "robot (m): origin on the base yaw axis, +x ahead, +y robot's left",
            "robot_base": None if layout.get("robot_base") is None else
            {"xy": [round(layout["robot_base"]["xy"][0] - ax, 4), round(layout["robot_base"]["xy"][1] - ay, 4)]},
            "rack": move(layout.get("rack")), "vials": [move(v) for v in layout["vials"]]}


def scene_layout(env, env_id: int = 0, frame: str = "env") -> dict:
    """Rack and vial poses of one env: {"rack": {...} | None, "vials": [{...}, ...]}.

    rack: ``name``, ``xy`` (centre of its square footprint), ``z`` (origin), ``yaw_deg``.
    vial: ``name``, ``xy`` and ``z`` (centre of the vial), ``state`` ("in_rack", "lying", "standing", "other"),
    ``yaw_deg`` (heading of the vial's long axis, cap end; meaningful when lying), ``cap`` (cap colour).
    """
    origin = _t(env.scene.env_origins)[env_id].to(D).cpu()
    names = list(env.scene.keys())
    rack_name = next((n for n in names if n.startswith("rack")), None)
    R = _T(_t(env.scene[rack_name].data.root_pose_w)[env_id].cpu()) if rack_name else None

    rack = None
    if R is not None:
        centre = R[:3, :3] @ torch.tensor([RACK_SIZE / 2, RACK_SIZE / 2, 0.0], dtype=D) + R[:3, 3] - origin
        rack = {"name": rack_name, "xy": [round(float(centre[0]), 4), round(float(centre[1]), 4)],
                "z": round(float(R[2, 3] - origin[2]), 4),
                "yaw_deg": round(math.degrees(math.atan2(float(R[1, 0]), float(R[0, 0]))), 1)}

    vials = []
    for n in sorted(x for x in names if x.startswith("vial")):
        V = _T(_t(env.scene[n].data.root_pose_w)[env_id].cpu())
        axis = V[:3, 2]  # vial long axis (body +z, towards the cap)
        c = V[:3, :3] @ torch.tensor([0.0, 0.0, VIAL_CENTRE_Z], dtype=D) + V[:3, 3] - origin
        state = "other"
        if R is not None and abs(float(axis[2])) >= 0.9:
            p = R[:3, :3].T @ (V[:3, 3] - R[:3, 3])
            if 0 < float(p[0]) < RACK_SIZE and 0 < float(p[1]) < RACK_SIZE and float(p[2]) < 0.1:
                state = "in_rack"
        if state == "other":
            if abs(float(axis[2])) < 0.3 and float(V[2, 3] - origin[2]) < 0.08:
                state = "lying"
            elif abs(float(axis[2])) > 0.9:
                state = "standing"
        vials.append({"name": n, "xy": [round(float(c[0]), 4), round(float(c[1]), 4)], "z": round(float(c[2]), 4),
                      "state": state, "yaw_deg": round(math.degrees(math.atan2(float(axis[1]), float(axis[0]))), 1),
                      "cap": _cap_color(env, n, env_id)})
    robot = None
    if "robot" in names:
        B = _T(_t(env.scene["robot"].data.root_pose_w)[env_id].cpu())
        robot = {"xy": [round(float(B[0, 3] - origin[0]), 4), round(float(B[1, 3] - origin[1]), 4)]}
    layout = {"frame": "env (m): +x away from the robot, +y robot's left", "robot_base": robot, "rack": rack,
              "vials": vials}
    if frame == "robot":
        return to_robot_frame(layout, robot_yaw_axis_xy(env, env_id))
    if frame != "env":
        raise ValueError(f"frame must be env or robot, not {frame!r}")
    return layout
