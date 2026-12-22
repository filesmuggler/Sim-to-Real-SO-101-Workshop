# SPDX-License-Identifier: Apache-2.0
"""Scene manifests: the exact start of every episode of an eval set, written once and checked on every replay.

A manifest freezes the closed-loop episodes of a dataset config's validation or test seed range, so every
checkpoint is evaluated from the same starting conditions. ``scripts/make_scene_manifest.py`` writes it without a
policy: per episode it resets the scene from its seed, lets the vials settle for :data:`WARMUP_STEPS`, picks the
target and instruction like ``--test_plan`` does, and reads the start state back from the scene
(:func:`start_state`). ``lerobot_eval.py --scenes`` replays it: each episode is reset from its seed, and its start
state must match the manifest (:func:`compare`), or the eval stops.

The seed is what makes a scene; the check is what guarantees it is the same scene. A seed makes a different scene
after a change to a randomization range or to the order of the reset events, after an HDRI is added to or removed
from the sky folder, or with other package versions. The check catches all of these on the first episode.

The start state (all in env 0, positions in the env frame, m):

- ``layout``: rack and vial poses, vial states and cap colours, as :func:`utils.eval_scene.scene_layout`
- ``robot_joints``: joint positions (rad), in the robot's joint order
- ``lights``: every light: type, exposure, intensity, colour temperature, HDRI file (name only), pose. A dome
  light is keyed ``/World/<name>`` whether it is the task's one global prim or one per env (``lerobot_eval.py`` and
  the IK agent move it under each env when several run), so a manifest written with one env replays with N.
- ``cameras``: every camera prim: focal length, horizontal aperture, pose
- ``robot_color``: the robot material's colour; ``mat_yaw_deg``: the mat's yaw
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

# Seated height of a rack vial's centre, and its tolerance. A start with a rack vial resting higher (on the rim or on
# another vial) can fall during the trial and doesn't replay the same, so closed-loop scenes with one are skipped.
from .vial_pick_place import SEATED_DZ_M, SEATED_TOL_M

FORMAT = 1
WARMUP_STEPS = 10  # env steps of INITIAL_ACTION before the policy sees the scene (lerobot_eval.py does the same)
INITIAL_ACTION = [-0.2736, -0.6109, -0.0745, 1.5148, -1.6034, -0.1465]  # joint targets (rad) during the warm-up

# Tolerances of compare(): the layout and joints come out of physics (settling vials); the rest is set directly
POS_TOL_M = 0.005
YAW_TOL_DEG = 5.0
JOINT_TOL_RAD = 0.02
VALUE_TOL = 1e-4  # lights, cameras, colours: relative, at least this absolute


ROBOT_SHADER = "/Looks/material_a_3d_printed/Shader"  # as mdp.resets.randomize_robot_color


class SceneMismatch(RuntimeError):
    """A replayed scene doesn't start as its manifest says: the eval would not be comparable."""

    EXIT_CODE = 3  # lerobot_eval.py exits with it, so a script running evals can tell


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def _r(x, n=6):
    return round(float(x), n)


def _pose(prim, origin) -> dict:
    """World pose of a prim relative to the env origin: position (m) and xyzw quaternion with w >= 0."""
    from pxr import Usd, UsdGeom

    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    p = m.ExtractTranslation()
    q = m.RemoveScaleShear().ExtractRotationQuat()
    w, (x, y, z) = q.GetReal(), q.GetImaginary()
    s = -1.0 if w < 0 else 1.0
    return {"pos": [_r(p[i] - origin[i]) for i in range(3)], "quat_xyzw": [_r(s * v) for v in (x, y, z, w)]}


def _attr(prim, name):
    a = prim.GetAttribute(name)
    return a.Get() if a and a.IsValid() and a.HasValue() else None


def _roots(stage, env_id: int):
    """The env's own prims, then the global prims outside /World/envs (e.g. a global dome light)."""
    yield f"/World/envs/env_{env_id}", stage.GetPrimAtPath(f"/World/envs/env_{env_id}")
    world = stage.GetPrimAtPath("/World")
    for p in (world.GetChildren() if world.IsValid() else []):
        if p.GetName() != "envs":
            yield None, p


def unseated_rack_vials(start: dict) -> list[str]:
    """Vials that count as in the rack but aren't seated in a slot, as 'name +dz m' (empty if all are seated)."""
    layout = start["layout"]
    rack_z = layout["rack"]["z"]
    return [f"{v['name']} {v['z'] - rack_z - SEATED_DZ_M:+.3f} m" for v in layout["vials"]
            if v["state"] == "in_rack" and v["z"] - rack_z > SEATED_DZ_M + SEATED_TOL_M]


def start_state(env, env_id: int = 0) -> dict:
    """What the policy sees when it first looks at the scene (see the module docstring)."""
    import isaaclab.sim as sim_utils
    from pxr import Usd, UsdGeom, UsdLux

    from sim_to_real_so101.mdp.resets import _env_prim_path
    from sim_to_real_so101.utils.eval_scene import scene_layout

    u = env.unwrapped
    stage = sim_utils.get_current_stage()
    origin = [float(v) for v in _t(u.scene.env_origins)[env_id].cpu()]
    zero = [0.0, 0.0, 0.0]
    lights, cameras = {}, {}
    for env_root, root in _roots(stage, env_id):
        if not root.IsValid():
            continue
        for prim in Usd.PrimRange(root):
            path = str(prim.GetPath())
            key = path.replace(env_root, "{ENV}", 1) if env_root else path
            if env_root and prim.GetTypeName() == "DomeLight":  # a per-env copy of the task's global dome
                key = f"/World/{prim.GetName()}"
            if prim.HasAPI(UsdLux.LightAPI):
                tex = _attr(prim, "inputs:texture:file")
                lights[key] = {
                    "type": prim.GetTypeName(),
                    "exposure": _attr(prim, "inputs:exposure"),
                    "intensity": _attr(prim, "inputs:intensity"),
                    "color_temperature": _attr(prim, "inputs:colorTemperature"),
                    "texture": os.path.basename(tex.path) if tex is not None and tex.path else None,
                    **_pose(prim, origin if env_root else zero),
                }
            elif prim.IsA(UsdGeom.Camera):
                cameras[key] = {"focal_length": _attr(prim, "focalLength"),
                                "horizontal_aperture": _attr(prim, "horizontalAperture"),
                                **_pose(prim, origin)}
    for d in (*lights.values(), *cameras.values()):
        for k, v in d.items():
            if isinstance(v, float):
                d[k] = _r(v)

    robot_color = mat_yaw = None
    names = list(u.scene.keys())
    if "robot" in names:
        shader = stage.GetPrimAtPath(_env_prim_path(u.scene["robot"].cfg.prim_path, env_id) + ROBOT_SHADER)
        c = _attr(shader, "inputs:diffuse_color_constant") if shader.IsValid() else None
        robot_color = None if c is None else [_r(v, 4) for v in c]
    if "mat" in names:
        prim = stage.GetPrimAtPath(_env_prim_path(u.scene["mat"].cfg.prim_path, env_id))
        if prim.IsValid():
            x, y, z, w = _pose(prim, origin)["quat_xyzw"]
            mat_yaw = round(math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))), 3)
    robot = u.scene["robot"] if "robot" in names else None
    return {
        "layout": scene_layout(u, env_id),
        "robot_joints": None if robot is None else [_r(v, 4) for v in _t(robot.data.joint_pos)[env_id].cpu()],
        "lights": lights,
        "cameras": cameras,
        "robot_color": robot_color,
        "mat_yaw_deg": mat_yaw,
    }


def _tol(path: tuple) -> float | None:
    """Absolute tolerance for a number at this path in the start state; None: relative VALUE_TOL."""
    if path[0] == "layout":
        return YAW_TOL_DEG if path[-1] == "yaw_deg" else POS_TOL_M
    if path[0] == "robot_joints":
        return JOINT_TOL_RAD
    return None


def compare(expected, actual, path: tuple = ()) -> list[str]:
    """Differences between two start states, one line each ("lights.{ENV}/...exposure: -1.2 != 0.4")."""
    where = ".".join(str(p) for p in path) or "start"
    if isinstance(expected, dict) and isinstance(actual, dict):
        out = []
        upright = expected.get("state") not in (None, "lying")  # a standing vial's heading is noise around 0 tilt
        for k in sorted(set(expected) | set(actual), key=str):
            if k == "frame" or (k == "yaw_deg" and upright):
                continue
            if k not in actual:
                out.append(f"{where}.{k}: missing now")
            elif k not in expected:
                out.append(f"{where}.{k}: not in the manifest")
            else:
                out += compare(expected[k], actual[k], (*path, k))
        return out
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [f"{where}: {len(expected)} items in the manifest, {len(actual)} now"]
        return [d for i, (e, a) in enumerate(zip(expected, actual)) for d in compare(e, a, (*path, i))]
    num = (int, float)
    if isinstance(expected, num) and isinstance(actual, num) and not isinstance(expected, bool):
        tol = _tol(path)
        tol = tol if tol is not None else max(VALUE_TOL, VALUE_TOL * abs(expected))
        return [] if abs(expected - actual) <= tol else [f"{where}: {expected} != {actual}"]
    return [] if expected == actual else [f"{where}: {expected!r} != {actual!r}"]


def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (str, int, float, bool)) or v is None:
        return os.path.basename(v) if isinstance(v, str) and os.path.isabs(v) else v
    if callable(v):
        return f"{getattr(v, '__module__', '')}.{getattr(v, '__qualname__', repr(v))}"
    if hasattr(v, "name"):  # SceneEntityCfg
        return {"name": v.name, **({"body_names": _jsonable(v.body_names)} if getattr(v, "body_names", None) else {})}
    return repr(v)


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def fingerprint(env_cfg, task: str) -> dict:
    """What makes a scene from a seed: the task, its reset events (function and parameters, in order), the HDRI
    files, the physics step, code and package versions. A manifest replayed under a different fingerprint is
    reported, and its episodes' start states are what decides."""
    from sim_to_real_so101.utils.run_info import code_version, package_versions

    events, hdri = [], set()
    for name, term in vars(env_cfg.events).items():
        if term is None or not hasattr(term, "func"):
            continue
        params = dict(term.params or {})
        root = params.get("textures_root")
        if root and os.path.isdir(root):
            hdri |= {(f, os.path.getsize(os.path.join(root, f))) for f in os.listdir(root) if f.endswith(".exr")}
        events.append({"name": name, "mode": term.mode, "func": _jsonable(term.func), "params": _jsonable(params)})
    hdri = sorted(hdri)
    return {
        "task": task,
        "events_sha256": _sha(events),
        "events": events,
        "hdri_files": len(hdri),
        "hdri_sha256": _sha(hdri),
        "sim_dt": env_cfg.sim.dt,
        "decimation": env_cfg.decimation,
        "code_version": code_version(),
        "versions": package_versions(),
    }


def fingerprint_diffs(manifest_fp: dict, now: dict) -> list[str]:
    """Fingerprint fields that differ (the events by name, not by their whole list)."""
    out = []
    for k in ("task", "events_sha256", "hdri_files", "hdri_sha256", "sim_dt", "decimation", "code_version", "versions"):
        if manifest_fp.get(k) != now.get(k):
            if k == "events_sha256":
                old = {e["name"]: e for e in manifest_fp.get("events", [])}
                new = {e["name"]: e for e in now.get("events", [])}
                changed = sorted(n for n in set(old) | set(new) if old.get(n) != new.get(n))
                order = [e["name"] for e in manifest_fp.get("events", [])] != [e["name"] for e in now.get("events", [])]
                out.append(f"reset events changed: {', '.join(changed) or '-'}" + ("; order changed" if order else ""))
            elif k != "events":
                out.append(f"{k}: {manifest_fp.get(k)} -> {now.get(k)}")
    return out


def load(path) -> dict:
    """A manifest, with ``_sha256`` (of the file's bytes) and ``_file`` (its name) added."""
    raw = Path(path).read_bytes()
    m = json.loads(raw)
    if m.get("kind") != "scene_manifest" or m.get("format") != FORMAT:
        raise SystemExit(f"[SCENES] {path}: not a scene manifest of format {FORMAT}")
    m["_sha256"] = hashlib.sha256(raw).hexdigest()
    m["_file"] = Path(path).name
    return m


def summary(m: dict) -> dict:
    """The manifest's identity, for run records and cards."""
    return {"file": m.get("_file"), "sha256": m.get("_sha256"), "name": m.get("name"), "split": m.get("split"),
            "dataset": m.get("config", {}).get("dataset"), "first_scene": m.get("first_scene", 0),
            "first_scene_seed": m.get("first_scene_seed"),
            "episodes": len(m.get("episodes", [])), "created_utc": m.get("created_utc"),
            "code_version": m.get("fingerprint", {}).get("code_version")}
