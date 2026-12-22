"""Scripted IK pick-and-place of vials into the rack (Vials-To-Rack tasks).

The controller reads privileged sim state (vial, rack and gripper poses), plans with
:class:`SO101Kinematics`, and returns absolute joint-position actions for the
``JointPositionActionCfg`` the tasks use, so it can stand in for the leader arm.

Why it works the way it does (5-DOF arm):

* A rigid grasp keeps the angle between the gripper's approach axis and the vial axis.
  The vials lie on their side and must end up standing in a slot, so the only grasp that
  allows a cap-up insert with the gripper pointing down or sideways is a *straight-down*
  grasp. The insert is then done with the gripper horizontal.
* Straight-down grasps don't reach the far vials. Those are first picked with a tilted
  grasp, set down lying radially near the robot, and re-picked straight down (a regrasp).
* The sim arm sags under gravity (low P gains), so a slow integral term on the joint
  targets removes the steady-state error, and the insert is corrected using the vial's
  measured pose in the hand.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch

from .so101_kinematics import AxisTarget, SO101Kinematics, _box_points, _box_sdf, pose_to_T

D = torch.float64
UP = torch.tensor([0.0, 0.0, 1.0], dtype=D)

# Vial geometry (Vial_opaque.usda, metres, vial root frame, +z towards the cap).
VIAL_BOTTOM_Z = -0.017
VIAL_CENTRE_Z = 0.041
VIAL_BODY_RADIUS = 0.0157
VIAL_TOP_Z = 0.0995  # cap top (collider extent)
VIAL_RADIUS = 0.017  # collider radius (cap included)
# Rack geometry (Vial_rack_simple.usda, rack root frame).
RACK_SIZE = 0.12
RACK_TOP_Z = 0.073
RACK_BOTTOM_Z = -0.006  # collider extent
# A vial seated in a slot has its centre this far above the rack's root (0.0567-0.0569 m for every rack vial of
# so101_vials_act_v1 and so101_vials_lang_big_v1 except two left on the rim). One resting on the rim or on another
# vial sits higher: it isn't placed (a demo or eval success), can fall later, and doesn't replay the same.
SEATED_DZ_M = 0.0568
SEATED_TOL_M = 0.003

# A joint-space move may get this much deeper into the scene margin than its start or end pose already is.
SCENE_TOL = 0.001
# Extra tool height tried for the up-over-down detour around the rack and vials (m, above the higher end).
DETOUR_DZ = (0.03, 0.06, 0.09, 0.12, 0.16, 0.20)

# Deepest modelled tool-vs-arm penetration (gripper + camera mount boxes vs base/shoulder/upper/fore-arm
# boxes, see SO101Kinematics.collision_residual) that still counts as collision-free. The IK keeps a 5 mm margin.
SELF_COLLISION_TOL = 0.001

JAW_OPEN = 0.40
JAW_WIDE = 0.55
JAW_CLOSED = -0.17

# Gripper-frame points on the underside of the gripper when it is horizontal with +y up
# (wrist-roll housing and jaw body). Used to keep the gripper above the rack while inserting.
GRIPPER_UNDERSIDE_Y = -0.028

# Regrasp spots: vial centre distance from the base's yaw axis (m) and bearing from +x (rad), and the minimum
# distance from a candidate's axis to the other vials' axes and to the rack's footprint.
REGRASP_RADII = (0.09, 0.11, 0.13, 0.15, 0.17, 0.19, 0.21)
REGRASP_BEARINGS = tuple(i * 0.1 for i in range(-14, 15))
REGRASP_CLEARANCE = 0.05


class TransferTimeout(Exception):
    """Raised into the motion generator when one pick-and-place attempt runs past its time budget."""


@dataclass
class PickPlaceCfg:
    grasp_s: float = 0.062  # straight-down grasp point, distance from vial root towards the cap
    direct_grasp_s: tuple = (0.062, 0.052, 0.044)  # tried in order when picking without a regrasp
    fixed_finger_gap: float = 0.004  # aim the vial this far off the fixed finger, the jaw closes the gap
    hover_dz: float = 0.045  # pre-grasp height above the grasp point
    lift_z: float = 0.17  # TCP height after a straight-down grasp
    insert_hover: float = 0.02  # vial bottom height above the rack top before the insert
    insert_depth: float = 0.035  # vial bottom depth below the rack top when released
    rack_clearance: float = 0.006  # gripper underside above the rack top
    tilts_deg: tuple = (25.0, 35.0, 45.0, 15.0, 55.0)  # tilted-grasp approach angles, from vertical
    integral_gain: float = 0.04  # per step, joint-space sag compensation
    integral_limit: float = 0.15  # rad
    ik_iters_track: int = 12
    max_attempts: int = 3  # pick-and-place attempts per vial before giving up on it
    max_attempt_s: float = 120.0  # sim seconds per attempt before it is aborted (stall guard, not a deadline)
    # joint-space moves keep the gripper, camera mount, upper arm, forearm and held vial this far from the rack
    # and the other vials, going up, over and down when the straight move doesn't (off: the old behaviour)
    avoid_scene: bool = True
    scene_margin: float = 0.01
    # a recorded episode in which the rack shifts or turns more than this is discarded (something hit it)
    rack_moved_tol: float = 0.003  # m, horizontal
    rack_turned_tol_deg: float = 2.0
    # which vial to move next: "heuristic" (straight-down-pickable ones first, then the closest) or "random"
    # (uniform over the vials left, so a dataset's target isn't predictable from the layout). A controller given a
    # target_fn asks it instead (see VialPickPlaceController).
    target_order: str = "heuristic"
    target_seed: int | None = None  # seed of the "random" order (plus the env id); None: not reproducible
    # after placing a vial, move back to the home pose and hold before the vial's episode ends, so every recorded
    # episode starts and ends at home (off: the episode ends at lift-off above the rack, the old behaviour)
    return_home: bool = True
    home_hold_s: float = 0.5
    # attach a scene snapshot (see VialPickPlaceController.scene_snapshot) to the "phase" events, for language labels
    describe_scene: bool = False
    label_camera: str = "camera_external_D455"  # the camera whose image left/right the snapshot reports
    verbose: bool = True


def _smooth(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def _T(pose7: torch.Tensor) -> torch.Tensor:
    return pose_to_T(pose7[None, :3].to(D), pose7[None, 3:7].to(D))[0]


class VialPickPlaceController:
    """Generator-driven state machine. Call :meth:`reset` after ``env.reset()``, then
    :meth:`step` once per ``env.step`` to get the next action (shape ``(1, 6)``).

    ``target_fn(controller, candidates)`` chooses the vials from outside (a dataset generator): it is called
    before each new vial with the names of the vials lying on the table that can be tried now, and returns the
    one to move, optionally with a dict that is attached to the vial's ``("start", ...)`` event (for example
    the requested instruction), None to end the scene, or "wait" to hold still and be asked again 0.5 s later. The controller moves exactly that vial. If the vial
    can't be moved (out of reach, no free spot for its regrasp, or not placed after ``max_attempts``), its
    episode is discarded and ``target_fn`` is asked again.
    """

    def __init__(self, env, vials=("vial_1", "vial_2", "vial_3"), rack="rack_left", cfg: PickPlaceCfg | None = None,
                 max_vials: int | None = None, env_id: int = 0, target_fn=None):
        import isaaclab.sim as sim_utils

        self.env = env.unwrapped
        self.env_id = env_id  # which of the env's parallel environments this controller drives
        self.cfg = cfg or PickPlaceCfg()
        self.vial_names = list(vials)
        self.rack_name = rack
        self.max_vials = max_vials
        self.target_fn = target_fn
        self.scene_seed: int | None = None
        seed = None if self.cfg.target_seed is None else self.cfg.target_seed + env_id
        self._rng = random.Random(seed)  # target choice with cfg.target_order == "random"
        self.robot = self.env.scene["robot"]
        self.device = self.env.device
        stage = sim_utils.get_current_stage()
        robot_path = sim_utils.find_matching_prims(self.robot.cfg.prim_path)[0].GetPath().pathString
        self.kin = SO101Kinematics.from_stage(stage, robot_path)
        self.gripper_idx = self.robot.body_names.index("gripper")
        self.slots_local = self._read_slots(stage)
        cm = self.kin.collision
        if self.env_id == 0:
            self._log("self-collision boxes (centre, size mm): tool " + ", ".join(
                f"{(c*1000).numpy().round(0).tolist()} {(2*h*1000).numpy().round(0).tolist()}" for c, h in cm.tool_boxes)
                + " | links " + ", ".join(f"#{i} {(2*h*1000).numpy().round(0).tolist()}" for i, c, h in cm.link_boxes))
        # points checked against the rack and the vials: the gripper's and the moving jaw's collider meshes (boxes
        # fitted to slices of each mesh: one box around the whole L-shaped gripper is up to 6 cm too big), the
        # upper-arm and forearm boxes (their link frames), and the held vial's collider surface (vial frame)
        self._tool_pts, self._jaw_pts, self._jaw_joint = self._read_tool_points(stage, robot_path)
        self._link_pts = [(i, _box_points(c, h, 5)) for i, c, h in cm.link_boxes if i >= 1]
        z, a = torch.meshgrid(torch.linspace(VIAL_BOTTOM_Z, VIAL_TOP_Z, 7, dtype=D),
                              torch.linspace(0, 2 * math.pi, 9, dtype=D)[:-1], indexing="ij")
        ring = torch.stack([VIAL_RADIUS * torch.cos(a), VIAL_RADIUS * torch.sin(a), z], -1).reshape(-1, 3)
        caps = torch.tensor([[0.0, 0.0, VIAL_BOTTOM_Z], [0.0, 0.0, VIAL_TOP_Z]], dtype=D)
        self._vial_pts = torch.cat([ring, caps])
        rack_lo = torch.tensor([0.0, 0.0, RACK_BOTTOM_Z], dtype=D)
        rack_hi = torch.tensor([RACK_SIZE, RACK_SIZE, RACK_TOP_Z], dtype=D)
        self._rack_box = ((rack_hi + rack_lo) / 2, (rack_hi - rack_lo) / 2)
        self.q_home = self._safe_home(self._t(self.robot.data.default_joint_pos)[self.env_id, :5].to(D).cpu())
        self.reset()

    @staticmethod
    def _read_tool_points(stage, robot_path, slices=4, spacing=0.012):
        """Points on the gripper's colliders (gripper frame) and the moving jaw's (jaw frame), and the jaw joint
        (localPos0/Rot0 in the gripper frame, localPos1/Rot1 in the jaw frame, as 4x4s). Each collider mesh is
        cut into ``slices`` along its longest side; each slice's box is sampled every ``spacing`` metres."""
        import numpy as np
        from pxr import Usd, UsdGeom, UsdPhysics

        t = Usd.TimeCode.Default()

        def body_points(body):
            bprim = stage.GetPrimAtPath(f"{robot_path}/{body}")
            to_body = np.array(UsdGeom.Xformable(bprim).ComputeLocalToWorldTransform(t).GetInverse())
            out = []
            for p in Usd.PrimRange(stage.GetPrimAtPath(f"{robot_path}/{body}/collisions"), Usd.TraverseInstanceProxies()):
                if not p.IsA(UsdGeom.Mesh):
                    continue
                v = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get(), dtype=np.float64)
                if len(v) == 0:
                    continue
                M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(t)) @ to_body  # row-vector convention
                v = np.c_[v, np.ones(len(v))] @ M
                v = torch.tensor(v[:, :3], dtype=D)
                lo, hi = v.min(0).values, v.max(0).values
                ax = int(torch.argmax(hi - lo))
                edges = torch.linspace(float(lo[ax]), float(hi[ax]), slices + 1, dtype=D)
                for k in range(slices):
                    s = v[(v[:, ax] >= edges[k] - 1e-9) & (v[:, ax] <= edges[k + 1] + 1e-9)]
                    if len(s) == 0:
                        continue
                    blo, bhi = s.min(0).values, s.max(0).values
                    blo[ax], bhi[ax] = edges[k], edges[k + 1]
                    n = [max(2, int(math.ceil(float(bhi[i] - blo[i]) / spacing)) + 1) for i in range(3)]
                    g = torch.meshgrid(*[torch.linspace(float(blo[i]), float(bhi[i]), n[i], dtype=D) for i in range(3)],
                                       indexing="ij")
                    out.append(torch.stack(g, -1).reshape(-1, 3))
            return torch.cat(out)

        def xf(pos, rot):  # as SO101Kinematics.from_stage reads the arm joints
            return pose_to_T(torch.tensor([list(pos)], dtype=D), torch.tensor([[*rot.GetImaginary(), rot.GetReal()]], dtype=D))[0]

        jaw = next(UsdPhysics.RevoluteJoint(p) for p in Usd.PrimRange(stage.GetPrimAtPath(robot_path), Usd.TraverseInstanceProxies())
                   if p.IsA(UsdPhysics.RevoluteJoint) and p.GetName() == "Jaw")
        if jaw.GetAxisAttr().Get() != "Z":
            raise ValueError("Jaw: expected a z-axis revolute joint")
        joint = (xf(jaw.GetLocalPos0Attr().Get(), jaw.GetLocalRot0Attr().Get()),
                 xf(jaw.GetLocalPos1Attr().Get(), jaw.GetLocalRot1Attr().Get()))
        return body_points("gripper"), body_points("jaw"), joint

    def _jaw_T(self, jaw: float) -> torch.Tensor:
        """The moving jaw's body frame in the gripper frame at jaw angle ``jaw``."""
        c, s = math.cos(jaw), math.sin(jaw)
        Rz = torch.tensor([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=D)
        T0, T1 = self._jaw_joint
        return T0 @ Rz @ torch.linalg.inv(T1)

    def _safe_home(self, q_default):
        """The env's default pose, or the closest variant of it whose tool clears the arm."""
        base = self._base_T()
        d = float(self.kin.collision_depth(q_default[None], base)[0])
        if d < SELF_COLLISION_TOL:
            return q_default
        candidates = []
        for droll in (math.pi, math.pi / 2, -math.pi / 2):
            q = q_default.clone()
            q[4] = (q[4] + droll + math.pi) % (2 * math.pi) - math.pi
            candidates.append(q)
        for wrist in (1.2, 0.9, 0.6):
            q = q_default.clone()
            q[3] = wrist
            candidates.append(q)
        for q in candidates:
            q = torch.clamp(q, self.kin.q_lower, self.kin.q_upper)
            if float(self.kin.collision_depth(q[None], base)[0]) < SELF_COLLISION_TOL:
                self._log(f"default pose puts the tool {d*1000:.0f} mm into the arm; using home {q.numpy().round(2).tolist()}")
                return q
        self._log(f"default pose puts the tool {d*1000:.0f} mm into the arm and no nearby variant clears it")
        return q_default

    # ------------------------------------------------------------------ sim state helpers
    @staticmethod
    def _t(x):
        return x.torch if hasattr(x, "torch") else x

    def _read_slots(self, stage):
        """Slot centres (x, y) in the rack body frame, from the rack's ``top_*`` marker prims."""
        import isaaclab.sim as sim_utils
        from pxr import Usd, UsdGeom

        rack_path = sim_utils.find_matching_prims(self.env.scene[self.rack_name].cfg.prim_path)[0].GetPath()
        slots = []
        for prim in Usd.PrimRange(stage.GetPrimAtPath(rack_path)):
            if prim.GetName().startswith("top_"):
                M = UsdGeom.Xformable(prim).GetLocalTransformation()
                t = M.ExtractTranslation()
                slots.append((prim.GetName(), (t[0], t[1])))
        slots.sort()
        return torch.tensor([s[1] for s in slots], dtype=D)

    def _q(self) -> torch.Tensor:
        return self._t(self.robot.data.joint_pos)[self.env_id, :5].to(D).cpu()

    def _base_T(self) -> torch.Tensor:
        return _T(self._t(self.robot.data.root_pose_w)[self.env_id].cpu())[None]

    def _gripper_T(self) -> torch.Tensor:
        return _T(self._t(self.robot.data.body_pose_w)[self.env_id, self.gripper_idx].cpu())

    def _vial_T(self, name) -> torch.Tensor:
        return _T(self._t(self.env.scene[name].data.root_pose_w)[self.env_id].cpu())

    def _rack_T(self) -> torch.Tensor:
        return _T(self._t(self.env.scene[self.rack_name].data.root_pose_w)[self.env_id].cpu())

    def _slots_w(self) -> torch.Tensor:
        R = self._rack_T()
        local = torch.cat([self.slots_local, torch.zeros(len(self.slots_local), 1, dtype=D)], 1)
        return (R[:3, :3] @ local.T).T + R[:3, 3]

    def _rack_top_z(self) -> float:
        R = self._rack_T()
        return float(R[2, 3] + RACK_TOP_Z * R[2, 2])

    def _yaw_axis(self) -> torch.Tensor:
        _, axes, origins = self.kin.forward(self._q()[None], self._base_T())
        return origins[0, 0]

    def _in_rack(self, name) -> bool:
        """Seated in a slot: upright, its root inside the rack's footprint and its centre at most SEATED_TOL_M above
        the seated height. A vial standing on the rim or on another vial is not in the rack."""
        V = self._vial_T(name)
        if V[2, 2].abs() < 0.9:
            return False
        R = self._rack_T()
        p = R[:3, :3].T @ (V[:3, 3] - R[:3, 3])
        c = R[:3, :3].T @ (V[:3, :3] @ torch.tensor([0.0, 0.0, VIAL_CENTRE_Z], dtype=D) + V[:3, 3] - R[:3, 3])
        return bool((p[0] > 0) & (p[0] < RACK_SIZE) & (p[1] > 0) & (p[1] < RACK_SIZE)
                    & (c[2] < SEATED_DZ_M + SEATED_TOL_M))

    def _log(self, msg):
        self._last_log = msg
        if self.cfg.verbose:
            tag = f" env{self.env_id}" if self.env.num_envs > 1 else ""
            print(f"[PICKPLACE{tag}] {msg}", flush=True)

    # ------------------------------------------------------------------ public API
    def reset(self, scene_seed: int | None = None):
        """Start a new scene (after its env was reset). With ``scene_seed``, the "random" target order restarts
        from it, so a scene's targets don't depend on the scenes before it."""
        if scene_seed is not None:
            self._rng = random.Random(scene_seed)
        self.scene_seed = scene_seed
        self._request: dict | None = None  # what target_fn attached to the current vial
        self.q_cmd = None
        self.jaw_cmd = JAW_CLOSED
        self.bias = torch.zeros(5, dtype=D)
        self.reserved_slots: set[int] = set()
        self.placed: list[str] = []
        self.failed: list[str] = []  # vials given up on; the reason is in self.skipped
        self.skipped: dict[str, str] = {}
        self.attempts: dict[str, int] = {}
        # Per-vial episode boundaries for dataset recording, consumed by the caller after each step:
        # ("start", vial, info) when a vial's first attempt begins (info: pick_index, the number of vials placed
        # in this scene before it; vials_off_rack; request, what target_fn attached), ("success", vial, info) once
        # it is placed (and, with cfg.return_home, the arm is back home; info: attempts), ("discard", vial, reason)
        # when it is given up on after an attempt. Retries stay in the episode.
        # Inside an episode, ("phase", vial, "reorient", scene) as the regrasp (tilted pick and set-down) begins and
        # ("phase", vial, "place", scene) as the straight-down pick and insert begins; the recorder can label them
        # apart. scene is a scene_snapshot() with cfg.describe_scene, else None.
        self.events: list[tuple] = []
        self._episode: str | None = None  # vial whose episode is open (between its "start" and "success"/"discard")
        self._rack_ref: torch.Tensor | None = None  # rack pose when that episode started
        self.rack_hits = 0  # episodes discarded because the rack moved
        self.max_rack_shift = (0.0, 0.0)  # largest rack shift (m, deg) seen during an open episode
        self._episode_shift = (0.0, 0.0)  # the same, for the open episode
        self._held: str | None = None  # vial in the hand, carried along in the scene checks
        self._inserting = False  # the rack monitor ignores the insert's own small drift (descent to lift-off)
        self.bad_slots: dict[str, set] = {}
        self._deferred: set[str] = set()  # vials that found no regrasp spot; retried after another vial is placed
        self._fail_kind: str | None = None
        self._retry: str | None = None
        self._in_attempt = False
        self._attempt_steps = 0
        self.done = False
        self.max_self_penetration = 0.0
        self._last_log = "start"
        self._stage = "start"
        self._steps = 0
        self._gen = self._run()

    def step(self) -> torch.Tensor:
        q_meas = self._q()
        if self.q_cmd is None:
            self.q_cmd = q_meas.clone()
        if self._in_attempt:
            self._attempt_steps += 1
        try:
            if self._in_attempt and self._attempt_steps * self.env.step_dt > self.cfg.max_attempt_s:
                self._in_attempt = False
                q_plan, jaw = self._gen.throw(TransferTimeout())
            else:
                q_plan, jaw = next(self._gen)
            self.q_cmd, self.jaw_cmd = q_plan.clone(), jaw
        except StopIteration:
            self.done = True
        if self._episode is not None and not self._inserting and self._steps % 3 == 0:
            self._check_rack()
        # integral sag compensation on the arm joints
        self.bias = (self.bias + self.cfg.integral_gain * (self.q_cmd - q_meas)).clamp(
            -self.cfg.integral_limit, self.cfg.integral_limit
        )
        # bookkeeping: deepest modelled tool-vs-arm penetration actually reached (measured joints)
        self._steps += 1
        if self._steps > 120:  # after the arm has left the env's reset pose
            depth = float(self.kin.collision_depth(q_meas[None], self._base_T())[0])
            if depth > 0.004 and depth > self.max_self_penetration + 0.002:
                planned = float(self.kin.collision_depth(self.q_cmd[None], self._base_T())[0])
                self._log(f"warning: tool {depth*1000:.1f} mm into the arm's collision boxes (planned {planned*1000:.1f} mm) "
                          f"during {self._stage}, after: {self._last_log}")
            self.max_self_penetration = max(self.max_self_penetration, depth)
        q_out = torch.clamp(self.q_cmd + self.bias, self.kin.q_lower, self.kin.q_upper)
        action = torch.zeros(1, 6, device=self.device)
        action[0, :5] = q_out.to(action.dtype).to(self.device)
        action[0, 5] = self.jaw_cmd
        return action

    # ------------------------------------------------------------------ episode boundaries and the rack monitor
    def _event(self, kind, name, reason=None):
        """Emit a recording event and track the open episode (see ``reset``)."""
        if kind == "start":
            self._episode, self._rack_ref, self._episode_shift = name, self._rack_T(), (0.0, 0.0)
        elif kind == "phase":  # within the open episode; reason is the phase
            scene = self.scene_snapshot(name) if self.cfg.describe_scene else None
            self.events.append((kind, name, reason, scene))
            return
        elif self._episode == name:
            self._episode = None
            self._log(f"{name}: episode {kind}, the rack moved at most {self._episode_shift[0]*1000:.1f} mm / "
                      f"{self._episode_shift[1]:.1f} deg")
        self.events.append((kind, name) if reason is None else (kind, name, reason))

    def _check_rack(self):
        """Discard the open episode once the rack has moved since it started (or since the last insert, whose own
        small drift is allowed): only the arm or a carried vial can push it, and a dataset must not teach that."""
        R, R0 = self._rack_T(), self._rack_ref
        shift = float((R[:2, 3] - R0[:2, 3]).norm())
        turn = math.degrees(math.acos(max(-1.0, min(1.0, (float(torch.trace(R0[:3, :3].T @ R[:3, :3])) - 1) / 2))))
        self.max_rack_shift = (max(self.max_rack_shift[0], shift), max(self.max_rack_shift[1], turn))
        self._episode_shift = (max(self._episode_shift[0], shift), max(self._episode_shift[1], turn))
        if shift > self.cfg.rack_moved_tol or turn > self.cfg.rack_turned_tol_deg:
            name = self._episode
            self.rack_hits += 1
            self._log(f"{name}: the rack moved {shift*1000:.1f} mm / {turn:.1f} deg during {self._stage}, "
                      f"after: {self._last_log}; discarding the episode")
            self._event("discard", name, f"the rack moved {shift*1000:.1f} mm / {turn:.1f} deg")

    # ------------------------------------------------------------------ IK helpers
    def _seeds(self, target_w: torch.Tensor) -> torch.Tensor:
        ya = self._yaw_axis()
        yaw = -math.atan2(float(target_w[1] - ya[1]), float(target_w[0] - ya[0]))
        shapes = [(0.0, 0.0, 1.0), (0.5, -0.3, 1.2), (0.9, 0.0, 0.0), (0.8, 0.2, -0.6), (0.3, 0.6, 0.4),
                  (1.1, -0.6, 0.6), (-0.3, 0.6, 1.2), (0.6, 0.6, -0.9)]
        rolls = [-1.57, 0.0, 1.57]
        seeds = [torch.tensor([yaw, a, b, c, r], dtype=D) for (a, b, c) in shapes for r in rolls]
        seeds.append(self.q_cmd if self.q_cmd is not None else self._q())
        return torch.stack(seeds)

    def _ik(self, point_g, target_w, axes, q_seed=None, iters=150, n_best_tol=(1.5e-3, 0.03), accept=None):
        """Multi-start IK. Returns (q, ok, pos_err, axis_err), preferring solutions near the
        current command. ``accept(G)`` can reject solutions by their gripper pose (N, 4, 4)."""
        seeds = self._seeds(target_w) if q_seed is None else q_seed[None].clone()
        N = seeds.shape[0]
        base = self._base_T().expand(N, 4, 4)
        r = self.kin.solve(seeds, base, point_g, target_w, axes, iters=iters)
        ok = (r.pos_err < n_best_tol[0]) & (r.axis_err < n_best_tol[1]) & (r.collision < SELF_COLLISION_TOL)
        if accept is not None:
            ok = ok & accept(self.kin.gripper_pose(r.q, base))
        ref = self.q_cmd if self.q_cmd is not None else self._q()
        score = r.pos_err * 10 + r.axis_err + 0.02 * (r.q - ref).abs().sum(1) + (~ok) * 100.0
        i = int(torch.argmin(score))
        return r.q[i], bool(ok[i]), float(r.pos_err[i]), float(r.axis_err[i])

    # ------------------------------------------------------------------ motion primitives (generators)
    def _hold(self, steps, jaw=None):
        self._stage = "hold"
        q = self.q_cmd.clone()
        for _ in range(steps):
            yield q, (self.jaw_cmd if jaw is None else jaw)

    def _path_depth(self, q0, q1, n=24) -> float:
        """Deepest modelled self-penetration along the straight joint-space path q0 -> q1."""
        s = torch.linspace(0, 1, n, dtype=D)[:, None]
        qs = q0[None] + (q1 - q0)[None] * s
        return float(self.kin.collision_depth(qs, self._base_T().expand(n, 4, 4)).max())

    def _via_pose(self, q0, q1):
        """A raised, folded-out posture between q0 and q1 that keeps the tool clear of the arm."""
        best = None
        for pitch, elbow, wrist in [(0.0, 0.0, 0.0), (-0.3, 0.3, 0.3), (0.2, -0.2, 0.6), (0.0, 0.5, -0.3)]:
            for roll in (q1[4], q0[4]):
                via = torch.tensor([(q0[0] + q1[0]) / 2, pitch, elbow, wrist, float(roll)], dtype=D)
                d = max(self._path_depth(q0, via), self._path_depth(via, q1))
                if best is None or d < best[0]:
                    best = (d, via)
                if d < SELF_COLLISION_TOL:
                    return via, d
        return best[1], best[0]

    # ------------------------------------------------------------------ arm vs. rack and vials
    def _scene(self, jaws=()):
        """Obstacles for the joint-space moves, from the live poses: the rack's collider box and every vial
        but the held one (axis segment + radius; vials standing in the rack stick out above it). ``jaws``: the
        jaw angles the move goes through (the jaw is checked at each)."""
        vials = {}
        for n in self.vial_names:
            if n != self._held:
                V = self._vial_T(n)
                vials[n] = (V[:3, 3] + V[:3, 2] * VIAL_BOTTOM_Z, V[:3, 3] + V[:3, 2] * VIAL_TOP_Z)
        held_H = None
        if self._held is not None:  # the vial in the gripper frame, as measured now
            held_H = torch.linalg.inv(self._gripper_T()) @ self._vial_T(self._held)
        jaws = sorted(set(round(float(j), 3) for j in jaws)) or [round(float(self.jaw_cmd), 3)]
        return {"rack": self._rack_T(), "vials": vials, "held_H": held_H, "jaw_T": [self._jaw_T(j) for j in jaws]}

    def _scene_sd(self, qs, scene):
        """Signed distances (N, P, K) from the moving points to the K obstacles, with part and obstacle names."""
        N = qs.shape[0]
        frames, _, _ = self.kin.forward(qs, self._base_T().expand(N, 4, 4))
        G = frames[:, -1]

        def place(pts, T):  # (P, 3) local -> (N, P, 3) world
            return pts @ T[:, :3, :3].transpose(1, 2) + T[:, None, :3, 3]

        link_names = {1: "upper arm", 2: "forearm"}
        pts = [place(self._tool_pts, G)] + [place(self._jaw_pts, G @ J) for J in scene["jaw_T"]]
        parts = ["gripper"] * len(self._tool_pts) + ["jaw"] * (len(self._jaw_pts) * len(scene["jaw_T"]))
        pts += [place(p, frames[:, i]) for i, p in self._link_pts]
        parts += [link_names.get(i, f"link {i}") for i, p in self._link_pts for _ in p]
        if scene["held_H"] is not None:
            pts.append(place(self._vial_pts, G @ scene["held_H"]))
            parts += [f"held {self._held}"] * len(self._vial_pts)
        P = torch.cat(pts, 1)
        R = scene["rack"]
        sds = [_box_sdf((P - R[:3, 3]) @ R[:3, :3], *self._rack_box)]
        for a, b in scene["vials"].values():
            ab = b - a
            t = (((P - a) @ ab) / (ab @ ab)).clamp(0, 1)
            sds.append((P - (a + t[..., None] * ab)).norm(dim=-1) - VIAL_RADIUS)
        return torch.stack(sds, -1), parts, ["rack"] + list(scene["vials"])

    def _scene_depth(self, qs, scene) -> torch.Tensor:
        """(N,) deepest reach of the tool, jaw, upper arm, forearm and held vial into ``cfg.scene_margin`` around
        the rack and the vials (0: clear; more than the margin: touching)."""
        sd, _, _ = self._scene_sd(qs, scene)
        return (self.cfg.scene_margin - sd.amin(-1)).clamp_min(0).amax(1)

    @staticmethod
    def _dense(q0, legs, step=0.02):
        """The joint-space polyline q0 -> every waypoint of every leg, sampled every ``step`` rad (~1 deg) of the
        fastest joint."""
        qs, start = [q0[None]], q0
        for wp in (w for leg in legs for w in leg):
            n = max(2, int(float((wp - start).abs().max()) / step) + 1)
            qs.append(start[None] + (wp - start)[None] * torch.linspace(0, 1, n, dtype=D)[1:, None])
            start = wp
        return torch.cat(qs)

    def _scene_report(self, q0, legs, scene) -> str:
        """Where a route comes closest to the scene: which part, which obstacle, how close, how far along."""
        dense = self._dense(q0, legs)
        sd, parts, obstacles = self._scene_sd(dense, scene)
        flat = int(torch.argmin(sd))
        n, rest = divmod(flat, sd.shape[1] * sd.shape[2])
        p, k = divmod(rest, sd.shape[2])
        return (f"{parts[p]} {float(sd[n, p, k])*1000:.0f} mm from the {obstacles[k]} at {100*n/(len(dense)-1):.0f}% "
                f"(ends {float(sd[0].min())*1000:.0f} / {float(sd[-1].min())*1000:.0f} mm)")

    def _route_depth(self, q0, legs, scene):
        """Deepest self-collision and scene depth along the route."""
        qs = self._dense(q0, legs)
        self_d = float(self.kin.collision_depth(qs, self._base_T().expand(len(qs), 4, 4)).max())
        scene_d = float(self._scene_depth(qs, scene).max()) if scene is not None else 0.0
        return self_d, scene_d

    def _tcp_z(self, q) -> float:
        G = self.kin.gripper_pose(q[None], self._base_T())[0]
        return float((G[:3, :3] @ self.kin.tcp_g + G[:3, 3])[2])

    def _ladder(self, q, z, step=0.02):
        """Poses moving the TCP of ``q`` straight up (or down) to height ``z``, one every ``step`` metres (the last
        at ``z``), so the joint-space polyline through them stays on the vertical line. The gripper keeps its
        orientation where it can; near a joint limit (e.g. the wrist on a straight-down pre-grasp) it may turn a
        little, the position may not. None if a rung is out of reach."""
        base = self._base_T()
        G = self.kin.gripper_pose(q[None], base)[0]
        p0 = G[:3, :3] @ self.kin.tcp_g + G[:3, 3]
        axes = [AxisTarget(torch.tensor([0, 0, 1.0], dtype=D), G[:3, 2], 0.005),
                AxisTarget(torch.tensor([0, 1.0, 0], dtype=D), G[:3, 1], 0.005)]
        n = max(1, int(math.ceil(abs(z - float(p0[2])) / step)))
        rungs, qr = [], q
        for k in range(1, n + 1):
            target = p0.clone()
            target[2] = float(p0[2]) + (z - float(p0[2])) * k / n
            r = self.kin.solve(qr[None].clone(), base, self.kin.tcp_g, target, axes, iters=40)
            if not (float(r.pos_err[0]) < 1.5e-3 and float(r.collision[0]) < SELF_COLLISION_TOL):
                return None
            qr = r.q[0]
            rungs.append(qr)
        return rungs

    def _plan_route(self, q0, q_goal, jaws=()):
        """Legs from q0 to q_goal (each a list of waypoints run as one smooth motion; the last one ends at q_goal).
        The straight joint-space move if it neither clips the arm nor gets closer to the rack and vials than its
        ends already are, else a detour at the lowest height that works: straight up, then over; over, then straight
        down; or up, over and down. The old raised pose is the fallback for self-collisions. Every candidate is
        checked as the joint-space polyline that will run."""
        scene = self._scene(jaws) if self.cfg.avoid_scene else None
        # a move may start (e.g. the env's reset pose) or end (e.g. close to the vial to pick) near something,
        # as long as it gets no deeper in between
        self_ok = float(self.kin.collision_depth(q0[None], self._base_T())[0]) + SELF_COLLISION_TOL
        scene_ok = (float(self._scene_depth(torch.stack([q0, q_goal]), scene).max()) + SCENE_TOL
                    if scene is not None else math.inf)

        def clear(legs):
            s, e = self._route_depth(q0, legs, scene)
            return s <= self_ok and e <= scene_ok, max(s - self_ok, e - scene_ok)

        direct = [[q_goal]]
        ok, worst = clear(direct)
        if ok:
            return direct
        self_hit = self._route_depth(q0, direct, None)[0] > self_ok
        best = (worst, direct)
        if scene is not None:
            # heights above the lower end first (the higher one may be a tall pose such as the reset pose, with
            # nothing reachable above it), then above the higher end; an end already above the height needs no
            # straight leg
            z0, zg = self._tcp_z(q0), self._tcp_z(q_goal)
            heights = sorted({round(min(z0, zg) + dz, 3) for dz in DETOUR_DZ} | {round(max(z0, zg) + dz, 3) for dz in DETOUR_DZ[:2]})
            for z in heights:
                up = [] if z <= z0 + 0.005 else self._ladder(q0, z)
                down = [] if z <= zg + 0.005 else self._ladder(q_goal, z)
                candidates = []
                if up:  # straight up, then over
                    candidates.append(([up, [q_goal]], "up, then over"))
                if down:  # over, then straight down
                    top, desc = down[-1], list(reversed(down[:-1])) + [q_goal]
                    candidates.append(([[top], desc], "over, then down"))
                    if up:
                        candidates.append(([up, [top], desc], "up, over, down"))
                for legs, how in candidates:
                    ok, worst = clear(legs)
                    if ok:
                        self._log(f"joint move would pass {'through the arm' if self_hit else 'too close to the rack/vials'}"
                                  f", going {how} at {z*100:.0f} cm tool height")
                        return legs
                    best = min(best, (worst, legs), key=lambda b: b[0])
        if self_hit:
            via, _ = self._via_pose(q0, q_goal)
            legs = [[via], [q_goal]]
            ok, worst = clear(legs)
            if ok:
                self._log("joint move would clip the arm, going via a raised pose")
                return legs
            best = min(best, (worst, legs), key=lambda b: b[0])
        where = f"; closest: {self._scene_report(q0, best[1], scene)}" if scene is not None else ""
        self._log(f"warning: no clear joint-space route ({best[0]*1000:.1f} mm too close at best{where}), "
                  f"after: {self._last_log}")
        return best[1]

    def _move_joints(self, q_goal, duration_s, jaw=None, jaw_goal=None):
        moving = (q_goal - self.q_cmd).abs().max() > 1e-6
        self._stage = "joint move" if jaw_goal is None or moving else "jaw move"
        q0 = self.q_cmd.clone()
        j0 = self.jaw_cmd if jaw is None else jaw
        j1 = j0 if jaw_goal is None else jaw_goal
        legs = self._plan_route(q0, q_goal, (j0, j1)) if moving else [[q_goal]]
        # each leg is one smooth motion along its polyline; a detour gets 0.5 s more per extra leg, shared out by
        # how far each leg's joints turn (at least 0.4 s per leg)
        polys, lengths, start = [], [], q0
        for leg in legs:
            pts = torch.stack([start] + leg)
            seg = (pts[1:] - pts[:-1]).abs().amax(1).clamp_min(1e-6)
            polys.append((pts, torch.cat([torch.zeros(1, dtype=D), seg.cumsum(0)])))
            lengths.append(float(seg.sum()))
            start = leg[-1]
        total = duration_s + 0.5 * (len(legs) - 1)
        steps = [max(1, int(max(0.4 if len(legs) > 1 else 0.0, total * l / sum(lengths)) / self.env.step_dt))
                 for l in lengths]
        done, n_all = 0, sum(steps)
        for (pts, cum), n in zip(polys, steps):
            for i in range(1, n + 1):
                s = _smooth(i / n) * float(cum[-1])
                k = min(int(torch.searchsorted(cum, torch.tensor([s], dtype=D), right=True)) - 1, len(pts) - 2)
                f = (s - float(cum[k])) / float(cum[k + 1] - cum[k])
                yield pts[k] + (pts[k + 1] - pts[k]) * min(max(f, 0.0), 1.0), j0 + (j1 - j0) * (done + i) / n_all
            done += n

    def _move_cart(self, point_g, target_fn, axes_fn, duration_s, jaw=None, label="cartesian move"):
        """Straight-line task-space move. target_fn(s)/axes_fn(s) give the target at s in [0, 1]."""
        self._stage = label
        n = max(1, int(duration_s / self.env.step_dt))
        q = self.q_cmd.clone()
        jaw = self.jaw_cmd if jaw is None else jaw
        for i in range(1, n + 1):
            s = _smooth(i / n)
            q, _, _, _ = self._ik(point_g, target_fn(s), axes_fn(s), q_seed=q, iters=self.cfg.ik_iters_track)
            yield q, jaw

    def _wait_settled(self, max_steps=90, tol=0.005):
        self._stage = "settle"
        for i in range(max_steps):
            yield self.q_cmd.clone(), self.jaw_cmd
            if i > 10 and (self.q_cmd - self._q()).abs().max() < tol:
                return

    # ------------------------------------------------------------------ grasp geometry
    def _vial_axis(self, name):
        V = self._vial_T(name)
        return V[:3, 2], V[:3, 3]

    def _down_grasp(self, name, s):
        """Straight-down grasp: approach down, gripper +y along the vial axis towards the cap."""
        v, root = self._vial_axis(name)
        v_h = _unit(torch.tensor([v[0], v[1], 0.0], dtype=D))
        x_g = _unit(torch.linalg.cross(v_h, UP))  # jaw closing direction
        target = root + v * s - x_g * self.cfg.fixed_finger_gap
        axes = [AxisTarget(torch.tensor([0, 0, 1.0], dtype=D), UP, 0.3), AxisTarget(torch.tensor([0, 1.0, 0], dtype=D), v_h, 0.3)]
        return target, axes

    def _tilted_grasp(self, name, tilt, sign):
        """Tilted grasp at the vial centre: approach tilted ``tilt`` from vertical (the arm's
        geometry puts it in its own plane), jaws across the vial, opening towards ``sign``."""
        v, root = self._vial_axis(name)
        c = root + v * VIAL_CENTRE_Z
        ya = self._yaw_axis()
        rad = _unit(torch.tensor([c[0] - ya[0], c[1] - ya[1], 0.0], dtype=D))
        a = -math.cos(tilt) * UP + math.sin(tilt) * rad  # approximate approach, for the targets
        x_g = _unit(torch.linalg.cross(a, v)) * sign  # approximate jaw-opening direction
        target = c - x_g * self.cfg.fixed_finger_gap
        axes = [
            AxisTarget(torch.tensor([0, 0, -1.0], dtype=D), UP, 0.3, dot=-math.cos(tilt)),
            AxisTarget(torch.tensor([1.0, 0, 0], dtype=D), v, 0.3, dot=0.0),
        ]
        accept = lambda G: (G[:, :3, 0] @ x_g) > 0.5  # noqa: E731
        return target, axes, a, x_g, accept

    def _neighbour_side(self, name, x_g):
        """Distance from the jaw-side of the vial to the nearest other vial (bigger is better)."""
        _, root = self._vial_axis(name)
        best = 1.0
        for other in self.vial_names:
            if other == name:
                continue
            V = self._vial_T(other)
            d = V[:3, 3] + V[:3, 2] * VIAL_CENTRE_Z - (root)
            if float(d @ x_g) > 0:
                best = min(best, float(d[:2].norm()))
        return best

    # ------------------------------------------------------------------ high-level steps
    # ------------------------------------------------------------------ scene snapshot (language labels)
    def _camera_T(self) -> torch.Tensor | None:
        """World pose of cfg.label_camera's USD camera prim (+x is right in its image, it looks along -z)."""
        import isaaclab.sim as sim_utils
        from pxr import Usd, UsdGeom

        from sim_to_real_so101.mdp.resets import _env_prim_path

        if self.cfg.label_camera not in self.env.scene.keys():
            return None
        path = _env_prim_path(self.env.scene[self.cfg.label_camera].cfg.prim_path, self.env_id)
        prim = sim_utils.get_current_stage().GetPrimAtPath(path)
        if not prim.IsValid():
            return None
        M = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        return torch.tensor([[M[i][j] for j in range(4)] for i in range(4)], dtype=D).T  # Gf is row-vector

    def _cap_color(self, name) -> str | None:
        """Name of the vial's cap colour (closest VIAL_CAP_COLORS entry to its cap shader's colour)."""
        import isaaclab.sim as sim_utils

        from sim_to_real_so101.mdp.resets import VIAL_CAP_COLORS, _env_prim_path

        path = _env_prim_path(self.env.scene[name].cfg.prim_path, self.env_id) + "/Looks/Vial_cap/Shader"
        prim = sim_utils.get_current_stage().GetPrimAtPath(path)
        attr = prim.GetAttribute("inputs:diffuse_color_constant") if prim.IsValid() else None
        c = attr.Get() if attr else None
        if c is None:
            return None
        return min(VIAL_CAP_COLORS, key=lambda k: sum((a - b) ** 2 for a, b in zip(VIAL_CAP_COLORS[k], c)))

    def scene_snapshot(self, target) -> dict:
        """Privileged description of the vials off the rack, for language labels (utils/vial_instructions.py).

        Per vial: cap colour, state (see _vial_state), ``image_x`` (its centre's horizontal position in
        cfg.label_camera's image as x/depth, + is right; None if behind the camera), ``table_xy`` (centre in the
        env frame, m: +x away from the robot over the table, +y the robot's left; the base link's own frame is
        turned 90 deg from that), ``robot_dist`` (horizontal distance of its centre from the arm's yaw axis, m),
        ``robot_bearing`` (its bearing around that axis, rad: 0 straight ahead (+x), + towards the robot's left)
        and ``regrasp`` (True if it can't be picked straight down, None unless it is lying)."""
        cam = self._camera_T()
        ya = self._yaw_axis()
        origin = self._t(self.env.scene.env_origins)[self.env_id].to(D).cpu()
        vials = []
        for n in self.vial_names:
            if self._in_rack(n):
                continue
            V = self._vial_T(n)
            c = V[:3, :3] @ torch.tensor([0.0, 0.0, VIAL_CENTRE_Z], dtype=D) + V[:3, 3]
            image_x = None
            if cam is not None:
                pc = cam[:3, :3].T @ (c - cam[:3, 3])
                image_x = round(float(pc[0] / -pc[2]), 4) if float(pc[2]) < 0 else None
            pe = c - origin
            state = self._vial_state(n)
            vials.append({"name": n, "cap": self._cap_color(n), "state": state, "image_x": image_x,
                          "table_xy": [round(float(pe[0]), 4), round(float(pe[1]), 4)],
                          "robot_dist": round(float((c[:2] - ya[:2]).norm()), 4),
                          "robot_bearing": round(math.atan2(float(c[1] - ya[1]), float(c[0] - ya[0])), 4),
                          "regrasp": (self._reachable_down_s(n) is None) if state == "lying" else None})
        return {"target": target, "vials": vials, "in_rack": len(self.vial_names) - len(vials)}

    def _skip(self, name, reason):
        self.skipped[name] = reason
        self.failed.append(name)
        self._log(f"{name}: skipped ({reason})")

    def _vial_state(self, name) -> str:
        """'in_rack', 'lying' (on its side on the table, pickable), 'standing' (upright off the rack) or 'other'."""
        if self._in_rack(name):
            return "in_rack"
        V = self._vial_T(name)
        if abs(float(V[2, 2])) < 0.3 and float(V[2, 3]) < 0.08:
            return "lying"
        if abs(float(V[2, 2])) > 0.9:
            return "standing"
        return "other"

    def _run(self):
        """Move every vial into the rack. A vial is only given up on when it is out of reach, not in a
        pickable state, or after cfg.max_attempts failed attempts; every attempt runs to completion."""
        yield from self._hold(30)
        if self.cfg.return_home and float((self.q_home - self.q_cmd).abs().max()) > 1e-3:
            # the env's reset pose isn't the home pose (it clips the arm): start every episode from home
            yield from self._move_joints(self.q_home, 1.5, jaw_goal=JAW_CLOSED)
            yield from self._hold(30)
        while True:
            if self.max_vials is not None and len(self.placed) >= self.max_vials:
                break
            todo = [n for n in self.vial_names if n not in self.placed and n not in self.skipped and not self._in_rack(n)]
            if not todo:
                break
            if self._choose_slot() is None:
                self._log("rack is full")
                break
            # retry a failed vial straight away (its recorded episode stays open), else pick the next one,
            # leaving vials that found no regrasp spot until another vial has been moved off the table
            pool = [n for n in todo if n not in self._deferred] or todo
            if self._retry in todo:
                name = self._retry
            elif self.target_fn is not None:
                lying = [n for n in pool if self._vial_state(n) == "lying"]
                choice = self.target_fn(self, lying) if lying else None
                if choice == "wait":  # nothing to do yet; ask again in a moment
                    yield from self._hold(30)
                    continue
                if choice is None:
                    self._log("no target requested, ending the scene")
                    break
                name, self._request = choice if isinstance(choice, tuple) else (choice, None)
                if name not in lying:
                    raise ValueError(f"target_fn chose {name!r}, not one of {lying}")
            elif self.cfg.target_order == "random":
                name = self._rng.choice(sorted(pool))
            else:
                name = self._choose_vial(pool)
            self._retry = None
            state = self._vial_state(name)
            if state != "lying":
                self._skip(name, f"not lying on the table ({state}), the planner only picks lying vials")
                if self.attempts.get(name):
                    self._event("discard", name, f"not lying on the table ({state})")
                continue
            slot = self._choose_slot(exclude=self.bad_slots.get(name, set()))
            if slot is None:
                self._skip(name, "no free slot reachable with this vial")
                if self.attempts.get(name):
                    self._event("discard", name, "no free slot reachable")
                continue
            self.attempts[name] = self.attempts.get(name, 0) + 1
            if self.attempts[name] == 1:
                off_rack = sum(not self._in_rack(n) for n in self.vial_names)
                self._event("start", name, {"pick_index": len(self.placed), "vials_off_rack": off_rack,
                                            "request": self._request if self.target_fn is not None else None})
            self._log(f"next: {name} -> slot {slot} (attempt {self.attempts[name]}/{self.cfg.max_attempts})")
            self._fail_kind = None
            self._attempt_steps, self._in_attempt = 0, True
            try:
                ok = yield from self._transfer(name, slot)
            except TransferTimeout:
                ok = False
                self._fail_kind = "timeout"
                self._log(f"{name}: attempt took longer than {self.cfg.max_attempt_s:.0f} s, aborting it")
            finally:
                self._in_attempt = False
            if ok or self._in_rack(name):
                self.placed.append(name)
                if self.cfg.return_home:
                    yield from self._go_home()
                self._event("success", name, {"attempts": self.attempts[name]})
                self._deferred.clear()  # the table has changed, spots may be free now
                continue
            self.reserved_slots.discard(slot)
            if self._fail_kind == "bad_slot":
                self.bad_slots.setdefault(name, set()).add(slot)
            if self._fail_kind == "no_regrasp_spot" and name not in self._deferred and any(n != name for n in todo):
                # nothing has moved yet (checked before the pick): try the other vials first, then this one again
                # in a new episode (its episode so far is dropped, so it doesn't contain the other vials' moves)
                self._deferred.add(name)
                self.attempts.pop(name)
                self._event("discard", name, "postponed: no free regrasp spot until another vial is moved")
                self._log(f"{name}: no free regrasp spot, trying the other vials first")
                continue
            if self._fail_kind != "no_regrasp_spot":  # that one fails before the arm moves
                yield from self._recover()
            if self._fail_kind in ("out_of_reach", "no_regrasp_spot"):  # a retry would fail the same way
                reason = "out of reach" if self._fail_kind == "out_of_reach" else "no free regrasp spot"
                self._skip(name, reason)
                self._event("discard", name, reason)
            elif self.attempts[name] >= self.cfg.max_attempts:
                self._skip(name, f"still not placed after {self.attempts[name]} attempts")
                self._event("discard", name, f"not placed after {self.attempts[name]} attempts")
            else:
                self._log(f"{name}: attempt failed, retrying")
                self._retry = name
        skipped = ", ".join(f"{n} ({r})" for n, r in self.skipped.items()) or "none"
        self._log(f"finished: placed={self.placed} skipped={skipped}, "
                  f"deepest tool-into-arm penetration (model) {self.max_self_penetration*1000:.1f} mm, "
                  f"rack moved at most {self.max_rack_shift[0]*1000:.1f} mm / {self.max_rack_shift[1]:.1f} deg "
                  f"during an episode, {self.rack_hits} episode(s) discarded for it")
        if not (self.cfg.return_home and float((self.q_home - self.q_cmd).abs().max()) < 1e-3):
            yield from self._move_joints(self.q_home, 1.5, jaw_goal=JAW_CLOSED)
            yield from self._hold(30)

    def _go_home(self):
        """Back to the home pose with the jaw closed, then hold still for cfg.home_hold_s."""
        yield from self._move_joints(self.q_home, 1.5, jaw_goal=JAW_CLOSED)
        yield from self._hold(max(1, round(self.cfg.home_hold_s / self.env.step_dt)))

    def _recover(self):
        """After a failed attempt: let go, back off upwards, and return home."""
        yield from self._move_joints(self.q_cmd, 0.4, jaw_goal=JAW_OPEN)
        self._held = None
        G = self._gripper_T()
        p0 = (G[:3, :3] @ self.kin.tcp_g + G[:3, 3]).clone()
        p1 = p0 + UP * 0.06
        keep = [AxisTarget(torch.tensor([0, 0, -1.0], dtype=D), -G[:3, 2], 0.15)]
        yield from self._move_cart(self.kin.tcp_g, lambda s: p0 + (p1 - p0) * s, lambda s: keep, 0.8)
        yield from self._move_joints(self.q_home, 1.5, jaw_goal=JAW_CLOSED)
        yield from self._hold(30)

    def _choose_slot(self, exclude=()):
        slots = self._slots_w()
        occupied = set(self.reserved_slots) | set(exclude)
        for n in self.vial_names:
            V = self._vial_T(n)
            d = (slots[:, :2] - V[:3, 3][:2]).norm(dim=1)
            if V[2, 2].abs() > 0.9 and d.min() < 0.03:
                occupied.add(int(d.argmin()))
        free = [i for i in range(len(slots)) if i not in occupied]
        if not free:
            return None
        ya = self._yaw_axis()
        return max(free, key=lambda i: float((slots[i, :2] - ya[:2]).norm()))  # far row first

    def _choose_vial(self, todo):
        # vials that can be picked straight down first, then the closest one
        ya = self._yaw_axis()

        def key(n):
            _, root = self._vial_axis(n)
            return (self._reachable_down_s(n) is None, float((root[:2] - ya[:2]).norm()))
        return min(todo, key=key)

    def _reachable_down_s(self, name):
        """Largest straight-down grasp point (towards the cap) that the arm reaches, or None."""
        for s in self.cfg.direct_grasp_s:
            target, axes = self._down_grasp(name, s)
            _, ok_hover, _, _ = self._ik(self.kin.tcp_g, target + UP * self.cfg.hover_dz, axes)
            if not ok_hover:
                continue
            _, ok_grasp, _, _ = self._ik(self.kin.tcp_g, target, axes)
            if ok_grasp:
                return s
        return None

    def _transfer(self, name, slot):
        # 1) straight-down grasp, directly or via a regrasp
        s = self._reachable_down_s(name)
        if s is None:
            self._log(f"{name}: straight-down grasp out of reach, regrasping")
            self._event("phase", name, "reorient")
            ok = yield from self._regrasp(name)
            if not ok:
                return False
            s = self.cfg.grasp_s
        self._event("phase", name, "place")
        ok = yield from self._pick_down(name, s)
        if not ok:
            return False
        # 2) rotate upright and insert
        ok = yield from self._insert(name, slot)
        return ok

    def _pick_down(self, name, s, attempts=2):
        for attempt in range(attempts):
            target, axes = self._down_grasp(name, s)
            q_hover, ok, pe, ae = self._ik(self.kin.tcp_g, target + UP * self.cfg.hover_dz, axes)
            if not ok:
                self._log(f"{name}: no IK for the pre-grasp pose ({pe*1000:.1f} mm, {math.degrees(ae):.1f} deg)")
                return False
            yield from self._move_joints(self.q_cmd, 0.3, jaw_goal=JAW_OPEN)
            yield from self._move_joints(q_hover, 1.5)
            yield from self._wait_settled()
            target, axes = self._down_grasp(name, s)  # re-read in case the vial moved
            start = target + UP * self.cfg.hover_dz
            yield from self._move_cart(self.kin.tcp_g, lambda s: start + (target - start) * s, lambda s: axes, 1.0)
            yield from self._wait_settled(45)
            yield from self._move_joints(self.q_cmd, 0.5, jaw_goal=JAW_CLOSED)
            yield from self._hold(10)
            # lift straight up
            G = self._gripper_T()
            p0 = (G[:3, :3] @ self.kin.tcp_g + G[:3, 3]).clone()
            p1 = p0.clone()
            p1[2] = self.cfg.lift_z
            yield from self._move_cart(self.kin.tcp_g, lambda s: p0 + (p1 - p0) * s, lambda s: axes, 1.0)
            yield from self._hold(10)
            if self._is_held(name):
                self._held = name
                self._log(f"{name}: grasped straight down at s={s*1000:.0f} mm")
                return True
            self._log(f"{name}: grasp failed (attempt {attempt + 1})")
        return False

    def _is_held(self, name):
        G = self._gripper_T()
        tcp = G[:3, :3] @ self.kin.tcp_g + G[:3, 3]
        V = self._vial_T(name)
        # distance from the TCP to the vial axis segment
        a, b = V[:3, 3] + V[:3, 2] * VIAL_BOTTOM_Z, V[:3, 3] + V[:3, 2] * 0.0995
        t = torch.clamp(((tcp - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        return bool((tcp - (a + t * (b - a))).norm() < 0.03 and V[2, 3] > 0.07)

    def _regrasp(self, name):
        """Tilted pick, then put the vial down lying radially near the robot, cap outwards."""
        # choose tilt and jaw side
        best = None
        for tilt_deg in self.cfg.tilts_deg:
            for sign in (1.0, -1.0):
                target, axes, a, x_g, accept = self._tilted_grasp(name, math.radians(tilt_deg), sign)
                q_h, ok_h, _, _ = self._ik(self.kin.tcp_g, target - a * self.cfg.hover_dz, axes, accept=accept)
                if not ok_h:
                    continue
                q_g, ok_g, pe, ae = self._ik(self.kin.tcp_g, target, axes, accept=accept)
                if not ok_g:
                    continue
                score = -self._neighbour_side(name, x_g)
                if best is None or score < best[0] - 1e-3:
                    best = (score, tilt_deg, sign, q_h, q_g)
            if best is not None:
                break
        if best is None:
            self._log(f"{name}: no tilted grasp found")
            self._fail_kind = "out_of_reach"
            return False
        _, tilt_deg, sign, q_h, q_g = best
        # make sure there is somewhere to set it down before picking it up (vial in the hand as planned)
        H = torch.linalg.inv(self.kin.gripper_pose(q_g[None], self._base_T())[0]) @ self._vial_T(name)
        if self._choose_spot(name, H[:3, :3] @ torch.tensor([0, 0, VIAL_CENTRE_Z], dtype=D) + H[:3, 3], H[:3, 2]) is None:
            self._log(f"{name}: no free regrasp spot")
            self._fail_kind = "no_regrasp_spot"
            return False
        self._log(f"{name}: tilted grasp at {tilt_deg:.0f} deg")
        yield from self._move_joints(self.q_cmd, 0.3, jaw_goal=JAW_OPEN)
        yield from self._move_joints(q_h, 1.5)
        yield from self._wait_settled()
        target, axes, a, x_g, _ = self._tilted_grasp(name, math.radians(tilt_deg), sign)
        start = target - a * self.cfg.hover_dz
        yield from self._move_cart(self.kin.tcp_g, lambda s: start + (target - start) * s, lambda s: axes, 1.0)
        yield from self._wait_settled(45)
        yield from self._move_joints(self.q_cmd, 0.5, jaw_goal=JAW_CLOSED)
        yield from self._hold(10)
        G = self._gripper_T()
        p0 = (G[:3, :3] @ self.kin.tcp_g + G[:3, 3]).clone()
        p1 = p0 + UP * 0.06
        yield from self._move_cart(self.kin.tcp_g, lambda s: p0 + (p1 - p0) * s, lambda s: axes, 0.8)
        yield from self._hold(10)
        if not self._is_held(name):
            self._log(f"{name}: tilted grasp failed")
            return False
        self._held = name

        # put it down at a free spot, lying radially, cap outwards
        H = torch.linalg.inv(self._gripper_T()) @ self._vial_T(name)
        centre_g = H[:3, :3] @ torch.tensor([0, 0, VIAL_CENTRE_Z], dtype=D) + H[:3, 3]
        axis_g = H[:3, 2]
        spot = self._choose_spot(name, centre_g, axis_g)
        if spot is None:  # the spot found for the planned grasp isn't reachable with the actual one
            self._log(f"{name}: no free regrasp spot for the grasp it got")
            return False
        spot_xy, rad = spot
        down_z = 0.0505 + 0.003
        put = torch.tensor([spot_xy[0], spot_xy[1], down_z], dtype=D)
        put_axes = [AxisTarget(axis_g, rad, 0.3)]
        q_above, _, _, _ = self._ik(centre_g, put + UP * 0.06, put_axes)
        yield from self._move_joints(q_above, 1.5)
        yield from self._wait_settled()
        above = put + UP * 0.06
        yield from self._move_cart(centre_g, lambda s: above + (put - above) * s, lambda s: put_axes, 0.8)
        yield from self._wait_settled(30)
        yield from self._move_joints(self.q_cmd, 0.4, jaw_goal=JAW_WIDE)
        self._held = None
        yield from self._hold(15)
        # back off along the approach, then up
        G = self._gripper_T()
        app = -G[:3, 2]
        p0 = (G[:3, :3] @ self.kin.tcp_g + G[:3, 3]).clone()
        p1 = p0 - app * 0.05 + UP * 0.03
        cur_axes = [AxisTarget(torch.tensor([0, 0, -1.0], dtype=D), app, 0.15)]
        yield from self._move_cart(self.kin.tcp_g, lambda s: p0 + (p1 - p0) * s, lambda s: cur_axes, 0.7)
        yield from self._hold(20)
        v, _ = self._vial_axis(name)
        self._log(f"{name}: set down for regrasp at ({spot_xy[0]:.3f}, {spot_xy[1]:.3f}), axis z={float(v[2]):+.2f}")
        return abs(float(v[2])) < 0.3

    def _table_bounds(self):
        """Table area (env frame, x and y ranges) of the task's layout sampler, or the default one."""
        term = getattr(self.env.cfg.events, "reset_vials_setup", None)
        params = getattr(term, "params", None) or {}
        return params.get("table_x_range", (0.06, 0.34)), params.get("table_y_range", (-0.22, 0.22))

    def _choose_spot(self, name, centre_g, axis_g, max_ik_checks=24):
        """Where to set a vial down for the regrasp: lying radially (cap outwards) on a polar grid around the
        base's yaw axis. Candidates must stay on the task's table area (see ``_table_bounds``) and keep
        REGRASP_CLEARANCE from the other vials and the rack. Most clearance (capped) first, then the shortest carry; the first whose put-down and straight-down
        regrasp are both reachable wins. Returns ((x, y) world, radial unit vector) or None."""
        ya = self._yaw_axis()
        R = self._rack_T()
        origin = self._t(self.env.scene.env_origins)[self.env_id].to(D).cpu()
        (x_lo, x_hi), (y_lo, y_hi) = self._table_bounds()
        # candidate centres and their radial directions, (M, 2)
        r, b = torch.meshgrid(torch.tensor(REGRASP_RADII, dtype=D), torch.tensor(REGRASP_BEARINGS, dtype=D), indexing="ij")
        r, b = r.flatten(), b.flatten()
        rad = torch.stack([torch.cos(b), torch.sin(b)], 1)
        centres = ya[:2] + rad * r[:, None]
        ts = torch.linspace(-0.06, 0.06, 9, dtype=D)
        pts = centres[:, None] + rad[:, None] * ts[None, :, None]  # (M, 9, 2) points along each vial's axis
        # on the table: the whole vial inside the far edge and the sides, its centre in front of the near edge
        # (the inner end may reach towards the base, as the vials in the fixed layout's regrasp patch did)
        loc = pts - origin[:2]
        ok = ((loc[..., 0] <= x_hi - VIAL_BODY_RADIUS) & (loc[..., 1] >= y_lo + VIAL_BODY_RADIUS)
              & (loc[..., 1] <= y_hi - VIAL_BODY_RADIUS)).all(1) & (centres[:, 0] - origin[0] >= x_lo)
        # clearance to the rack's footprint
        rl = torch.einsum("ij,mkj->mki", R[:2, :2].T, pts - R[:2, 3])
        clear = ((rl - RACK_SIZE / 2).abs() - RACK_SIZE / 2).clamp_min(0).norm(dim=-1).min(1).values
        # clearance to the other vials' axes
        for o in self.vial_names:
            if o == name:
                continue
            V = self._vial_T(o)
            opts = torch.stack([V[:3, 3] + V[:3, 2] * t for t in torch.linspace(VIAL_BOTTOM_Z, 0.0995, 9, dtype=D)])
            clear = torch.minimum(clear, torch.cdist(pts.reshape(-1, 2), opts[:, :2]).reshape(len(pts), -1).min(1).values)
        ok &= clear >= REGRASP_CLEARANCE
        if not bool(ok.any()):
            return None
        _, v_root = self._vial_axis(name)
        carry = (centres - v_root[:2]).norm(dim=1)
        idx = ok.nonzero().flatten().tolist()
        idx.sort(key=lambda i: (-round(min(float(clear[i]), 0.07), 2), float(carry[i])))
        for i in idx[:max_ik_checks]:
            c = torch.tensor([float(centres[i, 0]), float(centres[i, 1]), 0.0505], dtype=D)
            rd = torch.tensor([float(rad[i, 0]), float(rad[i, 1]), 0.0], dtype=D)
            # both the put-down and the straight-down regrasp must be reachable
            _, ok1, _, _ = self._ik(centre_g, c + UP * 0.003, [AxisTarget(axis_g, rd, 0.3)])
            if not ok1:
                continue
            root = c - rd * VIAL_CENTRE_Z
            x_g = _unit(torch.linalg.cross(rd, UP))
            tgt = root + rd * self.cfg.grasp_s - x_g * self.cfg.fixed_finger_gap
            down_axes = [AxisTarget(torch.tensor([0, 0, 1.0], dtype=D), UP, 0.3),
                         AxisTarget(torch.tensor([0, 1.0, 0], dtype=D), rd, 0.3)]
            _, ok2, _, _ = self._ik(self.kin.tcp_g, tgt, down_axes)
            if ok2:
                return (float(c[0]), float(c[1])), rd
        return None

    def _insert(self, name, slot):
        self.reserved_slots.add(slot)
        H = torch.linalg.inv(self._gripper_T()) @ self._vial_T(name)
        bottom_g = H[:3, :3] @ torch.tensor([0, 0, VIAL_BOTTOM_Z], dtype=D) + H[:3, 3]
        axis_g = H[:3, 2]
        slot_w = self._slots_w()[slot]
        top = self._rack_top_z()
        up_axes = [AxisTarget(axis_g, UP, 0.3)]
        hover = torch.tensor([slot_w[0], slot_w[1], top + self.cfg.insert_hover + 0.03], dtype=D)
        q_hover, ok, pe, ae = self._ik(bottom_g, hover, up_axes)
        if not ok:
            self._log(f"{name}: no IK above slot {slot} ({pe*1000:.1f} mm, {math.degrees(ae):.1f} deg)")
            self.reserved_slots.discard(slot)
            self._fail_kind = "bad_slot"
            return False
        # how deep can we go before the gripper underside reaches the rack top?
        tcp_above_bottom = float((self.kin.tcp_g - bottom_g) @ axis_g)
        depth_limit = tcp_above_bottom + GRIPPER_UNDERSIDE_Y - self.cfg.rack_clearance  # tcp_g y is 0
        depth = min(self.cfg.insert_depth, depth_limit)
        self._log(f"{name}: rotating upright, insert into slot {slot} at depth {depth*1000:.0f} mm")
        # rotate upright where we are (away from the rack), then carry it over the slot
        G = self._gripper_T()
        tcp = G[:3, :3] @ self.kin.tcp_g + G[:3, 3]
        upright = torch.tensor([tcp[0], tcp[1], hover[2]], dtype=D)
        q_up, ok_up, _, _ = self._ik(bottom_g, upright, up_axes)
        if ok_up:
            yield from self._move_joints(q_up, 1.5)
        yield from self._move_joints(q_hover, 1.5)
        yield from self._wait_settled(60, tol=0.003)

        # closed-loop alignment on the measured vial pose, then descend
        target = hover.clone()
        target[2] = top + self.cfg.insert_hover
        corr = torch.zeros(3, dtype=D)
        for it in range(5):
            # refresh the in-hand transform (the vial may have shifted in the fingers)
            H = torch.linalg.inv(self._gripper_T()) @ self._vial_T(name)
            bottom_g = H[:3, :3] @ torch.tensor([0, 0, VIAL_BOTTOM_Z], dtype=D) + H[:3, 3]
            axis_g = H[:3, 2]
            up_axes = [AxisTarget(axis_g, UP, 0.3)]
            q_t, _, _, _ = self._ik(bottom_g, target + corr, up_axes, q_seed=self.q_cmd, iters=60)
            yield from self._move_joints(q_t, 0.4)
            yield from self._wait_settled(60, tol=0.002)
            V = self._vial_T(name)
            b = V[:3, :3] @ torch.tensor([0, 0, VIAL_BOTTOM_Z], dtype=D) + V[:3, 3]
            err = target - b
            err[2] = 0.0
            tilt = math.degrees(math.acos(min(1.0, float(V[2, 2]))))
            self._log(f"{name}: align {it}: xy error {float(err.norm())*1000:.1f} mm, tilt {tilt:.1f} deg")
            if err.norm() < 0.0007:
                break
            corr = corr + err
        start = target + corr
        end = start.clone()
        end[2] = top - depth
        # the vial is a tight fit in the slot, so pushing it in and backing the gripper out can nudge the rack a
        # little; the rack monitor ignores that and measures from where the rack ends up
        self._inserting = True
        try:
            yield from self._move_cart(bottom_g, lambda s: start + (end - start) * s, lambda s: up_axes, 1.2, label="insert descent")
            yield from self._wait_settled(30)
            yield from self._move_joints(self.q_cmd, 0.4, jaw_goal=JAW_OPEN)
            self._held = None
            yield from self._hold(20)
            # back the gripper out horizontally, then up
            G = self._gripper_T()
            app = -G[:3, 2]
            app_h = _unit(torch.tensor([app[0], app[1], 0.0], dtype=D))
            p0 = (G[:3, :3] @ self.kin.tcp_g + G[:3, 3]).clone()
            p1 = p0 - app_h * 0.05
            p2 = p1 + UP * 0.05
            keep = [AxisTarget(torch.tensor([0, 0, -1.0], dtype=D), app, 0.15)]
            yield from self._move_cart(self.kin.tcp_g, lambda s: p0 + (p1 - p0) * s, lambda s: keep, 0.7, label="insert back-out")
            yield from self._move_cart(self.kin.tcp_g, lambda s: p1 + (p2 - p1) * s, lambda s: keep, 0.5, label="insert lift-off")
        except BaseException:  # attempt timeout, or the scene was reset
            self._inserting = False
            raise
        self._inserting = False
        if self._episode is not None:
            self._rack_ref = self._rack_T()
        yield from self._hold(30)
        placed = self._in_rack(name)
        self._log(f"{name}: {'placed' if placed else 'NOT placed'} in slot {slot}")
        if not placed:
            self.reserved_slots.discard(slot)
        return placed
