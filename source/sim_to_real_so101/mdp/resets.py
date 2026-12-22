# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import math
import torch
import glob
import os
import yaml

from pxr import Gf, Sdf

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.sim import get_current_stage
from isaaclab.managers import SceneEntityCfg
from isaaclab.assets import Articulation, RigidObject
# Isaac Lab 3.x: isaacsim.core.prims.XFormPrim was removed; UsdFrameView is the USD-backed replacement.
# Quaternions are xyzw throughout Isaac Lab 3.x.
from isaaclab.sim.views import UsdFrameView

from ._compat import _t


def XFormPrim(prim_paths_expr: str) -> UsdFrameView:
    return UsdFrameView(prim_paths_expr)


def _first_prim_path(asset) -> str:
    """Isaac Lab 3.x: non-physics assets no longer expose prim_paths; resolve the first match of cfg.prim_path."""
    return sim_utils.find_matching_prims(asset.cfg.prim_path)[0].GetPath().pathString


# How a per-env prim path can be written: in a config, and after Isaac Lab 3.x resolved it on the scene's assets
_ENV_NS_PATTERNS = ("{ENV_REGEX_NS}", "/World/envs/env_[^/]+", "/World/envs/env_.*")


def _is_per_env_path(path: str) -> bool:
    return path.startswith(_ENV_NS_PATTERNS)


def _env_prim_path(path: str, env_id: int) -> str:
    """Prim path of one env from a per-env path ("{ENV_REGEX_NS}/X", or as resolved, "/World/envs/env_[^/]+/X").

    Raises on anything else, so a wrong path can't make an event silently skip every env.
    """
    for pattern in _ENV_NS_PATTERNS:
        if path.startswith(pattern):
            return f"/World/envs/env_{env_id}" + path[len(pattern):]
    raise ValueError(f"not a per-env prim path: {path!r}")


def _resolve_env_ids(env, env_ids) -> torch.Tensor:
    """Isaac Lab 3.x passes slice(None) (or None) for "all envs"; turn it into an index tensor."""
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.unwrapped.device)[env_ids if isinstance(env_ids, slice) else slice(None)]
    return env_ids




def reseed_scene(env, env_ids: torch.Tensor | None):
    """Reset event that seeds every RNG from the scene seed of the env being reset, so a scene is reproducible.

    Must be the first reset term (see :func:`seed_scenes_first`) and reset one env at a time: the reset terms draw
    from the global Python, NumPy and torch (CPU and CUDA) generators, batched over the envs being reset, so a
    scene can only be reproduced from its seed when its env is reset alone. The seed is read from
    ``env.scene_seeds[env_id]`` (set by the caller before the step that resets the env); envs without one, or a
    reset of several envs at once, are left unseeded.
    """
    seeds = getattr(env, "scene_seeds", None)
    env_ids = _resolve_env_ids(env, env_ids)
    if not seeds or len(env_ids) != 1:
        if seeds and any(seeds.get(int(i)) is not None for i in env_ids.tolist()):
            print(f"[WARNING] reseed_scene: {len(env_ids)} envs reset together, scene seeds not applied", flush=True)
        return
    seed = seeds.get(int(env_ids[0]))
    if seed is None:
        return
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)  # CPU and every CUDA device


def seed_scenes_first(events_cfg) -> None:
    """Add :func:`reseed_scene` as the first reset term of a task's events config (applied in definition order)."""
    from isaaclab.managers import EventTermCfg

    terms = dict(vars(events_cfg))
    terms.pop("reseed_scene", None)
    for k in list(vars(events_cfg)):
        delattr(events_cfg, k)
    setattr(events_cfg, "reseed_scene", EventTermCfg(func=reseed_scene, mode="reset"))
    for k, v in terms.items():
        setattr(events_cfg, k, v)


# Robot color palette based on WowRobo and Seeed Studio offerings
ROBOT_COLORS = {
    "orange": (0.876, 0.317, 0.132),
    "teal": (0.0, 0.8, 0.502),
    "white": (0.95, 0.95, 0.95),
    "black": (0.08, 0.08, 0.08),
}


def randomize_robot_color(env, 
    env_ids: torch.Tensor | None,
    color_names: list[str] = list(ROBOT_COLORS.keys()),
):
    """Randomly set robot color from predefined palette on each reset (independently per env)."""
    env_ids = _resolve_env_ids(env, env_ids)
    stage = get_current_stage()
    robot = env.scene["robot"]
    with Sdf.ChangeBlock():
        for env_id in env_ids.tolist():
            idx = torch.randint(0, len(color_names), (1,), device="cpu").item()
            path = _env_prim_path(robot.cfg.prim_path, env_id) + "/Looks/material_a_3d_printed/Shader"
            prim = stage.GetPrimAtPath(path)
            if prim.IsValid():
                prim.GetAttribute("inputs:diffuse_color_constant").Set(ROBOT_COLORS[color_names[idx]])


# Vial cap colors matching the printed caps. "blue" is the cap color authored in Vial_opaque.usda;
# "pink" and "red" keep the blue's saturation and brightness (HSV s=0.851, v=0.814) with the hue moved to 330 and
# 0 deg. Replace a value with the measured filament color to match the real caps more closely.
VIAL_CAP_COLORS = {
    "blue": (0.122, 0.322, 0.814),
    "pink": (0.814, 0.122, 0.468),
    "red": (0.814, 0.122, 0.122),
}


def randomize_vial_cap_color(
    env,
    env_ids: torch.Tensor | None,
    vials: list[str],
    color_names: list[str] = list(VIAL_CAP_COLORS.keys()),
    cap_shader_path: str = "/Looks/Vial_cap/Shader",
):
    """On reset, give each vial's cap an independently chosen color from VIAL_CAP_COLORS (envs being reset only)."""
    env_ids = _resolve_env_ids(env, env_ids)
    stage = get_current_stage()
    with Sdf.ChangeBlock():
        for env_id in env_ids.tolist():
            for vial_name in vials:
                shader = stage.GetPrimAtPath(_env_prim_path(env.scene[vial_name].cfg.prim_path, env_id) + cap_shader_path)
                if shader.IsValid():
                    idx = torch.randint(0, len(color_names), (1,), device="cpu").item()
                    shader.GetAttribute("inputs:diffuse_color_constant").Set(Gf.Vec3f(*VIAL_CAP_COLORS[color_names[idx]]))


def randomize_mat_rotation(
    env,
    env_ids: torch.Tensor | None,
    yaw_range: tuple[float, float] = (-0.3, 0.3),
    asset_cfg: SceneEntityCfg = None,
):
    """Randomize mat yaw rotation on reset.
    
    Args:
        yaw_range: Range of yaw rotation in radians (default ±0.3 rad ≈ ±17°).
    """
    env_ids = _resolve_env_ids(env, env_ids)
    asset = env.scene[asset_cfg.name]

    # Sample random yaw for each environment
    yaw = math_utils.sample_uniform(
        yaw_range[0], yaw_range[1], (len(env_ids),), device=env.unwrapped.device
    )
    # Keep roll and pitch at 0, add 90° base yaw (mat's default orientation)
    roll = torch.zeros_like(yaw)
    pitch = torch.zeros_like(yaw)
    base_yaw = torch.full_like(yaw, math.pi / 2)  # 90° in radians
    
    orientations = math_utils.quat_from_euler_xyz(roll, pitch, base_yaw + yaw)

    with Sdf.ChangeBlock():
        for k, env_id in enumerate(env_ids.tolist()):
            XFormPrim(prim_paths_expr=_env_prim_path(asset.cfg.prim_path, env_id)).set_local_poses(
                orientations=orientations[k:k + 1])


def randomize_camera_focal_length(
    env,
    env_ids: torch.Tensor | None,
    focal_length_range: tuple[float, float] = (12.0, 15.0),
    asset_cfg: SceneEntityCfg = None,
):
    """Randomize camera focal length on reset (affects field of view).
    
    Args:
        focal_length_range: Range of focal lengths in mm (default 12-15mm).
            Lower = wider FOV, higher = narrower FOV.
    """
    env_ids = _resolve_env_ids(env, env_ids)
    stage = get_current_stage()
    camera = env.scene[asset_cfg.name]

    with Sdf.ChangeBlock():
        for env_id in env_ids.tolist():
            prim = stage.GetPrimAtPath(_env_prim_path(camera.cfg.prim_path, env_id))
            if prim.IsValid():
                focal_attr = prim.GetAttribute("focalLength")
                if focal_attr.IsValid():
                    focal_attr.Set(math_utils.sample_uniform(
                        focal_length_range[0], focal_length_range[1], (1,), device="cpu").item())


# Cache for storing default poses read from USD
_default_poses_cache = {}


def randomize_camera_pose(
    env,
    env_ids: torch.Tensor | None,
    prim_path_pattern: str,
    pos_range: dict[str, tuple[float, float]] = None,
    rot_range: dict[str, tuple[float, float]] = None,
):
    """Randomize camera mount position and orientation relative to its USD default.
    
    Args:
        prim_path_pattern: Prim path pattern for the camera mount xform.
        pos_range: Dict with x, y, z keys and (min, max) tuple values in meters.
        rot_range: Dict with roll, pitch, yaw keys and (min, max) tuple values in radians.
    """
    if pos_range is None:
        pos_range = {}
    if rot_range is None:
        rot_range = {}
    
    env_ids = _resolve_env_ids(env, env_ids)
    stage = get_current_stage()
    prim_path = prim_path_pattern.replace("{ENV_REGEX_NS}", "/World/envs/env_.*")
    prims = sim_utils.find_matching_prims(prim_path)

    if not prims:
        return
    
    # Read and cache default pose from first prim on first call
    if prim_path_pattern not in _default_poses_cache:
        prim = prims[0]
        translate_attr = prim.GetAttribute("xformOp:translate")
        orient_attr = prim.GetAttribute("xformOp:orient")
        
        default_pos = (0.0, 0.0, 0.0)
        default_quat = (0.0, 0.0, 0.0, 1.0)  # xyzw identity
        
        if translate_attr.IsValid():
            val = translate_attr.Get()
            if val is not None:
                default_pos = (val[0], val[1], val[2])
        
        if orient_attr.IsValid():
            val = orient_attr.Get()
            if val is not None:
                default_quat = (val.GetImaginary()[0], val.GetImaginary()[1], val.GetImaginary()[2], val.GetReal())
        
        _default_poses_cache[prim_path_pattern] = {"pos": default_pos, "quat": default_quat}
    
    base_pos = _default_poses_cache[prim_path_pattern]["pos"]
    base_quat = _default_poses_cache[prim_path_pattern]["quat"]

    for env_id in env_ids.tolist():
        prim = stage.GetPrimAtPath(_env_prim_path(prim_path_pattern, env_id))
        if prim.IsValid():
            _set_random_camera_pose(prim, base_pos, base_quat, pos_range, rot_range)


def _set_random_camera_pose(prim, base_pos, base_quat, pos_range, rot_range):
    """Sample one pose offset and write it to the camera mount prim."""
    # Sample random offsets
    x = base_pos[0] + math_utils.sample_uniform(*pos_range.get("x", (0, 0)), (1,), device="cpu").item()
    y = base_pos[1] + math_utils.sample_uniform(*pos_range.get("y", (0, 0)), (1,), device="cpu").item()
    z = base_pos[2] + math_utils.sample_uniform(*pos_range.get("z", (0, 0)), (1,), device="cpu").item()
    
    # Sample rotation offsets and combine with base quaternion
    roll = math_utils.sample_uniform(*rot_range.get("roll", (0, 0)), (1,), device="cpu").item()
    pitch = math_utils.sample_uniform(*rot_range.get("pitch", (0, 0)), (1,), device="cpu").item()
    yaw = math_utils.sample_uniform(*rot_range.get("yaw", (0, 0)), (1,), device="cpu").item()
    
    delta_quat = math_utils.quat_from_euler_xyz(
        torch.tensor([roll]), torch.tensor([pitch]), torch.tensor([yaw])
    )[0]
    
    # Combine base quaternion with delta
    base_quat_tensor = torch.tensor([base_quat])
    final_quat = math_utils.quat_mul(base_quat_tensor, delta_quat.unsqueeze(0))[0]
    
    with Sdf.ChangeBlock():
        translate_attr = prim.GetAttribute("xformOp:translate")
        if translate_attr.IsValid():
            translate_attr.Set(Gf.Vec3d(x, y, z))
        orient_attr = prim.GetAttribute("xformOp:orient")
        if orient_attr.IsValid():
            # Gf.Quatd takes (real, i, j, k); final_quat is xyzw
            orient_attr.Set(Gf.Quatd(final_quat[3].item(), final_quat[0].item(), final_quat[1].item(), final_quat[2].item()))


def randomize_light_exposure(
    env,
    env_ids: torch.Tensor | None,
    exposure_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = None,
):

    env_ids = _resolve_env_ids(env, env_ids)
    stage = get_current_stage()
    asset = env.scene[asset_cfg.name]

    with Sdf.ChangeBlock():
        for env_id in env_ids.tolist():
            prim = stage.GetPrimAtPath(_env_prim_path(asset.cfg.prim_path, env_id))
            if prim.IsValid():
                prim.GetAttribute("inputs:exposure").Set(math_utils.sample_uniform(*exposure_range, (1,), device="cpu").item())


def randomize_sky_light(
    env,
    env_ids: torch.Tensor | None,
    exposure_range: tuple[float, float],
    temperature_range: tuple[float, float],
    textures_root: str,
    asset_cfg: SceneEntityCfg = None,
):
    """Random HDRI, exposure, colour temperature and yaw for the dome light.

    The tasks spawn one global dome at /World/sky_light: one sample, and resetting any env changes it for all.
    With a per-env dome (prim path under ``{ENV_REGEX_NS}``, as the IK agent sets up for several envs), each
    reset env gets its own sample and the other envs keep theirs.
    """
    env_ids = _resolve_env_ids(env, env_ids)
    asset = env.scene[asset_cfg.name]
    textures = sorted(glob.glob(os.path.join(textures_root, "*.exr")))  # sorted: the same seed picks the same sky
    if not textures:
        print("[WARNING] No textures found in the textures_root")
        return
    with open(os.path.join(textures_root, "yaw_mapping.yaml"), "r") as f:
        yaw_mappings = yaml.safe_load(f)

    path = asset.cfg.prim_path
    if _is_per_env_path(path):
        prim_paths = [_env_prim_path(path, int(i)) for i in env_ids.tolist()]
    else:
        prim_paths = [_first_prim_path(asset)]

    stage = get_current_stage()
    for prim_path in prim_paths:
        exposure = math_utils.sample_uniform(*exposure_range, (1,), device="cpu").item()
        temperature = math_utils.sample_uniform(*temperature_range, (1,), device="cpu").item()
        texture = textures[torch.randint(0, len(textures), (1,), device="cpu").item()]
        yaw_range = yaw_mappings.get(os.path.basename(texture), None) or (0.0, 0.0)
        yaw = math_utils.sample_uniform(float(yaw_range[0]), float(yaw_range[1]), (1,), device=env.unwrapped.device)
        zero = torch.zeros_like(yaw)
        orientations = math_utils.quat_from_euler_xyz(zero, zero, yaw)
        with Sdf.ChangeBlock():
            XFormPrim(prim_paths_expr=prim_path).set_local_poses(orientations=orientations)
            prim = stage.GetPrimAtPath(prim_path)
            if prim.IsValid():
                prim.GetAttribute("inputs:exposure").Set(exposure)
                prim.GetAttribute("inputs:colorTemperature").Set(temperature)
                prim.GetAttribute("inputs:texture:file").Set(Sdf.AssetPath(texture))


def random_asset_pose(
        env, 
        env_ids, 
        asset, 
        pose_range, 
        pos_offset
):

    env_ids = _resolve_env_ids(env, env_ids)
    root_states = _t(asset.data.default_root_pose)[env_ids].clone()
    pos_offset_list = [pos_offset.get(key, 0.0) for key in ["x", "y", "z"]]
    pos_offset = torch.tensor(pos_offset_list, device=asset.device)
    range_list = [
        pose_range.get(key, (0.0, 0.0))
        for key in ["x", "y", "z", "roll", "pitch", "yaw"]
    ]
    ranges = torch.tensor(range_list, device=asset.device)
    rand_samples = math_utils.sample_uniform(
        ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=asset.device
    )
    positions = (
        root_states[:, 0:3]
        + _t(env.scene.env_origins)[env_ids]
        + rand_samples[:, 0:3]
        + pos_offset
    )
    orientations_delta = math_utils.quat_from_euler_xyz(
        rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5]
    )
    orientations = math_utils.quat_mul(root_states[:, 3:7], orientations_delta)
    asset.write_root_pose_to_sim_index(
        root_pose=torch.cat([positions, orientations], dim=-1), env_ids=env_ids
    )
    return positions, orientations


def reset_vials_rack(
        env,
        env_ids: torch.Tensor,
        vials: list[str],
        rack: str,
        rack_pose_range: dict[str, tuple[float, float]],
        pose_range: dict[str, tuple[float, float]],
        fixed_vial_z: float,
        rack_placement_prob: float = 0.33,
):

    env_ids = _resolve_env_ids(env, env_ids)
    vial_objects: list[RigidObject | Articulation] = [
        env.scene[asset_name] for asset_name in vials
    ]

    rack = env.scene[rack]
    slots_xform_view = XFormPrim(prim_paths_expr=f"{rack.cfg.prim_path}/Body1/Mesh/top_[^/]*")  # Isaac Lab 3.x: full-path Python regex
    total_slots = len(slots_xform_view.prims)

    # randomize rack pose
    new_rack_positions, new_rack_orientations = random_asset_pose(env, env_ids, rack, rack_pose_range, {})
    # Clear velocities immediately after positioning
    zero_velocity = torch.zeros((len(env_ids), 6), device=rack.device)
    rack.write_root_velocity_to_sim_index(root_velocity=zero_velocity, env_ids=env_ids)

    placed_on_rack_indices = []
    if torch.rand(1, device=env.unwrapped.device).item() < rack_placement_prob:
        # Pick a random vial to place on the rack
        vial_idx = torch.randint(0, len(vial_objects), (1,), device=env.unwrapped.device).item()
        placed_on_rack_indices.append(vial_idx)
    
    slot_positions_local, slot_orientations_local = (_t(a).to(env.unwrapped.device) for a in slots_xform_view.get_local_poses())
    # Place selected vials on rack
    for vial_idx in placed_on_rack_indices:
        vial = vial_objects[vial_idx]
        
        # Select a random slot for this vial
        slot_idx = torch.randint(0, total_slots, (1,), device=env.unwrapped.device).item()
        
        # Thank you Sonnet lol
        # IMPORTANT: Cannot use get_world_poses() here because write_root_pose_to_sim() doesn't
        # update USD until sim.step(). Instead, manually compute slot positions from local transforms.
        # Transform slot positions from rack local frame to world frame using the NEW rack pose
        # For each environment, we need to transform the slot position
        slot_position_local = slot_positions_local[slot_idx].unsqueeze(0).repeat(len(env_ids), 1)
        slot_orientation_local = slot_orientations_local[slot_idx].unsqueeze(0).repeat(len(env_ids), 1)
        
        # Combine transforms: world_pose = rack_pose ⊕ slot_local_pose
        slot_position, slot_orientation = math_utils.combine_frame_transforms(
            new_rack_positions, new_rack_orientations, slot_position_local, slot_orientation_local
        )
        # slot_position and slot_orientation are already per-env tensors (shape: len(env_ids), 3/4)
        slot_pose = torch.cat([slot_position, slot_orientation], dim=-1)
        vial.write_root_pose_to_sim_index(root_pose=slot_pose, env_ids=env_ids)

        zero_velocity = torch.zeros((len(env_ids), 6), device=vial.device)
        vial.write_root_velocity_to_sim_index(root_velocity=zero_velocity, env_ids=env_ids)

    pose_range_z_fixed = {**pose_range, "z": (0.0, 0.0)}
    for i, v in enumerate(vial_objects):
        if i not in placed_on_rack_indices:
            default_z = _t(v.data.default_root_pose)[env_ids[0], 2].item()
            pos_offset = {"z": fixed_vial_z - default_z}
            _, _ = random_asset_pose(env, env_ids, v, pose_range_z_fixed, pos_offset)
            zero_velocity = torch.zeros((len(env_ids), 6), device=v.device)
            v.write_root_velocity_to_sim_index(root_velocity=zero_velocity, env_ids=env_ids)


# --------------------------------------------------------------------------------------------------
# Random layout: rack and vials anywhere in the arm's workspace, no overlaps
# --------------------------------------------------------------------------------------------------

# Vial_opaque.usda, vial root frame (+z towards the cap): body from z = -0.017 to 0.0995, radius 0.017.
_VIAL_BOTTOM_Z, _VIAL_TOP_Z, _VIAL_RADIUS = -0.017, 0.0995, 0.017
_VIAL_CENTRE_Z = 0.5 * (_VIAL_BOTTOM_Z + _VIAL_TOP_Z)
# Vial_rack_simple.usda: square footprint [0, 0.12] x [0, 0.12] in the rack root frame.
_RACK_SIZE = 0.12


def _vial_footprint(centre_xy: torch.Tensor, yaw: float, n: int = 11) -> torch.Tensor:
    """Points along a lying vial's axis (its footprint is these points inflated by the radius)."""
    half = 0.5 * (_VIAL_TOP_Z - _VIAL_BOTTOM_Z)
    d = torch.tensor([math.cos(yaw), math.sin(yaw)], device=centre_xy.device)
    t = torch.linspace(-half, half, n, device=centre_xy.device)
    return centre_xy[None] + t[:, None] * d[None]


def _dist_to_rack(points_xy: torch.Tensor, rack_centre: torch.Tensor, rack_yaw: float) -> torch.Tensor:
    """Distance from points to the rack's square footprint (0 inside)."""
    c, s = math.cos(rack_yaw), math.sin(rack_yaw)
    rel = points_xy - rack_centre[None]
    local = torch.stack([c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]], dim=-1)
    q = (local.abs() - _RACK_SIZE / 2).clamp_min(0)
    return q.norm(dim=-1)


def _sample_layout(n_vials, device, robot_xy, vial_radius, rack_radius, bearing, table_x, table_y,
                   vial_yaw_range, rack_yaw_range, gap, candidates=512, restarts=60):
    """Sample a rack (centre, yaw) and n_vials lying vials (centre, yaw) without overlaps.

    Each object is drawn from ``candidates`` vectorized proposals and the layout restarts if one
    doesn't fit. Returns None if no layout was found."""
    half = 0.5 * (_VIAL_TOP_Z - _VIAL_BOTTOM_Z)
    t = torch.linspace(-half, half, 11)
    hr = _RACK_SIZE / 2
    rack_local = torch.tensor([[-hr, -hr], [hr, -hr], [hr, hr], [-hr, hr]])
    robot_xy = robot_xy.cpu()

    def polar(rng, n):
        r = rng[0] + (rng[1] - rng[0]) * torch.rand(n)
        b = bearing[0] + (bearing[1] - bearing[0]) * torch.rand(n)
        return robot_xy + torch.stack([r * torch.cos(b), r * torch.sin(b)], -1)

    def uniform(rng, n):
        return rng[0] + (rng[1] - rng[0]) * torch.rand(n)

    def on_table(pts, margin):  # pts (K, M, 2) -> (K,)
        return ((pts[..., 0] >= table_x[0] + margin) & (pts[..., 0] <= table_x[1] - margin)
                & (pts[..., 1] >= table_y[0] + margin) & (pts[..., 1] <= table_y[1] - margin)).all(-1)

    for _ in range(restarts):
        # rack: every corner on the table
        rc, ry = polar(rack_radius, candidates), uniform(rack_yaw_range, candidates)
        R = torch.stack([torch.stack([ry.cos(), -ry.sin()], -1), torch.stack([ry.sin(), ry.cos()], -1)], -2)
        corners = rc[:, None] + rack_local[None] @ R.transpose(1, 2)
        ok = on_table(corners, 0.0).nonzero()[:, 0]
        if len(ok) == 0:
            continue
        i = ok[torch.randint(len(ok), (1,))].item()
        rack_c, rack_yaw = rc[i], float(ry[i])
        placed, placed_pts = [], []
        for _ in range(n_vials):
            vc, vy = polar(vial_radius, candidates), uniform(vial_yaw_range, candidates)
            d = torch.stack([vy.cos(), vy.sin()], -1)
            pts = vc[:, None] + t[None, :, None] * d[:, None]  # (K, 11, 2) points along each vial
            rel = pts - robot_xy
            r, b = rel.norm(dim=-1), torch.atan2(rel[..., 1], rel[..., 0])
            ok = ((r >= vial_radius[0]) & (r <= vial_radius[1] + half) & (b >= bearing[0]) & (b <= bearing[1])).all(-1)
            ok &= on_table(pts, _VIAL_RADIUS)
            c, s_ = math.cos(rack_yaw), math.sin(rack_yaw)
            rr = pts - rack_c
            loc = torch.stack([c * rr[..., 0] + s_ * rr[..., 1], -s_ * rr[..., 0] + c * rr[..., 1]], -1)
            ok &= (loc.abs() - hr).clamp_min(0).norm(dim=-1).min(-1).values >= _VIAL_RADIUS + gap
            for op in placed_pts:
                ok &= torch.cdist(pts, op[None].expand(len(pts), -1, -1)).flatten(1).min(-1).values >= 2 * _VIAL_RADIUS + gap
            idx = ok.nonzero()[:, 0]
            if len(idx) == 0:
                break
            j = idx[torch.randint(len(idx), (1,))].item()
            placed.append((vc[j].to(device), float(vy[j])))
            placed_pts.append(pts[j])
        if len(placed) == n_vials:
            return (rack_c.to(device), rack_yaw), placed
    return None


def reset_vials_rack_random_layout(
        env,
        env_ids: torch.Tensor,
        vials: list[str],
        rack: str,
        robot: str = "robot",
        vial_radius_range: tuple[float, float] = (0.17, 0.30),
        rack_radius_range: tuple[float, float] = (0.22, 0.29),
        bearing_range: tuple[float, float] = (-1.3, 1.3),
        table_x_range: tuple[float, float] = (0.06, 0.34),
        table_y_range: tuple[float, float] = (-0.22, 0.22),
        vial_yaw_range: tuple[float, float] = (-math.pi, math.pi),
        rack_yaw_range: tuple[float, float] = (-math.pi, math.pi),
        gap: float = 0.035,
        fixed_vial_z: float = 0.05,
        rack_placement_prob: float = 0.33,
):
    """Place the rack and the vials anywhere in the arm's workspace with random yaw, without overlaps.

    Positions are sampled in polar coordinates around the robot's base yaw axis (``*_radius_range``
    in metres, ``bearing_range`` in radians from +x) and must also stay on the table
    (``table_*_range``, env frame). Vials lie on their side at ``fixed_vial_z``; every vial keeps
    ``gap`` of free table to the rack and to the other vials (room for the open jaw). With
    probability ``rack_placement_prob`` one random vial starts standing in a random rack slot.
    Falls back to :func:`reset_vials_rack`'s fixed layout if no layout is found.

    ``env.vials_in_rack`` (``{env_id: k}``, set by the caller before the step that resets the env, like
    ``env.scene_seeds``) overrides the draw for that env: exactly ``k`` random vials start standing in ``k`` distinct
    random slots. The test eval uses it to start scenes with 3, 2 or 1 vials on the table.
    """
    env_ids = _resolve_env_ids(env, env_ids)
    device = env.unwrapped.device
    vial_objects = [env.scene[n] for n in vials]
    rack_obj = env.scene[rack]
    robot_obj = env.scene[robot]
    origins = _t(env.scene.env_origins)
    # one rack's slots (local to the rack, so the same in every env). The env-regex path would match every env's
    # rack: with N envs, N x the slots, and randperm(n_slots) below would draw differently than with one env, which
    # shifts every later draw of the reset (cap colours, sky) and changes the scene a seed makes
    slots_view = XFormPrim(prim_paths_expr=f"{_env_prim_path(rack_obj.cfg.prim_path, 0)}/Body1/Mesh/top_[^/]*")
    slot_pos_local, slot_rot_local = (_t(a).to(device) for a in slots_view.get_local_poses())
    n_slots = len(slots_view.prims)
    zero_vel = torch.zeros((1, 6), device=device)

    for env_id in env_ids.tolist():
        ids = torch.tensor([env_id], device=device)
        origin = origins[env_id]
        # the base's yaw axis sits ~2.3 cm in front of the robot root (SO-101 USD)
        root = _t(robot_obj.data.root_pos_w)[env_id] - origin
        robot_xy = root[:2] + torch.tensor([0.023, 0.021], device=device)

        forced = (getattr(env, "vials_in_rack", None) or {}).get(env_id)
        if forced is not None:
            if not 0 <= forced < min(len(vial_objects), n_slots + 1):
                raise ValueError(f"vials_in_rack[{env_id}] = {forced}: needs 0 to {len(vial_objects) - 1} vials")
            in_rack = torch.randperm(len(vial_objects))[:forced].tolist()
        else:
            in_rack = []
            if torch.rand(1).item() < rack_placement_prob:
                in_rack = [int(torch.randint(0, len(vial_objects), (1,)).item())]
        lying = [i for i in range(len(vial_objects)) if i not in in_rack]

        layout = _sample_layout(len(lying), device, robot_xy, vial_radius_range, rack_radius_range,
                                bearing_range, table_x_range, table_y_range, vial_yaw_range, rack_yaw_range, gap)
        if layout is None:
            print("[WARNING] random layout: no collision-free layout found, using the fixed layout"
                  + (f" (vials_in_rack {forced} not applied)" if forced else ""))
            reset_vials_rack(env, ids, vials, rack,
                             rack_pose_range={"x": (-0.04, 0.04), "y": (-0.01, 0.01), "yaw": (-0.5, 0.5)},
                             pose_range={"x": (-0.04, 0.04), "y": (-0.01, 0.01), "roll": (-0.3, 0.3), "yaw": (0.0, 0.0)},
                             fixed_vial_z=fixed_vial_z, rack_placement_prob=rack_placement_prob)
            continue
        (rack_c, rack_yaw), vial_poses = layout

        # rack: its root is the footprint's corner, rotate the centre offset into place
        q_rack_yaw = math_utils.quat_from_euler_xyz(torch.zeros(1, device=device), torch.zeros(1, device=device),
                                                    torch.tensor([rack_yaw], device=device))
        rack_default = _t(rack_obj.data.default_root_pose)[env_id]
        rack_quat = math_utils.quat_mul(q_rack_yaw, rack_default[3:7][None])
        c, s = math.cos(rack_yaw), math.sin(rack_yaw)
        corner_offset = torch.tensor([c * _RACK_SIZE / 2 - s * _RACK_SIZE / 2, s * _RACK_SIZE / 2 + c * _RACK_SIZE / 2], device=device)
        rack_pos = torch.cat([rack_c - corner_offset, rack_default[2:3]])[None] + origin[None]
        rack_obj.write_root_pose_to_sim_index(root_pose=torch.cat([rack_pos, rack_quat], -1), env_ids=ids)
        rack_obj.write_root_velocity_to_sim_index(root_velocity=zero_vel, env_ids=ids)

        # lying vials: default orientation lays the vial along +x; yaw it about the world z axis
        for i, (vc, vyaw) in zip(lying, vial_poses):
            v = vial_objects[i]
            q_yaw = math_utils.quat_from_euler_xyz(torch.zeros(1, device=device), torch.zeros(1, device=device),
                                                   torch.tensor([vyaw], device=device))
            quat = math_utils.quat_mul(q_yaw, _t(v.data.default_root_pose)[env_id, 3:7][None])
            axis = torch.tensor([math.cos(vyaw), math.sin(vyaw)], device=device)
            root_xy = vc - axis * _VIAL_CENTRE_Z
            pos = torch.tensor([root_xy[0], root_xy[1], fixed_vial_z], device=device)[None] + origin[None]
            v.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], -1), env_ids=ids)
            v.write_root_velocity_to_sim_index(root_velocity=zero_vel, env_ids=ids)

        # vials standing in random slots (slot local pose composed with the new rack pose)
        if forced is None:
            slots = [int(torch.randint(0, n_slots, (1,)).item()) for _ in in_rack]
        else:
            slots = torch.randperm(n_slots)[:len(in_rack)].tolist()
        for vi, k in zip(in_rack, slots):
            slot_pos, slot_quat = math_utils.combine_frame_transforms(
                rack_pos, rack_quat, slot_pos_local[k][None], slot_rot_local[k][None])
            v = vial_objects[vi]
            v.write_root_pose_to_sim_index(root_pose=torch.cat([slot_pos, slot_quat], -1), env_ids=ids)
            v.write_root_velocity_to_sim_index(root_velocity=zero_vel, env_ids=ids)
