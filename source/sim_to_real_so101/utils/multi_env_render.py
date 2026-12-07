"""Make every env's camera images independent of how many envs run in parallel.

Isaac Lab's RTX scene partitioning (on by default) tags each ``/World/envs/env_i`` with a partition token,
so a camera only sees its own env's geometry. Two things are not covered, and both were measured on the
NoWalls task with randomization off (env 0's images, 1 env vs 4 envs):

* **Lights are not partitioned.** Every env's lights light every env: N copies of the room's DistantLight
  (infinite range) add up, and the external camera's mean brightness went from 150 to 175.
  :func:`partition_env_lights` gives each light its env's partition token; brightness is then 150 for any N.
* **Depth of field scales with the tile grid.** The cameras render into one tiled image, ``ceil(sqrt(N))``
  tiles wide, and RTX sizes the DOF blur against the whole image, so a camera with DOF (the wrist camera,
  ``f_stop`` 100) gets blurrier as N grows (2 or 4 envs: 2x, 9 envs: 3x). :func:`compensate_tiled_dof`
  multiplies ``fStop`` by the grid width, which brings the sharpness back to the single-env level.

Call both after the env is created (``gym.make``); they edit the USD stage and are no-ops for one env.
"""

from __future__ import annotations

import math


def _env_roots(stage, num_envs):
    for i in range(num_envs):
        prim = stage.GetPrimAtPath(f"/World/envs/env_{i}")
        if prim.IsValid():
            yield i, prim


def partition_env_lights(env) -> int:
    """Tag every light under each env root with that env's RTX scene-partition token. Returns the count."""
    import omni.usd
    from pxr import Sdf, Usd, UsdLux

    u = env.unwrapped
    if u.num_envs <= 1:
        return 0
    stage = omni.usd.get_context().get_stage()
    n = 0
    for i, root in _env_roots(stage, u.num_envs):
        for prim in Usd.PrimRange(root):
            if prim.HasAPI(UsdLux.LightAPI):
                attr = prim.CreateAttribute("omni:scenePartition", Sdf.ValueTypeNames.Token, False,
                                            Sdf.VariabilityUniform)
                attr.Set(f"env_{i}")
                n += 1
    return n


def compensate_tiled_dof(env) -> list[str]:
    """Scale ``fStop`` of every env camera with depth of field by the tile-grid width. Returns the cameras."""
    import omni.usd
    from pxr import Usd, UsdGeom

    u = env.unwrapped
    cols = math.ceil(math.sqrt(u.num_envs))
    if cols <= 1:
        return []
    stage = omni.usd.get_context().get_stage()
    changed = []
    for i, root in _env_roots(stage, u.num_envs):
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdGeom.Camera):
                continue
            attr = UsdGeom.Camera(prim).GetFStopAttr()
            f_stop = attr.Get()
            if f_stop and f_stop > 0:
                attr.Set(f_stop * cols)
                if i == 0:
                    changed.append(f"{prim.GetName()} f/{f_stop:g} -> f/{f_stop * cols:g}")
    return changed
