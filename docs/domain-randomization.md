# What the tasks randomize on reset

Every reset runs the task's event terms (`mode="reset"`). This page lists what each vial task randomizes,
so you know what a recorded or evaluated episode can vary in. Values are taken from
`tasks/task_env_cfg.py` and `tasks/vials_to_rack_env_cfg.py`. Implementations are in `mdp/resets.py`.

## All vial tasks (`Vials-To-Rack`, `-Eval`, `-NoWalls`, and their DR variants)

| Event | What changes | Range |
|---|---|---|
| `reset_vials_setup` (non-DR tasks: fixed layout) | Rack pose | x ±4 cm, y ±1 cm, yaw ±0.5 rad (±29°) |
| | Vial poses (lying on their side at z = 0.05 m, each in its own lane) | x ±4 cm, y ±1 cm, roll ±0.3 rad |
| | One vial starts in a random rack slot | with probability 0.33 |
| `reset_lightbox_light_exposure` | Lightbox RectLight exposure | −3 to +1 EV |
| `reset_camera_ego_fov` | Wrist camera focal length | 12–15 mm (no-walls/hex-nut camera: 21.92 mm ±10%) |
| `reset_camera_external_pose` | External D455 mount pose | ±2 cm x/y, ±1 cm z, ±0.05 rad (±3°) roll/pitch/yaw |
| `reset_mat_rotation` | Mat yaw (not in no-walls tasks; they have no mat) | ±0.1 rad |
| `reset_set_robot_visual_material` | Robot color | orange only |

## Added or widened in the domain-randomized tasks (`-DR`, `-DR-Eval`, `-NoWalls-DR`)

| Event | What changes | Range |
|---|---|---|
| `reset_set_robot_visual_material` | Robot color (`ROBOT_COLORS`) | orange, teal, white, black |
| `reset_vial_cap_color` | Each vial's cap color, chosen independently (`VIAL_CAP_COLORS`) | blue, pink, red |
| `reset_sky_light` | HDRI dome light: texture (random `.exr` from `assets/hdri`), exposure, color temperature, yaw (per-texture range from `yaw_mapping.yaml`) | exposure −4 to +3 EV, 2500–9500 K |
| `reset_mat_rotation` | Mat yaw (not in no-walls) | ±0.3 rad (±17°) |
| `reset_vials_setup` (random layout, replaces the fixed one) | Rack centre, measured from the base's yaw axis | 22–29 cm out, bearing ±1.3 rad (±75°) from +x, any yaw, all corners on the table |
| | Vials, lying on their side at z = 0.05 m | centre 17–30 cm out, bearing ±75°, any yaw (cap in any direction) |
| | Clearance | ≥ 35 mm of free table between each vial and the rack and between vials (room for the open jaw) |
| | Table area | x 0.06–0.34 m, y ±0.22 m (far edge kept inside the external camera view) |
| | One vial starts in a random rack slot | with probability 0.33 |

The `-Eval` task uses the non-DR events (orange robot, blue caps, no sky light, fixed layout). `-DR-Eval` uses
the DR events.

**With several envs** (`num_envs > 1`), every event samples each reset env on its own, except the sky. The DR
tasks spawn a single global dome light (`/World/sky_light`), so `reset_sky_light` draws one sample, and resetting
any env changes the sky in all of them. The IK agent gives each env its own dome when it runs more than one env
(see [ik-pick-place.md](ik-pick-place.md#running-several-envs-in-parallel)), and the event then draws one sky per
reset env.

## Random layout

`reset_vials_rack_random_layout` in `mdp/resets.py` rejection-samples the rack first, then each lying vial:

- **Proposals.** Each object draws 512 proposals at once, uniform in its radius and bearing range plus yaw.
- **Checks.** Each proposal is tested vectorized against the table bounds, the rack's square footprint and the
  vials already placed. A vial's footprint is 11 points along its axis, inflated by its 17 mm radius.
- **Restarts.** If nothing fits, the layout restarts (up to 60 times). If that still fails, the reset falls back
  to the fixed layout, so an episode never starts with the previous episode's poses.

Verified on 2026-12-06:
- **Sampler:** 500 layouts with 3 lying vials, 0 failures, about 23 ms per reset. The smallest gap was 35 mm.
- **In the sim:** 28 resets of `-NoWalls-DR` gave no overlaps. Gaps after settling were ≥ 34 mm, and a vial was
  pre-placed in a slot in 7 of 28.
- **Solvability:** the IK agent ([ik-pick-place.md](ik-pick-place.md)) placed 13 of 13 vials over 5 episodes.

To change it, edit the `reset_vials_setup` params in `VialsToRackEventDRCfg`:
- **Workspace:** `vial_radius_range`, `rack_radius_range` and `bearing_range` (polar, around the base's yaw axis)
  and `table_x_range` / `table_y_range` (env frame).
- **Spacing:** `gap`.
- **Yaw:** `vial_yaw_range` and `rack_yaw_range`, function arguments that default to any yaw.

On `-DR` (the task with walls) the mat also rotates by up to ±17°. Near a corner of the table area, a vial can
then lie partly off the 6 mm mat. Shrink `table_x_range` / `table_y_range` in that task if that matters.

## Vial cap colors

The caps are 3D-printed in blue and pink filament. `VIAL_CAP_COLORS` in `mdp/resets.py`:

| Name | RGB (`diffuse_color_constant`) | Hex | Notes |
|---|---|---|---|
| `blue` | (0.122, 0.322, 0.814) | `#1f52d0` | The cap color authored in `Vial_opaque.usda`. Non-DR tasks always show this. |
| `pink` | (0.814, 0.122, 0.468) | `#d01f77` | Same HSV saturation (0.851) and brightness (0.814) as the blue, hue moved from 222.6° to 330°. |
| `red` | (0.814, 0.122, 0.122) | `#d01f1f` | The same, hue 0°. Added 2026-12-13 for the next data collection; real red caps are still to be printed. |

How it works: the event sets `inputs:diffuse_color_constant` on `<vial>/Looks/Vial_cap/Shader` (OmniPBR), the same
way robot color randomization sets the robot's material.

To change it:
- **Match the real filament:** replace the RGB value in `VIAL_CAP_COLORS`, for example with a value measured from a
  photo under the lightbox light. Values are 0–1 floats.
- **Add a filament color:** add an entry to `VIAL_CAP_COLORS`. The DR config uses all keys, so nothing else needs to change.
- **Fix one color for a task:** pass `"color_names": ["pink"]` in that task's `reset_vial_cap_color` params.

Verified on 2026-12-06: over 8 resets of `Vials-To-Rack-DR` the caps came out all blue, all pink and mixed.
`Vials-To-Rack` stayed all blue. Pink renders correctly in the external D455 camera.

Checked on 2026-12-13 (`-NoWalls-DR`, blue, pink and red caps side by side, hue and saturation of the cap pixels
in the external D455 image):

| Sky light | Red | Pink | Blue |
|---|---|---|---|
| The scene's own exposure (-1.7), 2,500 / 6,500 / 9,500 K | 2° / 0.71 | 327–330° / 0.64–0.71 | 216° / 0.60–0.63 |
| Exposure 3 (the top of the range), 2,500 K | 28° / 0.72 (orange) | 6° / 0.41 (looks red) | 28° / 0.16 (grey) |
| Exposure 3, 6,500 / 9,500 K | 10–12° / 0.38 | 318–320° / 0.30 | 210° / 0.17 |

The lightbox lamp dominates unless the sky is near the top of its exposure range, so the colour temperature
barely shows. At the bright, warm corner of the range the three caps stay distinct from each other, but a pink
cap looks like a red one in normal light, so colour names hold only relative to the other caps in the image.

## Lessons learned

- **Changing a material color on reset is cheap and needs no new USD**: set the shader input inside `Sdf.ChangeBlock()`.
  Find the shader path in the asset's `.usda` (`def Material` → `def Shader`) and append it to the entity's
  `cfg.prim_path`.
- **Event terms are inherited.** Put DR-only terms in `VialsToRackEventDRCfg`, and `-DR`, `-DR-Eval` and `-NoWalls-DR`
  all get them. To drop a term in a subclass, set it to `None` (as the no-walls variants do for `reset_mat_rotation`).
- **Random layouts: one-at-a-time rejection sampling failed on about 5% of resets** (14 of 300 with three
  vials, ~280 ms each). Placing objects one by one can box the last vial out. Drawing 512 proposals per object
  vectorized and restarting the layout brought it to 0 of 500 at ~23 ms.
- **Isaac Lab 3.x resolves `{ENV_REGEX_NS}` to `/World/envs/env_[^/]+`, not `env_.*`.** That's the form an
  asset's `cfg.prim_path` has at runtime. A per-env event that built each env's path by replacing `env_.*`
  produced paths that matched nothing, and because it skipped invalid prims, every colour, light and camera event
  silently did nothing with several envs (all robots the default yellow, all caps blue). `_env_prim_path` in
  `mdp/resets.py` now handles every form and raises on anything else.
- **With several envs, instanced meshes use env 0's material.** The robot USD makes each link's `visuals` prim
  instanceable, so every env shares one copy of the meshes, and their material binding resolves through env 0.
  Each env's `Looks/material_a_3d_printed` got its own colour, but all robots rendered env 0's. Per-env material
  randomization needs those prims de-instanced (`uninstance_env_visuals` in `utils/multi_env_render.py`; the IK
  agent does it for `num_envs > 1`). The caps were fine: the vial USD isn't instanced.
- **A reset event that counts prims with the env-regex path counts every env's.** `reset_vials_rack_random_layout`
  found the rack slots with `{rack prim path}/Body1/Mesh/top_[^/]*`, which matches all envs' racks, so with N
  envs `torch.randperm(n_slots)` drew from N x the slots and shifted every later draw of a seeded reset (the cap
  colours and the sky changed; see the lesson in [policy-evaluation.md](policy-evaluation.md)). Build such paths
  for one env with `_env_prim_path(path, env_id)`.
- **Test scripts must call `env.reset()` inside `torch.inference_mode()`** if they step inside it. Otherwise
  observation terms that update buffers in place (e.g. `any_vial_grasped`) fail with
  "Inplace update to inference tensor outside InferenceMode is not allowed".
