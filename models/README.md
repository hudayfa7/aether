# Vendored Gazebo models

The simulated drone is PX4's `x500_depth` (an `x500` quadrotor carrying an
OAK-D Lite depth camera). Upstream, `x500_depth` pulls the camera from Fuel
(`https://fuel.gazebosim.org/1.0/RudisLaboratories/models/OakD-Lite`) and
that camera's depth sensor carries a flat `<topic>depth_camera</topic>`, so
every drone in a multi-drone world publishes its cloud on the SAME gz topic
(`/depth_camera/points`) and the per-drone bridges collide. This directory holds the two models with that fixed:

| Model | Source | Change |
|-------|--------|--------|
| `OakD-Lite/` | Fuel `RudisLaboratories/OakD-Lite` v1 (`model.sdf`, `model.config`, `meshes/OakDLite.dae`) | Both flat sensor `<topic>` elements removed (`camera` on IMX214, `depth_camera` on StereoOV7251) so gz auto-scopes every sensor topic per model: `/world/<world>/model/x500_depth_K/link/OakD-Lite/base_link/sensor/StereoOV7251/depth_image/points` — the path the N-drone launcher's bridge YAML consumes. The mesh URI is the upstream `model://OakD-Lite/meshes/OakDLite.dae` (Fuel's cache rewrites it to an https URL; the repo copy resolves locally, no network). Thumbnails not vendored. |
| `x500_depth/` | PX4-Autopilot v1.14.3 `Tools/simulation/gz/models/x500_depth/` | The OakD include URI changed from the Fuel URL to `model://OakD-Lite`. Everything else (model name `x500-Depth`, the `x500` include, the `CameraJoint`) is byte-identical to PX4's, so the spawned entity name (`x500_depth_K`, assigned by PX4's gz_bridge from `PX4_GZ_MODEL=x500_depth` + `-i K`), every topic path, the camera TF frame and the harness truth grep are unchanged. `x500` itself still resolves from PX4's models dir. |

## How it is wired

PX4's gz_bridge does not read the model file itself — it sends
`x500_depth/model.sdf` to the gz server's `/world/<w>/create` service, and the
SERVER resolves that name by walking `GZ_SIM_RESOURCE_PATH` in order. So the
repo's `models/` dir must be FIRST on the gz server's resource path:

* headless harness (`scripts/sim_headless.sh`): the orchestrator starts the
  gz server with `<ws>/models` prepended (`n_drone_layout.gz_resource_path`).
* one-command launcher (`aether_n_drones_full.launch.py px4_owned:=true`):
  every PX4 process gets `GZ_SIM_RESOURCE_PATH=<models_dir>:<inherited>`
  (launch arg `models_dir`, default `$AETHER_WS/models` or `~/aether_ws/models`).
  PX4's `gz_env.sh` APPENDS its own models/worlds dirs to that value, so the
  repo dir stays first when drone-1 PX4 spawns the server.
* manual bring-up: `export GZ_SIM_RESOURCE_PATH=/path/to/aether_ws/models:$GZ_SIM_RESOURCE_PATH`
  before starting gz / PX4.

A pristine or absent Fuel cache works.

## Licensing and attribution

* **OakD-Lite** — "OakD-Lite" by Benjamin Perseghetti, Rudis Laboratories
  (<https://app.gazebosim.org/RudisLaboratories/fuel/models/OakD-Lite>),
  licensed under the Creative Commons Attribution 4.0 International License
  (CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>; full text in
  `OakD-Lite/LICENSE.CC-BY-4.0`). Modified for AETHER as described above
  (sensor `<topic>` elements removed; thumbnails omitted). Fuel metadata at
  vendoring time: `license_id 2`, `license_name "Creative Commons Attribution
  4.0 International"`, version 1, uploaded 2022-09-04.
* **x500_depth** — from PX4-Autopilot v1.14.3 (`Tools/simulation/gz/models/x500_depth/`),
  Copyright (c) PX4 Development Team, BSD-3-Clause
  (<https://github.com/PX4/PX4-Autopilot/blob/v1.14.3/LICENSE>). Modified
  as described above.

These files are third-party content redistributed under their own licenses;
they are not covered by AETHER's Apache-2.0 licence.
