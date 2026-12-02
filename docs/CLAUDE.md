# AETHER: notes for AI agents

AETHER is a personal, experimental exploration planner for drones: Rust planner, CUDA raycaster, C++ ROS 2 node, Python pilot.
It runs only in simulation (PX4 v1.14.3 SITL, Gazebo Garden, ROS 2 Humble). One drone is validated; the swarm layer is not.
Design: docs/DESIGN.md

## Layout

- `src/aether_core`: the planner (Rust in `src/`, CUDA kernel in `cuda/`, FFI header made by cbindgen in `build.rs`).
- `src/aether_ros_bridge`: the C++ ROS 2 node, `launch/`, `config/`, `test/`.
- `src/aether_pilot`: the Python pilot (planner target to PX4 offboard setpoints).
- `src/aether_scenario_gen`: optional world generator and coverage scorer.
- `scripts/`: `sim_headless.sh` (one scored flight), PX4 helpers. `scripts/aether_harness`: the flight harness; `verdict/` is the judge.
- `worlds/demo`: the two four-room test maps. `models/`: vendored Gazebo models. `docker/`: x86 simulation image.

## Commands (from the workspace root)

- Build: source `/opt/ros/humble/setup.bash` and `~/px4_ros_com_ws/install/setup.bash`, then `colcon build`.
  It needs the cbindgen CLI (`cargo install cbindgen --version 0.29.2 --locked`) and nvcc 12.8 or newer on PATH or in `/usr/local/cuda/bin`
  (developed on CUDA 13.0; `AETHER_CUDA_ARCH=86` builds for that one architecture).
- Rust tests: `cargo test --manifest-path src/aether_core/Cargo.toml --release`
  - This skips the `#[ignore]` tests: GPU, live Zenoh and wall-clock bounds. Run them with
    `CUDA_AVAILABLE=1 cargo test --manifest-path src/aether_core/Cargo.toml --release -- --ignored` on an idle machine.
- C++ tests: `colcon test --packages-select aether_ros_bridge && colcon test-result --verbose`
- Python tests, one suite per command, with both setup files sourced (else the rclpy, px4_msgs and launch tests skip):
  - `python3 -m pytest src/aether_pilot/test`
  - `python3 -m pytest src/aether_scenario_gen/test`
  - `python3 -m pytest src/aether_ros_bridge/test`
  - `python3 -m pytest scripts/test_px4_odom_shim.py scripts/test_clean_workspace.py`
  - `cd scripts/aether_harness/tests && python3 -m pytest -q`
- One scored flight: `scripts/sim_headless.sh --world worlds/demo/seed_42_rooms.sdf --run-id NAME`
  - It runs `colcon build` first unless `--no-build`. Second map: `worlds/demo/seed_43_rooms.sdf`.
  - Exit 0 = PASS, 1 = FAIL, 2 = infrastructure error or VOID.
  - Results: `logs_local/runs/NAME/summary.md` and `verdict.json`; if that folder is not empty, `NAME-2`, `NAME-3` and so on.
  - Run nothing else heavy during a flight.

## Rules

- Pass bar for one flight: the drone stops on its own (DONE held 60 s), flight-band coverage at least 90 %, every room
  entered, zero contacts. Give-ups (clusters retired at DONE) are reported, not gated.
- Any byte change under `scripts/aether_harness/verdict/` needs a new `JUDGE_VERSION` (`verdict/__init__.py`) and a re-pin of
  the version and fingerprint in `scripts/aether_harness/tests/test_p3_judge_freeze.py`.
- `px4_msgs` must be the PX4 v1.14.3 build (the scripts source it from `~/px4_ros_com_ws`). A newer one breaks flights.
  A drone that hovers or will not explore: check `/odom` and the `px4_msgs` version before blaming the planner.
- Comments only when the code cannot show the reason: one short line, no history, no ids, no pointers to private notes.
- Tests are functional. Name new tests for the rule they check; some existing names still carry internal step ids.
- Commit subjects: `area: short description`.
- Simulation only. Real hardware, Isaac Sim and other ROS, PX4 or Gazebo versions are out of scope.
