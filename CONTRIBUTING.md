# Contributing

AETHER is a personal, experimental showcase of how I design and build an exploration planner for drones. It is not a
product, and it runs only in simulation. Issues and questions are welcome. Pull requests may be declined, so open an
issue first to talk about the change.

## Build and test

Set-up and build: [Requirements](README.md#requirements) and [Build and fly](README.md#build-and-fly). Every test
command: [Tests](README.md#tests). Before a pull request, after `colcon build` and with both setup files sourced, run
at least these from the workspace root, plus the `pytest` suite of each Python package you changed:

```bash
cargo test --manifest-path src/aether_core/Cargo.toml --release
colcon test --packages-select aether_ros_bridge && colcon test-result --verbose
```

## Conventions

- Commit subjects: `area: short description`.
- Comments only when the code cannot show the reason: one short line.
- Tests are functional and named for the rule they check.
- A change that can affect flight says which scored flight was run (`scripts/sim_headless.sh`) and its result.
- Any byte change under `scripts/aether_harness/verdict/` needs a new `JUDGE_VERSION` (`verdict/__init__.py`) and a
  re-pin of the version and fingerprint in `scripts/aether_harness/tests/test_p3_judge_freeze.py`.

## Licence

Contributions are made under the Apache License 2.0, the licence of this repository.
