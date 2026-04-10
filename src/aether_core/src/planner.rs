// SPDX-License-Identifier: Apache-2.0

use std::sync::Mutex;

use crate::voxel_grid::VoxelGrid;

const DEFAULT_DIM_X: usize = 100;
const DEFAULT_DIM_Y: usize = 100;
const DEFAULT_DIM_Z: usize = 50;
const DEFAULT_RESOLUTION: f32 = 0.2;
const RECENTER_MARGIN: f32 = 0.2;

struct PlannerState {
    grid: VoxelGrid,
}

static PLANNER_STATE: Mutex<Option<PlannerState>> = Mutex::new(None);

pub fn init() -> i32 {
    let mut state = PLANNER_STATE.lock().unwrap();

    let mut grid = VoxelGrid::new(DEFAULT_DIM_X, DEFAULT_DIM_Y, DEFAULT_DIM_Z, DEFAULT_RESOLUTION);
    let half_x = DEFAULT_DIM_X as f32 * DEFAULT_RESOLUTION / 2.0;
    let half_y = DEFAULT_DIM_Y as f32 * DEFAULT_RESOLUTION / 2.0;
    let half_z = DEFAULT_DIM_Z as f32 * DEFAULT_RESOLUTION / 2.0;
    grid.set_origin(-half_x, -half_y, -half_z);

    *state = Some(PlannerState { grid });
    eprintln!("[AETHER] Planner initialized (grid: {}x{}x{} @ {}m)",
        DEFAULT_DIM_X, DEFAULT_DIM_Y, DEFAULT_DIM_Z, DEFAULT_RESOLUTION);
    0
}

pub fn shutdown() {
    let mut state = PLANNER_STATE.lock().unwrap();
    *state = None;
    eprintln!("[AETHER] Planner shut down");
}

pub fn compute_target(odom: &[f32], cloud: &[f32], target_out: &mut [f32]) -> i32 {
    let mut state_guard = PLANNER_STATE.lock().unwrap();
    let state = match state_guard.as_mut() {
        Some(s) => s,
        None => {
            eprintln!("[AETHER] ERROR: planner not initialized");
            return -1;
        }
    };

    let x = odom[0];
    let y = odom[1];
    let z = odom[2];

    if state.grid.needs_recenter(x, y, z, RECENTER_MARGIN) {
        state.grid.recenter(x, y, z);
        eprintln!("[AETHER] Grid recentered on ({:.2}, {:.2}, {:.2})", x, y, z);
    }

    let origin = [x, y, z];
    state.grid.insert_cloud(cloud, &origin);

    let directions: [(f32, f32, f32); 6] = [
        (2.0, 0.0, 0.0),
        (-2.0, 0.0, 0.0),
        (0.0, 2.0, 0.0),
        (0.0, -2.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.0, 0.0, -1.0),
    ];

    for (dx, dy, dz) in &directions {
        let tx = x + dx;
        let ty = y + dy;
        let tz = z + dz;

        if let Some((ix, iy, iz)) = state.grid.world_to_grid(tx, ty, tz) {
            if state.grid.get_voxel(ix, iy, iz) != crate::voxel_grid::OCCUPIED {
                target_out[0] = tx;
                target_out[1] = ty;
                target_out[2] = tz;
                target_out[3] = 0.0;

                eprintln!(
                    "[AETHER] Plan: pos=({:.2}, {:.2}, {:.2}) → target=({:.2}, {:.2}, {:.2})",
                    x, y, z, tx, ty, tz
                );
                return 0;
            }
        }
    }

    eprintln!("[AETHER] WARN: all candidate directions blocked");
    -1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_init_and_plan() {
        assert_eq!(init(), 0);

        let odom = [1.0_f32, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0];
        let cloud = [0.0_f32; 30];
        let mut target = [0.0_f32; 4];

        let result = compute_target(&odom, &cloud, &mut target);
        assert_eq!(result, 0);
        assert!((target[0] - 3.0).abs() < 1e-6);
        assert!((target[1] - 2.0).abs() < 1e-6);
        assert!((target[2] - 3.0).abs() < 1e-6);

        shutdown();
    }

    #[test]
    fn test_plan_without_init_fails() {
        shutdown();

        let odom = [0.0_f32; 7];
        let cloud = [0.0_f32; 0];
        let mut target = [0.0_f32; 4];

        let result = compute_target(&odom, &cloud, &mut target);
        assert_eq!(result, -1);
    }

    #[test]
    fn test_plan_avoids_occupied() {
        assert_eq!(init(), 0);

        let odom = [0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];

        let cloud = [2.0_f32, 0.0, 0.0];
        let mut target = [0.0_f32; 4];

        let result = compute_target(&odom, &cloud, &mut target);
        assert_eq!(result, 0);

        let is_at_occupied = (target[0] - 2.0).abs() < 1e-6
            && (target[1] - 0.0).abs() < 1e-6
            && (target[2] - 0.0).abs() < 1e-6;
        assert!(!is_at_occupied, "Target should avoid occupied voxel");

        shutdown();
    }
}
