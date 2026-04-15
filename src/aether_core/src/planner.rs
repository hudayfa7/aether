// SPDX-License-Identifier: Apache-2.0

use std::sync::Mutex;

use crate::cuda_bridge;
use crate::sampler::{sample_candidates, Pcg32};
use crate::voxel_grid::VoxelGrid;

const DEFAULT_DIM_X: usize = 100;
const DEFAULT_DIM_Y: usize = 100;
const DEFAULT_DIM_Z: usize = 50;
const DEFAULT_RESOLUTION: f32 = 0.2;
const RECENTER_MARGIN: f32 = 0.2;

struct PlannerConfig {
    num_candidates: usize,
    sample_radius: f32,
    max_ray_length: u32,
}

impl Default for PlannerConfig {
    fn default() -> Self {
        Self {
            num_candidates: 500,
            sample_radius: 8.0,
            max_ray_length: 40,
        }
    }
}

struct PlannerState {
    grid: VoxelGrid,
    config: PlannerConfig,
    rng: Pcg32,
    last_candidates: Vec<[f32; 3]>,
    last_gains: Vec<u32>,
    last_target_idx: Option<usize>,
    last_drone_pos: [f32; 3],
    last_target: [f32; 4],
}

static PLANNER_STATE: Mutex<Option<PlannerState>> = Mutex::new(None);

pub fn init() -> i32 {
    let mut state = PLANNER_STATE.lock().unwrap();

    let mut grid = VoxelGrid::new(
        DEFAULT_DIM_X,
        DEFAULT_DIM_Y,
        DEFAULT_DIM_Z,
        DEFAULT_RESOLUTION,
    );
    let half_x = DEFAULT_DIM_X as f32 * DEFAULT_RESOLUTION / 2.0;
    let half_y = DEFAULT_DIM_Y as f32 * DEFAULT_RESOLUTION / 2.0;
    let half_z = DEFAULT_DIM_Z as f32 * DEFAULT_RESOLUTION / 2.0;
    grid.set_origin(-half_x, -half_y, -half_z);

    *state = Some(PlannerState {
        grid,
        config: PlannerConfig::default(),
        rng: Pcg32::new(0xA37_4E2),
        last_candidates: Vec::new(),
        last_gains: Vec::new(),
        last_target_idx: None,
        last_drone_pos: [0.0; 3],
        last_target: [0.0; 4],
    });
    eprintln!(
        "[AETHER] Planner initialized (grid: {}x{}x{} @ {}m)",
        DEFAULT_DIM_X, DEFAULT_DIM_Y, DEFAULT_DIM_Z, DEFAULT_RESOLUTION
    );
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

    state.grid.insert_cloud(cloud, &[x, y, z]);

    let candidates = sample_candidates(
        &state.grid,
        [x, y, z],
        state.config.num_candidates,
        state.config.sample_radius,
        &mut state.rng,
    );

    if candidates.is_empty() {
        eprintln!("[AETHER] WARN: sampler found no valid candidates");
        state.last_candidates.clear();
        state.last_gains.clear();
        state.last_target_idx = None;
        return -1;
    }

    let gains =
        match cuda_bridge::compute_gains(&state.grid, &candidates, state.config.max_ray_length) {
            Ok(g) => g,
            Err(err) => {
                eprintln!("[AETHER] ERROR: CUDA raycast failed with code {}", err);
                return -1;
            }
        };

    let (best_idx, _) = gains
        .iter()
        .enumerate()
        .max_by_key(|(_, g)| *g)
        .expect("gains non-empty because candidates non-empty");

    let target = candidates[best_idx];
    let yaw = (target[1] - y).atan2(target[0] - x);

    target_out[0] = target[0];
    target_out[1] = target[1];
    target_out[2] = target[2];
    target_out[3] = yaw;

    eprintln!(
        "[AETHER] Plan: pos=({:.2}, {:.2}, {:.2}) → target=({:.2}, {:.2}, {:.2}) \
         yaw={:.2} gain={} (of {} candidates)",
        x,
        y,
        z,
        target[0],
        target[1],
        target[2],
        yaw,
        gains[best_idx],
        candidates.len()
    );

    state.last_candidates = candidates;
    state.last_gains = gains;
    state.last_target_idx = Some(best_idx);
    state.last_drone_pos = [x, y, z];
    state.last_target = [target[0], target[1], target[2], yaw];

    0
}

pub type GridStateSnapshot = ((f32, f32, f32), (u32, u32, u32), f32);

pub fn get_grid_state(buffer: &mut [u8]) -> Option<GridStateSnapshot> {
    let guard = PLANNER_STATE.lock().ok()?;
    let state = guard.as_ref()?;
    let data = state.grid.data();
    if buffer.len() < data.len() {
        return None;
    }
    buffer[..data.len()].copy_from_slice(data);
    let (ox, oy, oz) = state.grid.origin();
    let (dx, dy, dz) = state.grid.dims();
    Some((
        (ox, oy, oz),
        (dx as u32, dy as u32, dz as u32),
        state.grid.resolution(),
    ))
}

pub fn get_candidates(buffer: &mut [f32]) -> Option<usize> {
    let guard = PLANNER_STATE.lock().ok()?;
    let state = guard.as_ref()?;
    let max = (buffer.len() / 3).min(state.last_candidates.len());
    for (i, c) in state.last_candidates.iter().take(max).enumerate() {
        buffer[i * 3] = c[0];
        buffer[i * 3 + 1] = c[1];
        buffer[i * 3 + 2] = c[2];
    }
    Some(max)
}

pub fn get_gains(buffer: &mut [u32]) -> Option<usize> {
    let guard = PLANNER_STATE.lock().ok()?;
    let state = guard.as_ref()?;
    let max = buffer.len().min(state.last_gains.len());
    buffer[..max].copy_from_slice(&state.last_gains[..max]);
    Some(max)
}

pub fn get_last_target(target_out: &mut [f32; 4], drone_pos_out: &mut [f32; 3]) -> bool {
    let Ok(guard) = PLANNER_STATE.lock() else {
        return false;
    };
    let Some(state) = guard.as_ref() else {
        return false;
    };
    if state.last_target_idx.is_none() {
        return false;
    }
    *target_out = state.last_target;
    *drone_pos_out = state.last_drone_pos;
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel_grid::OCCUPIED;

    fn cuda_available() -> bool {
        std::env::var("CUDA_AVAILABLE").is_ok()
    }

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn test_guard() -> std::sync::MutexGuard<'static, ()> {
        TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn test_plan_without_init_fails() {
        let _g = test_guard();
        shutdown();

        let odom = [0.0_f32; 7];
        let cloud = [0.0_f32; 0];
        let mut target = [0.0_f32; 4];

        let result = compute_target(&odom, &cloud, &mut target);
        assert_eq!(result, -1);
    }

    fn ring_cloud(num_points: usize, radius: f32) -> Vec<f32> {
        let mut pts = Vec::with_capacity(num_points * 3);
        for i in 0..num_points {
            let angle = (i as f32 / num_points as f32) * std::f32::consts::TAU;
            pts.push(angle.cos() * radius);
            pts.push(angle.sin() * radius);
            pts.push(0.5);
        }
        pts
    }

    #[test]
    #[ignore]
    fn test_plan_target_is_not_in_occupied_voxel() {
        let _g = test_guard();
        if !cuda_available() {
            return;
        }

        assert_eq!(init(), 0);

        let odom = [0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let cloud = ring_cloud(200, 5.0);
        let mut target = [0.0_f32; 4];

        let result = compute_target(&odom, &cloud, &mut target);
        assert_eq!(result, 0, "planner should find a target on a ring cloud");

        {
            let guard = PLANNER_STATE.lock().unwrap();
            let state = guard.as_ref().expect("planner should be initialized");
            let (ix, iy, iz) = state
                .grid
                .world_to_grid(target[0], target[1], target[2])
                .expect("target should land inside the grid");
            assert_ne!(
                state.grid.get_voxel(ix, iy, iz),
                OCCUPIED,
                "target {:?} landed in OCCUPIED voxel ({}, {}, {})",
                [target[0], target[1], target[2]],
                ix,
                iy,
                iz,
            );
        }

        shutdown();
    }

    #[test]
    #[ignore]
    fn test_planning_cycle_under_budget() {
        let _g = test_guard();
        if !cuda_available() {
            return;
        }

        assert_eq!(init(), 0);

        let odom = [0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let cloud = ring_cloud(1000, 6.0);
        let mut target = [0.0_f32; 4];

        let _ = compute_target(&odom, &cloud, &mut target);

        let start = std::time::Instant::now();
        let result = compute_target(&odom, &cloud, &mut target);
        let elapsed = start.elapsed();

        assert_eq!(result, 0, "timed planning cycle should succeed");
        assert!(
            elapsed.as_millis() < 50,
            "planning cycle took {}ms, over 50ms Jetson budget",
            elapsed.as_millis()
        );

        eprintln!(
            "[AETHER] test_planning_cycle_under_budget: {}ms ({} us)",
            elapsed.as_millis(),
            elapsed.as_micros()
        );

        shutdown();
    }

    #[test]
    fn test_accessors_empty_before_first_cycle() {
        let _g = test_guard();
        shutdown();
        assert_eq!(init(), 0);

        let mut grid_buf = vec![0u8; DEFAULT_DIM_X * DEFAULT_DIM_Y * DEFAULT_DIM_Z];
        let result = get_grid_state(&mut grid_buf);
        assert!(result.is_some(), "grid state should be readable after init");
        let (origin, dims, res) = result.unwrap();
        assert_eq!(
            dims,
            (
                DEFAULT_DIM_X as u32,
                DEFAULT_DIM_Y as u32,
                DEFAULT_DIM_Z as u32
            )
        );
        assert_eq!(res, DEFAULT_RESOLUTION);
        assert!((origin.0 - -10.0).abs() < 1e-6);
        assert!((origin.1 - -10.0).abs() < 1e-6);
        assert!((origin.2 - -5.0).abs() < 1e-6);

        let mut cand_buf = vec![0.0f32; 1500];
        assert_eq!(get_candidates(&mut cand_buf), Some(0));
        let mut gain_buf = vec![0u32; 500];
        assert_eq!(get_gains(&mut gain_buf), Some(0));

        let mut target = [0.0f32; 4];
        let mut drone = [0.0f32; 3];
        assert!(!get_last_target(&mut target, &mut drone));

        shutdown();
    }

    #[test]
    #[ignore]
    fn test_ffi_accessors_copy_state() {
        let _g = test_guard();
        if !cuda_available() {
            return;
        }

        shutdown();
        assert_eq!(init(), 0);

        let odom = [0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let cloud = ring_cloud(500, 5.0);
        let mut target = [0.0_f32; 4];
        assert_eq!(compute_target(&odom, &cloud, &mut target), 0);

        let (stored_candidates, stored_gains, stored_target, stored_drone) = {
            let guard = PLANNER_STATE.lock().unwrap();
            let s = guard.as_ref().unwrap();
            (
                s.last_candidates.clone(),
                s.last_gains.clone(),
                s.last_target,
                s.last_drone_pos,
            )
        };
        assert!(
            !stored_candidates.is_empty(),
            "ring_cloud should yield candidates"
        );

        let mut cand_buf = vec![0.0f32; stored_candidates.len() * 3];
        let n = get_candidates(&mut cand_buf).expect("planner should be initialized");
        assert_eq!(n, stored_candidates.len());
        for (i, c) in stored_candidates.iter().enumerate() {
            assert_eq!(cand_buf[i * 3], c[0]);
            assert_eq!(cand_buf[i * 3 + 1], c[1]);
            assert_eq!(cand_buf[i * 3 + 2], c[2]);
        }

        let mut gain_buf = vec![0u32; stored_gains.len()];
        let n = get_gains(&mut gain_buf).expect("planner should be initialized");
        assert_eq!(n, stored_gains.len());
        assert_eq!(gain_buf, stored_gains);

        let mut small_cand = vec![0.0f32; 30];
        let n = get_candidates(&mut small_cand).unwrap();
        assert_eq!(n, 10);

        let mut tgt = [0.0f32; 4];
        let mut drn = [0.0f32; 3];
        assert!(get_last_target(&mut tgt, &mut drn));
        assert_eq!(tgt, stored_target);
        assert_eq!(drn, stored_drone);

        let total = DEFAULT_DIM_X * DEFAULT_DIM_Y * DEFAULT_DIM_Z;
        let mut grid_buf = vec![0u8; total];
        let (_, dims, _) = get_grid_state(&mut grid_buf).unwrap();
        assert_eq!(
            dims,
            (
                DEFAULT_DIM_X as u32,
                DEFAULT_DIM_Y as u32,
                DEFAULT_DIM_Z as u32
            )
        );
        assert!(grid_buf.iter().any(|&v| v != 0));

        let mut tiny_grid = vec![0u8; 10];
        assert!(get_grid_state(&mut tiny_grid).is_none());

        shutdown();
    }
}
