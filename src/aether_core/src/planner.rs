// SPDX-License-Identifier: Apache-2.0

use std::collections::VecDeque;
use std::sync::Mutex;

use crate::cuda_bridge;
use crate::graph::{NodeId, TopologicalGraph};
use crate::sampler::{sample_candidates, Pcg32};
use crate::voxel_grid::VoxelGrid;

const DEFAULT_DIM_X: usize = 100;
const DEFAULT_DIM_Y: usize = 100;
const DEFAULT_DIM_Z: usize = 50;
const DEFAULT_RESOLUTION: f32 = 0.2;
const RECENTER_MARGIN: f32 = 0.2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Local,
    Global,
}

struct PlannerConfig {
    num_candidates: usize,
    sample_radius: f32,
    max_ray_length: u32,
    gain_threshold: u32,
    hysteresis_k: u32,
    arrival_radius: f32,
    node_spacing: f32,
    edge_max_length: f32,
}

impl Default for PlannerConfig {
    fn default() -> Self {
        Self {
            num_candidates: 500,
            sample_radius: 8.0,
            max_ray_length: 40,
            gain_threshold: 50,
            hysteresis_k: 3,
            arrival_radius: 1.0,
            node_spacing: 5.0,
            edge_max_length: 15.0,
        }
    }
}

struct PlannerState {
    grid: VoxelGrid,
    graph: TopologicalGraph,
    config: PlannerConfig,
    rng: Pcg32,
    mode: Mode,
    low_gain_streak: u32,
    global_path: Option<VecDeque<NodeId>>,
    global_target: Option<NodeId>,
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

    let config = PlannerConfig::default();
    let graph = TopologicalGraph::new(config.node_spacing, config.edge_max_length);

    *state = Some(PlannerState {
        grid,
        graph,
        config,
        rng: Pcg32::new(0xA37_4E2),
        mode: Mode::Local,
        low_gain_streak: 0,
        global_path: None,
        global_target: None,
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

    state.graph.insert_node_if_needed([x, y, z], &state.grid);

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

    let (best_idx, best_gain_ref) = gains
        .iter()
        .enumerate()
        .max_by_key(|(_, g)| *g)
        .expect("gains non-empty because candidates non-empty");
    let best_gain = *best_gain_ref;
    let local_candidate = candidates[best_idx];

    let chosen = state.update_and_select_target([x, y, z], local_candidate, best_gain);

    target_out[0] = chosen[0];
    target_out[1] = chosen[1];
    target_out[2] = chosen[2];
    target_out[3] = chosen[3];

    eprintln!(
        "[AETHER] Plan[{:?}]: pos=({:.2}, {:.2}, {:.2}) → target=({:.2}, {:.2}, {:.2}) \
         yaw={:.2} gain={} streak={} (of {} candidates)",
        state.mode,
        x,
        y,
        z,
        chosen[0],
        chosen[1],
        chosen[2],
        chosen[3],
        best_gain,
        state.low_gain_streak,
        candidates.len()
    );

    state.last_candidates = candidates;
    state.last_gains = gains;
    state.last_target_idx = Some(best_idx);
    state.last_drone_pos = [x, y, z];
    state.last_target = chosen;

    0
}

fn global_path_blocked(
    path: &VecDeque<NodeId>,
    drone_pos: [f32; 3],
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
) -> bool {
    let mut prev = drone_pos;
    for &id in path.iter() {
        let Some(p) = graph.position(id) else {
            return true;
        };
        let next = [p.x, p.y, p.z];
        if !grid.line_of_sight(prev, next) {
            return true;
        }
        prev = next;
    }
    false
}

fn try_route_to_frontier(
    drone_pos: [f32; 3],
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
) -> Option<(VecDeque<NodeId>, NodeId)> {
    let from_node = graph.nearest_node(drone_pos)?;
    let frontier = graph.nearest_frontier(from_node, grid)?;
    let path = graph.shortest_path(from_node, frontier)?;
    Some((VecDeque::from(path), frontier))
}

impl PlannerState {
    fn update_and_select_target(
        &mut self,
        drone_pos: [f32; 3],
        local_candidate: [f32; 3],
        best_gain: u32,
    ) -> [f32; 4] {
        if best_gain >= self.config.gain_threshold {
            self.low_gain_streak = 0;
        } else {
            self.low_gain_streak = self.low_gain_streak.saturating_add(1);
        }

        if self.mode == Mode::Global {
            let path_is_stale = self
                .global_path
                .as_ref()
                .map(|p| global_path_blocked(p, drone_pos, &self.graph, &self.grid))
                .unwrap_or(true);
            let target_still_frontier = self
                .global_target
                .is_some_and(|id| self.graph.is_frontier(id, &self.grid));
            if path_is_stale || !target_still_frontier {
                match try_route_to_frontier(drone_pos, &self.graph, &self.grid) {
                    Some((new_path, new_target)) => {
                        eprintln!(
                            "[AETHER] GLOBAL: path invalidated — re-routed to frontier {} ({} hops)",
                            new_target,
                            new_path.len()
                        );
                        self.global_path = Some(new_path);
                        self.global_target = Some(new_target);
                    }
                    None => {
                        eprintln!(
                            "[AETHER] WARN: GLOBAL re-route failed (no frontier reachable) — falling back to LOCAL"
                        );
                        self.global_path = None;
                        self.global_target = None;
                        self.mode = Mode::Local;
                        self.low_gain_streak = 0;
                    }
                }
            }

            if let Some(path) = self.global_path.as_mut() {
                while let Some(&head) = path.front() {
                    let Some(head_pos) = self.graph.position(head) else {
                        path.pop_front();
                        continue;
                    };
                    let dx = head_pos.x - drone_pos[0];
                    let dy = head_pos.y - drone_pos[1];
                    let dz = head_pos.z - drone_pos[2];
                    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                    if dist < self.config.arrival_radius {
                        path.pop_front();
                    } else {
                        break;
                    }
                }
                if path.is_empty() {
                    eprintln!("[AETHER] GLOBAL: arrived at final frontier — switching to LOCAL");
                    self.global_path = None;
                    self.global_target = None;
                    self.mode = Mode::Local;
                    self.low_gain_streak = 0;
                }
            }
        }

        if self.mode == Mode::Local && self.low_gain_streak >= self.config.hysteresis_k {
            match try_route_to_frontier(drone_pos, &self.graph, &self.grid) {
                Some((new_path, new_target)) => {
                    eprintln!(
                        "[AETHER] LOCAL → GLOBAL: streak {} ≥ {}, routing to frontier {} ({} hops)",
                        self.low_gain_streak,
                        self.config.hysteresis_k,
                        new_target,
                        new_path.len()
                    );
                    self.global_path = Some(new_path);
                    self.global_target = Some(new_target);
                    self.mode = Mode::Global;
                }
                None => {
                    eprintln!(
                        "[AETHER] WARN: low-gain streak {} ≥ {} but no frontier reachable — staying LOCAL",
                        self.low_gain_streak,
                        self.config.hysteresis_k,
                    );
                }
            }
        }

        if self.mode == Mode::Global {
            if let Some(path) = &self.global_path {
                if let Some(&head) = path.front() {
                    if let Some(hp) = self.graph.position(head) {
                        let yaw = (hp.y - drone_pos[1]).atan2(hp.x - drone_pos[0]);
                        return [hp.x, hp.y, hp.z, yaw];
                    }
                }
            }
        }
        let yaw = (local_candidate[1] - drone_pos[1]).atan2(local_candidate[0] - drone_pos[0]);
        [
            local_candidate[0],
            local_candidate[1],
            local_candidate[2],
            yaw,
        ]
    }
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

pub fn get_graph_nodes(positions_buf: &mut [f32], frontier_buf: &mut [u8]) -> Option<usize> {
    let guard = PLANNER_STATE.lock().ok()?;
    let state = guard.as_ref()?;
    let mut ids: Vec<NodeId> = state.graph.node_ids().collect();
    ids.sort_unstable();
    let cap = (positions_buf.len() / 3)
        .min(frontier_buf.len())
        .min(ids.len());
    for (i, id) in ids.iter().take(cap).enumerate() {
        let pos = state.graph.position(*id).expect("id came from node_ids()");
        positions_buf[i * 3] = pos.x;
        positions_buf[i * 3 + 1] = pos.y;
        positions_buf[i * 3 + 2] = pos.z;
        frontier_buf[i] = u8::from(state.graph.is_frontier(*id, &state.grid));
    }
    Some(cap)
}

pub fn get_graph_edges(endpoints_buf: &mut [f32]) -> Option<usize> {
    let guard = PLANNER_STATE.lock().ok()?;
    let state = guard.as_ref()?;
    let cap = endpoints_buf.len() / 6;
    if cap == 0 {
        return Some(0);
    }
    let mut ids: Vec<NodeId> = state.graph.node_ids().collect();
    ids.sort_unstable();
    let mut written = 0usize;
    'outer: for &from_id in &ids {
        let from_pos = state
            .graph
            .position(from_id)
            .expect("id came from node_ids()");
        for edge in state.graph.edges(from_id) {
            if edge.to <= from_id {
                continue;
            }
            let to_pos = state
                .graph
                .position(edge.to)
                .expect("edge endpoint exists in the graph");
            let base = written * 6;
            endpoints_buf[base] = from_pos.x;
            endpoints_buf[base + 1] = from_pos.y;
            endpoints_buf[base + 2] = from_pos.z;
            endpoints_buf[base + 3] = to_pos.x;
            endpoints_buf[base + 4] = to_pos.y;
            endpoints_buf[base + 5] = to_pos.z;
            written += 1;
            if written == cap {
                break 'outer;
            }
        }
    }
    Some(written)
}

pub fn get_mode_and_path(
    path_buf: &mut [f32],
    mode_out: &mut u8,
    streak_out: &mut u32,
) -> Option<usize> {
    let guard = PLANNER_STATE.lock().ok()?;
    let state = guard.as_ref()?;
    *mode_out = match state.mode {
        Mode::Local => 0,
        Mode::Global => 1,
    };
    *streak_out = state.low_gain_streak;
    let Some(path) = state.global_path.as_ref() else {
        return Some(0);
    };
    let cap = (path_buf.len() / 3).min(path.len());
    for (i, node_id) in path.iter().take(cap).enumerate() {
        let pos = state
            .graph
            .position(*node_id)
            .expect("cached path nodes exist in the graph");
        path_buf[i * 3] = pos.x;
        path_buf[i * 3 + 1] = pos.y;
        path_buf[i * 3 + 2] = pos.z;
    }
    Some(cap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel_grid::{FREE, OCCUPIED};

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

    fn make_state(config: PlannerConfig) -> PlannerState {
        let mut grid = VoxelGrid::new(150, 150, 20, 0.2);
        grid.set_origin(-15.0, -15.0, -2.0);
        let graph = TopologicalGraph::new(config.node_spacing, config.edge_max_length);
        PlannerState {
            grid,
            graph,
            config,
            rng: Pcg32::new(0xA37_4E2),
            mode: Mode::Local,
            low_gain_streak: 0,
            global_path: None,
            global_target: None,
            last_candidates: Vec::new(),
            last_gains: Vec::new(),
            last_target_idx: None,
            last_drone_pos: [0.0; 3],
            last_target: [0.0; 4],
        }
    }

    fn mark_free(state: &mut PlannerState, pos: [f32; 3]) {
        let (ix, iy, iz) = state
            .grid
            .world_to_grid(pos[0], pos[1], pos[2])
            .expect("test coord must fall inside fixture grid");
        state.grid.set_voxel(ix, iy, iz, FREE);
    }

    #[test]
    fn test_local_persists_on_high_gain() {
        let mut state = make_state(PlannerConfig::default());
        mark_free(&mut state, [0.0, 0.0, 0.0]);
        mark_free(&mut state, [6.0, 0.0, 0.0]);
        let _ = state
            .graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &state.grid);
        let _ = state
            .graph
            .insert_node_if_needed([6.0, 0.0, 0.0], &state.grid);

        for _ in 0..5 {
            let target = state.update_and_select_target([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 100);
            assert_eq!(state.mode, Mode::Local);
            assert_eq!(state.low_gain_streak, 0);
            assert!(state.global_path.is_none());
            assert!((target[0] - 1.0).abs() < 1e-6);
            assert!((target[1] - 0.0).abs() < 1e-6);
            assert!((target[2] - 0.0).abs() < 1e-6);
        }
    }

    #[test]
    fn test_k_low_gain_cycles_trigger_global() {
        let mut state = make_state(PlannerConfig {
            gain_threshold: 50,
            hysteresis_k: 3,
            node_spacing: 4.0,
            edge_max_length: 7.0,
            arrival_radius: 0.5,
            ..PlannerConfig::default()
        });
        mark_free(&mut state, [0.0, 0.0, 0.0]);
        mark_free(&mut state, [5.0, 0.0, 0.0]);
        let _a = state
            .graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &state.grid);
        let b = state
            .graph
            .insert_node_if_needed([5.0, 0.0, 0.0], &state.grid)
            .expect("B must be insertable");

        for i in 0..3 {
            let _ = state.update_and_select_target([0.0, 0.0, 0.0], [0.5, 0.5, 0.0], 10);
            assert_eq!(
                state.low_gain_streak,
                i + 1,
                "streak must grow 1-per-low-gain-cycle"
            );
        }
        assert_eq!(
            state.mode,
            Mode::Global,
            "K low-gain cycles must trigger GLOBAL"
        );

        let target = state.update_and_select_target([0.0, 0.0, 0.0], [0.5, 0.5, 0.0], 10);
        let head = state
            .global_path
            .as_ref()
            .expect("GLOBAL must cache a path")
            .front()
            .copied()
            .expect("cached path must be non-empty");
        let head_pos = state.graph.position(head).unwrap();
        assert!((target[0] - head_pos.x).abs() < 1e-4);
        assert!((target[1] - head_pos.y).abs() < 1e-4);
        assert!((target[2] - head_pos.z).abs() < 1e-4);
        let expected_yaw = (head_pos.y - 0.0_f32).atan2(head_pos.x - 0.0_f32);
        assert!(
            (target[3] - expected_yaw).abs() < 1e-4,
            "yaw must face next waypoint in GLOBAL"
        );
        assert_eq!(state.global_target, Some(b));
    }

    #[test]
    fn test_high_gain_resets_streak_in_both_modes() {
        let mut state = make_state(PlannerConfig::default());
        state.low_gain_streak = 2;
        let _ = state.update_and_select_target([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 100);
        assert_eq!(state.low_gain_streak, 0);
        assert_eq!(state.mode, Mode::Local);

        let mut state = make_state(PlannerConfig {
            node_spacing: 4.0,
            edge_max_length: 7.0,
            arrival_radius: 0.5,
            ..PlannerConfig::default()
        });
        mark_free(&mut state, [0.0, 0.0, 0.0]);
        mark_free(&mut state, [5.0, 0.0, 0.0]);
        let a = state
            .graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &state.grid)
            .unwrap();
        let b = state
            .graph
            .insert_node_if_needed([5.0, 0.0, 0.0], &state.grid)
            .unwrap();
        state.mode = Mode::Global;
        state.global_path = Some(VecDeque::from([a, b]));
        state.global_target = Some(b);
        state.low_gain_streak = 2;

        let _ = state.update_and_select_target([-1.5, 0.0, 0.0], [99.0, 99.0, 99.0], 100);
        assert_eq!(
            state.low_gain_streak, 0,
            "high gain must zero the streak even in GLOBAL mode"
        );
        assert_eq!(
            state.mode,
            Mode::Global,
            "hysteresis keeps us in GLOBAL regardless of gain — only arrival or re-route failure flips back"
        );
    }

    #[test]
    fn test_global_arrival_clears_path_and_no_stale_carryover() {
        let mut state = make_state(PlannerConfig {
            gain_threshold: 50,
            hysteresis_k: 3,
            node_spacing: 4.0,
            edge_max_length: 7.0,
            arrival_radius: 1.0,
            ..PlannerConfig::default()
        });
        mark_free(&mut state, [0.0, 0.0, 0.0]);
        mark_free(&mut state, [5.0, 0.0, 0.0]);
        mark_free(&mut state, [10.0, 0.0, 0.0]);
        let a = state
            .graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &state.grid)
            .unwrap();
        let b = state
            .graph
            .insert_node_if_needed([5.0, 0.0, 0.0], &state.grid)
            .unwrap();
        let _c = state
            .graph
            .insert_node_if_needed([10.0, 0.0, 0.0], &state.grid)
            .unwrap();

        state.mode = Mode::Global;
        state.global_path = Some(VecDeque::from([b]));
        state.global_target = Some(b);
        state.low_gain_streak = 3;

        let _ = state.update_and_select_target([5.0, 0.0, 0.0], [99.0, 99.0, 99.0], 0);
        assert_eq!(state.mode, Mode::Local, "arrival must flip GLOBAL → LOCAL");
        assert!(
            state.global_path.is_none(),
            "cached path must be cleared on GLOBAL → LOCAL"
        );
        assert!(state.global_target.is_none());
        assert_eq!(state.low_gain_streak, 0, "arrival zeroes the streak");

        for _ in 0..3 {
            let _ = state.update_and_select_target([5.0, 0.0, 0.0], [5.5, 0.5, 0.0], 10);
        }
        assert_eq!(
            state.mode,
            Mode::Global,
            "sustained low gain must re-enter GLOBAL"
        );
        let new_path: Vec<NodeId> = state
            .global_path
            .as_ref()
            .expect("new GLOBAL must cache a path")
            .iter()
            .copied()
            .collect();
        assert_ne!(
            new_path,
            vec![a],
            "stale prior-path fragment must not carry over"
        );
        assert!(
            !new_path.is_empty(),
            "new GLOBAL path must be populated, not inherited"
        );
    }

    #[test]
    fn test_global_path_invalidation_reroutes() {
        let mut state = make_state(PlannerConfig {
            node_spacing: 4.0,
            edge_max_length: 6.0,
            arrival_radius: 0.25,
            ..PlannerConfig::default()
        });
        mark_free(&mut state, [0.0, 0.0, 0.0]);
        mark_free(&mut state, [5.0, 0.0, 0.0]);
        mark_free(&mut state, [10.0, 0.0, 0.0]);
        let a = state
            .graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &state.grid)
            .unwrap();
        let b = state
            .graph
            .insert_node_if_needed([5.0, 0.0, 0.0], &state.grid)
            .unwrap();
        let c = state
            .graph
            .insert_node_if_needed([10.0, 0.0, 0.0], &state.grid)
            .unwrap();

        state.mode = Mode::Global;
        state.global_path = Some(VecDeque::from([a, b, c]));
        state.global_target = Some(c);

        let (ix, iy, iz) = state.grid.world_to_grid(7.5, 0.0, 0.0).unwrap();
        state.grid.set_voxel(ix, iy, iz, OCCUPIED);
        assert!(!state.grid.line_of_sight([5.0, 0.0, 0.0], [10.0, 0.0, 0.0]));
        assert!(state.grid.line_of_sight([0.0, 0.0, 0.0], [5.0, 0.0, 0.0]));

        let _ = state.update_and_select_target([0.0, 0.0, 0.0], [99.0, 99.0, 99.0], 0);

        assert_eq!(
            state.mode,
            Mode::Global,
            "re-route must succeed, not fall back"
        );
        let new_path: Vec<NodeId> = state
            .global_path
            .as_ref()
            .expect("path must be re-cached")
            .iter()
            .copied()
            .collect();
        let has_blocked = new_path.windows(2).any(|w| w[0] == b && w[1] == c);
        assert!(
            !has_blocked,
            "re-routed path must not contain the blocked B→C edge: {:?}",
            new_path
        );
        assert_eq!(
            state.global_target,
            Some(b),
            "re-route must pick the nearest reachable frontier"
        );
    }

    fn seed_shared_state_with_chain() -> [NodeId; 3] {
        shutdown();
        assert_eq!(init(), 0);
        let mut guard = PLANNER_STATE.lock().unwrap();
        let state = guard.as_mut().expect("init just succeeded");
        state.graph = TopologicalGraph::new(state.config.node_spacing, 10.0);
        for x in [-6.0_f32, 0.0, 6.0] {
            let (ix, iy, iz) = state.grid.world_to_grid(x, 0.0, 0.0).unwrap();
            state.grid.set_voxel(ix, iy, iz, FREE);
        }
        let a = state
            .graph
            .insert_node_if_needed([-6.0, 0.0, 0.0], &state.grid)
            .unwrap();
        let b = state
            .graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &state.grid)
            .unwrap();
        let c = state
            .graph
            .insert_node_if_needed([6.0, 0.0, 0.0], &state.grid)
            .unwrap();
        state.mode = Mode::Global;
        state.global_path = Some(VecDeque::from([a, b, c]));
        state.global_target = Some(c);
        state.low_gain_streak = 4;
        [a, b, c]
    }

    #[test]
    fn test_graph_mode_accessors_empty_before_first_cycle() {
        let _g = test_guard();
        shutdown();
        assert_eq!(init(), 0);

        let mut pos_buf = vec![0.0f32; 300];
        let mut frontier_buf = vec![0u8; 100];
        assert_eq!(
            get_graph_nodes(&mut pos_buf, &mut frontier_buf),
            Some(0),
            "empty graph must report zero nodes"
        );

        let mut edge_buf = vec![0.0f32; 600];
        assert_eq!(
            get_graph_edges(&mut edge_buf),
            Some(0),
            "empty graph must report zero edges"
        );

        let mut path_buf = vec![0.0f32; 60];
        let mut mode = 7u8;
        let mut streak = 42u32;
        assert_eq!(
            get_mode_and_path(&mut path_buf, &mut mode, &mut streak),
            Some(0),
            "LOCAL cold-start must report zero waypoints"
        );
        assert_eq!(mode, 0, "cold start is LOCAL (mode=0)");
        assert_eq!(streak, 0, "cold start streak is 0");

        shutdown();
    }

    #[test]
    fn test_graph_mode_accessors_populated() {
        let _g = test_guard();
        let [a, b, c] = seed_shared_state_with_chain();
        assert!(a < b && b < c, "NodeId must be monotonic on insertion");

        let mut pos_buf = vec![0.0f32; 30];
        let mut frontier_buf = vec![0u8; 10];
        let n = get_graph_nodes(&mut pos_buf, &mut frontier_buf).unwrap();
        assert_eq!(n, 3);
        assert!((pos_buf[0] - -6.0).abs() < 1e-4);
        assert!((pos_buf[3] - 0.0).abs() < 1e-4);
        assert!((pos_buf[6] - 6.0).abs() < 1e-4);
        assert_eq!(&frontier_buf[..3], &[1, 1, 1]);

        let mut edge_buf = vec![0.0f32; 60];
        let ne = get_graph_edges(&mut edge_buf).unwrap();
        assert_eq!(ne, 2, "A-B and B-C, A-C is beyond edge_max_length (10m)");
        assert!((edge_buf[0] - -6.0).abs() < 1e-4);
        assert!((edge_buf[3] - 0.0).abs() < 1e-4);
        assert!((edge_buf[6] - 0.0).abs() < 1e-4);
        assert!((edge_buf[9] - 6.0).abs() < 1e-4);

        let mut path_buf = vec![0.0f32; 30];
        let mut mode = 99u8;
        let mut streak = 99u32;
        let np = get_mode_and_path(&mut path_buf, &mut mode, &mut streak).unwrap();
        assert_eq!(np, 3);
        assert_eq!(mode, 1, "seeded state is GLOBAL");
        assert_eq!(streak, 4, "streak must mirror PlannerState.low_gain_streak");
        assert!((path_buf[0] - -6.0).abs() < 1e-4);
        assert!((path_buf[3] - 0.0).abs() < 1e-4);
        assert!((path_buf[6] - 6.0).abs() < 1e-4);

        shutdown();
    }

    #[test]
    fn test_graph_mode_accessors_truncate_safely() {
        let _g = test_guard();
        let _ = seed_shared_state_with_chain();

        let mut pos_buf = vec![0.0f32; 3];
        let mut frontier_buf = vec![0u8; 1];
        assert_eq!(get_graph_nodes(&mut pos_buf, &mut frontier_buf), Some(1));

        let mut pos_buf = vec![0.0f32; 30];
        let mut frontier_buf = vec![0u8; 2];
        assert_eq!(get_graph_nodes(&mut pos_buf, &mut frontier_buf), Some(2));

        let mut edge_buf = vec![0.0f32; 5];
        assert_eq!(get_graph_edges(&mut edge_buf), Some(0));
        let mut edge_buf = vec![0.0f32; 6];
        assert_eq!(get_graph_edges(&mut edge_buf), Some(1));

        let mut path_buf = vec![0.0f32; 6];
        let mut mode = 0u8;
        let mut streak = 0u32;
        assert_eq!(
            get_mode_and_path(&mut path_buf, &mut mode, &mut streak),
            Some(2)
        );
        assert_eq!(mode, 1, "mode still written even when path truncates");

        shutdown();
    }

    #[test]
    fn test_no_frontier_stays_local_with_warning() {
        let mut state = make_state(PlannerConfig {
            gain_threshold: 50,
            hysteresis_k: 3,
            ..PlannerConfig::default()
        });
        assert_eq!(state.graph.len(), 0);

        for i in 0..6 {
            let target = state.update_and_select_target([0.0, 0.0, 0.0], [2.0, 3.0, 0.0], 10);
            assert!((target[0] - 2.0).abs() < 1e-6);
            assert!((target[1] - 3.0).abs() < 1e-6);
            assert!((target[2] - 0.0).abs() < 1e-6);
            assert_eq!(
                state.mode,
                Mode::Local,
                "iteration {i}: no frontier available, mode must stay LOCAL"
            );
            assert!(state.global_path.is_none());
            assert!(state.global_target.is_none());
        }
        assert!(state.low_gain_streak >= 6);
    }
}
