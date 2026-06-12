// SPDX-License-Identifier: Apache-2.0

use std::collections::VecDeque;
use std::fmt;
use std::sync::Mutex;

use crate::cuda_bridge;
use crate::graph::{NodeId, TopologicalGraph};
use crate::sampler::{sample_candidates, Pcg32};
use crate::swarm::{
    DroneId, GraphNodeMessage, IntentMessage, PeerGraphNodes, PheromoneEntry, PheromoneMap,
    SwarmState, Timestamp,
};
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
    swarm_penalty: f32,
    pheromone_decay_sec: f32,
    world_memory: bool,
    gain_band: Option<(f32, f32)>,
    flight_band: Option<(f32, f32)>,
    gain_band_margin_z: f32,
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
            swarm_penalty: 0.5,
            pheromone_decay_sec: 30.0,
            world_memory: true,
            gain_band: None,
            flight_band: None,
            gain_band_margin_z: 0.0,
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
    drone_id: DroneId,
    pheromones: PheromoneMap,
    peer_graph_nodes: PeerGraphNodes,
    swarm: Option<SwarmState>,
    last_candidates: Vec<[f32; 3]>,
    last_gains: Vec<u32>,
    last_target_idx: Option<usize>,
    last_drone_pos: [f32; 3],
    last_target: [f32; 4],
}

static PLANNER_STATE: Mutex<Option<PlannerState>> = Mutex::new(None);

#[derive(Debug, Clone, Copy, PartialEq)]
struct BandFields {
    gain_band: Option<(f32, f32)>,
    flight_band: Option<(f32, f32)>,
    gain_band_margin_z: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum BandWarning {
    MarginAboveTwo { margin: f32 },
    GainBandBelowGround { gain_hi: f32 },
    GainBandTallerThanWindow { height: f32, window: f32 },
    GainBandOutsideInitialWindow { gain_lo: f32, gain_hi: f32 },
}

impl fmt::Display for BandWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BandWarning::MarginAboveTwo { margin } => write!(
                f,
                "gain_band_margin_z={margin} exceeds 2.0 m — the gain band reaches \
                 far beyond the sensor's carve reach; an in-band overhead UNKNOWN \
                 slab can pin the low-gain streak at 0"
            ),
            BandWarning::GainBandBelowGround { gain_hi } => write!(
                f,
                "derived gain band tops out below ground (hi={gain_hi} < 0.0 ENU) — \
                 nothing above ground can mint gain"
            ),
            BandWarning::GainBandTallerThanWindow { height, window } => write!(
                f,
                "derived gain band is {height} m tall, exceeding the {window} m grid \
                 z-window — the window clips the band wherever it goes"
            ),
            BandWarning::GainBandOutsideInitialWindow { gain_lo, gain_hi } => write!(
                f,
                "gain band [{gain_lo},{gain_hi}] does not intersect the initial grid \
                 z-window — all gains will be 0 until a recenter moves the window \
                 into the band"
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum BandReject {
    UnknownMode(u32),
    NonFiniteInput {
        flight_min_z: f32,
        flight_max_z: f32,
        margin_z: f32,
    },
    DegenerateFlightBand {
        flight_min_z: f32,
        flight_max_z: f32,
    },
    NegativeMargin(f32),
}

impl fmt::Display for BandReject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BandReject::UnknownMode(mode) => write!(
                f,
                "gain_band_mode={mode} is not a recognized mode (0=off, 1=absolute \
                 ENU z band, 2=reserved) — possible ABI skew — rebuild both packages"
            ),
            BandReject::NonFiniteInput {
                flight_min_z,
                flight_max_z,
                margin_z,
            } => write!(
                f,
                "mode-1 band input not finite (flight_band_min_z={flight_min_z}, \
                 flight_band_max_z={flight_max_z}, gain_band_margin_z={margin_z})"
            ),
            BandReject::DegenerateFlightBand {
                flight_min_z,
                flight_max_z,
            } => write!(
                f,
                "flight band degenerate or inverted (min={flight_min_z}, \
                 max={flight_max_z}; max must be strictly greater than min)"
            ),
            BandReject::NegativeMargin(margin) => write!(
                f,
                "gain_band_margin_z={margin} is negative (zero is legal: gain band \
                 == flight band)"
            ),
        }
    }
}

fn validate_and_derive_band(
    mode: u32,
    flight_min_z: f32,
    flight_max_z: f32,
    margin_z: f32,
) -> Result<(BandFields, Vec<BandWarning>), BandReject> {
    match mode {
        0 => Ok((
            BandFields {
                gain_band: None,
                flight_band: None,
                gain_band_margin_z: 0.0,
            },
            Vec::new(),
        )),
        1 => {
            if !flight_min_z.is_finite() || !flight_max_z.is_finite() || !margin_z.is_finite() {
                return Err(BandReject::NonFiniteInput {
                    flight_min_z,
                    flight_max_z,
                    margin_z,
                });
            }
            if flight_max_z <= flight_min_z {
                return Err(BandReject::DegenerateFlightBand {
                    flight_min_z,
                    flight_max_z,
                });
            }
            if margin_z < 0.0 {
                return Err(BandReject::NegativeMargin(margin_z));
            }

            let gain_lo = flight_min_z - margin_z;
            let gain_hi = flight_max_z + margin_z;

            let mut warnings = Vec::new();
            if margin_z > 2.0 {
                warnings.push(BandWarning::MarginAboveTwo { margin: margin_z });
            }
            if gain_hi < 0.0 {
                warnings.push(BandWarning::GainBandBelowGround { gain_hi });
            }
            let window = DEFAULT_DIM_Z as f32 * DEFAULT_RESOLUTION;
            if gain_hi - gain_lo > window {
                warnings.push(BandWarning::GainBandTallerThanWindow {
                    height: gain_hi - gain_lo,
                    window,
                });
            }
            let init_origin_z = -(DEFAULT_DIM_Z as f32 * DEFAULT_RESOLUTION / 2.0);
            if cuda_bridge::band_window_intersection_is_empty(
                Some((gain_lo, gain_hi)),
                init_origin_z,
                DEFAULT_RESOLUTION,
                DEFAULT_DIM_Z,
            ) {
                warnings.push(BandWarning::GainBandOutsideInitialWindow { gain_lo, gain_hi });
            }

            Ok((
                BandFields {
                    gain_band: Some((gain_lo, gain_hi)),
                    flight_band: Some((flight_min_z, flight_max_z)),
                    gain_band_margin_z: margin_z,
                },
                warnings,
            ))
        }
        unknown => Err(BandReject::UnknownMode(unknown)),
    }
}

pub fn init_with_band(
    drone_id: DroneId,
    swarm_penalty: f32,
    pheromone_decay_sec: f32,
    gain_band_mode: u32,
    flight_band_min_z: f32,
    flight_band_max_z: f32,
    gain_band_margin_z: f32,
) -> i32 {
    if !swarm_penalty.is_finite() || !(0.0..=1.0).contains(&swarm_penalty) {
        eprintln!(
            "[AETHER] init refused: swarm_penalty={swarm_penalty} outside [0.0, 1.0] or non-finite"
        );
        return -1;
    }
    if !pheromone_decay_sec.is_finite() || pheromone_decay_sec <= 0.0 {
        eprintln!(
            "[AETHER] init refused: pheromone_decay_sec={pheromone_decay_sec} not strictly positive or non-finite"
        );
        return -1;
    }

    let (band_fields, band_warnings) = match validate_and_derive_band(
        gain_band_mode,
        flight_band_min_z,
        flight_band_max_z,
        gain_band_margin_z,
    ) {
        Ok(ok) => ok,
        Err(reject) => {
            eprintln!("[AETHER] init refused: {reject}");
            return -1;
        }
    };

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

    let config = PlannerConfig {
        swarm_penalty,
        pheromone_decay_sec,
        gain_band: band_fields.gain_band,
        flight_band: band_fields.flight_band,
        gain_band_margin_z: band_fields.gain_band_margin_z,
        ..PlannerConfig::default()
    };

    if config.world_memory {
        grid.enable_world_memory();
    }

    let graph = TopologicalGraph::new(config.node_spacing, config.edge_max_length);

    let decay_nanos = (config.pheromone_decay_sec as f64 * 1.0e9) as u64;
    let pheromones = PheromoneMap::new(decay_nanos);

    let swarm = match SwarmState::new(drone_id) {
        Ok(s) => {
            eprintln!("[AETHER] Swarm session opened (drone_id={})", drone_id);
            Some(s)
        }
        Err(e) => {
            eprintln!(
                "[AETHER] WARN: Swarm session init failed ({}); continuing solo.",
                e
            );
            None
        }
    };

    *state = Some(PlannerState {
        grid,
        graph,
        config,
        rng: Pcg32::new(0xA37_4E2),
        mode: Mode::Local,
        low_gain_streak: 0,
        global_path: None,
        global_target: None,
        drone_id,
        pheromones,
        peer_graph_nodes: PeerGraphNodes::new(),
        swarm,
        last_candidates: Vec::new(),
        last_gains: Vec::new(),
        last_target_idx: None,
        last_drone_pos: [0.0; 3],
        last_target: [0.0; 4],
    });
    eprintln!(
        "[AETHER] Planner initialized (drone_id={}, grid: {}x{}x{} @ {}m, \
         swarm_penalty={}, pheromone_decay_sec={})",
        drone_id,
        DEFAULT_DIM_X,
        DEFAULT_DIM_Y,
        DEFAULT_DIM_Z,
        DEFAULT_RESOLUTION,
        swarm_penalty,
        pheromone_decay_sec
    );
    {
        let cfg = &state.as_ref().expect("state installed above").config;
        match (cfg.flight_band, cfg.gain_band) {
            (Some((flight_lo, flight_hi)), Some((gain_lo, gain_hi))) => eprintln!(
                "[AETHER] ALT BAND ENU flight=[{:.1},{:.1}] gain=[{:.1},{:.1}] (margin {:.1})",
                flight_lo, flight_hi, gain_lo, gain_hi, cfg.gain_band_margin_z
            ),
            _ => eprintln!("[AETHER] gain band DISABLED (legacy 3D gain)"),
        }
    }
    for warning in &band_warnings {
        eprintln!("[AETHER] WARN: {warning}");
    }
    0
}

#[cfg(test)]
pub fn init(drone_id: DroneId, swarm_penalty: f32, pheromone_decay_sec: f32) -> i32 {
    init_with_band(
        drone_id,
        swarm_penalty,
        pheromone_decay_sec,
        0,
        0.0,
        0.0,
        0.0,
    )
}

pub fn shutdown() {
    let mut state = PLANNER_STATE.lock().unwrap();
    *state = None;
    eprintln!("[AETHER] Planner shut down");
}

pub fn compute_target(
    odom: &[f32],
    cloud: &[f32],
    timestamp_nanos: Timestamp,
    target_out: &mut [f32],
) -> i32 {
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

    let resolution = state.grid.resolution();
    let incoming: Vec<IntentMessage> = state.swarm.as_ref().map(|s| s.drain()).unwrap_or_default();
    ingest_intents(
        &incoming,
        resolution,
        &mut state.pheromones,
        timestamp_nanos,
    );
    let incoming_graph: Vec<GraphNodeMessage> = state
        .swarm
        .as_ref()
        .map(|s| s.drain_graph_nodes())
        .unwrap_or_default();
    for msg in &incoming_graph {
        state.peer_graph_nodes.merge(msg);
    }

    if state.grid.needs_recenter(x, y, z, RECENTER_MARGIN) {
        state.grid.recenter(x, y, z);
        eprintln!("[AETHER] Grid recentered on ({:.2}, {:.2}, {:.2})", x, y, z);
        if let Some((band_lo, band_hi)) = state.config.gain_band {
            let (_, _, origin_z) = state.grid.origin();
            let (_, _, dim_z) = state.grid.dims();
            if cuda_bridge::band_window_intersection_is_empty(
                Some((band_lo, band_hi)),
                origin_z,
                state.grid.resolution(),
                dim_z,
            ) {
                eprintln!(
                    "[AETHER] WARN: gain band [{:.1},{:.1}] no longer intersects \
                     the grid z-window after recenter — all gains will be 0 until \
                     the window re-enters the band",
                    band_lo, band_hi
                );
            }
        }
    }

    state.grid.insert_cloud(cloud, &[x, y, z]);

    let new_graph_node = state.graph.insert_node_if_needed([x, y, z], &state.grid);
    maybe_publish_new_graph_node(
        state.swarm.as_ref(),
        state.drone_id,
        new_graph_node,
        [x, y, z],
        timestamp_nanos,
    );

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

    let gains = match cuda_bridge::compute_gains(
        &state.grid,
        &candidates,
        state.config.max_ray_length,
        state.config.gain_band,
    ) {
        Ok(g) => g,
        Err(err) => {
            eprintln!("[AETHER] ERROR: CUDA raycast failed with code {}", err);
            return -1;
        }
    };

    let (best_idx, best_gain) = select_best_candidate(
        &candidates,
        &gains,
        &state.pheromones,
        state.drone_id,
        state.config.swarm_penalty,
        state.grid.resolution(),
    )
    .expect("candidates non-empty therefore selection must succeed");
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

    if let Some(swarm) = state.swarm.as_ref() {
        let intent = IntentMessage {
            drone_id: state.drone_id,
            x: chosen[0],
            y: chosen[1],
            z: chosen[2],
            timestamp: timestamp_nanos,
        };
        if let Err(e) = swarm.publish(&intent) {
            eprintln!("[AETHER] WARN: intent publish failed: {}", e);
        }
    }

    0
}

fn world_to_pheromone_cell(world: [f32; 3], resolution: f32) -> Option<(i32, i32, i32)> {
    if !world[0].is_finite() || !world[1].is_finite() || !world[2].is_finite() {
        return None;
    }
    Some((
        (world[0] / resolution).floor() as i32,
        (world[1] / resolution).floor() as i32,
        (world[2] / resolution).floor() as i32,
    ))
}

fn ingest_intents(
    intents: &[IntentMessage],
    resolution: f32,
    pheromones: &mut PheromoneMap,
    now: Timestamp,
) {
    for msg in intents {
        if let Some(cell) = world_to_pheromone_cell([msg.x, msg.y, msg.z], resolution) {
            pheromones.merge(cell, PheromoneEntry::new(msg.timestamp, msg.drone_id));
        }
    }
    pheromones.sweep_expired(now);
}

fn compute_effective_gain(
    raw_gain: u32,
    cand_world: [f32; 3],
    pheromones: &PheromoneMap,
    self_drone_id: DroneId,
    swarm_penalty: f32,
    resolution: f32,
) -> f32 {
    let raw = raw_gain as f32;
    let Some(cell) = world_to_pheromone_cell(cand_world, resolution) else {
        return raw;
    };
    let Some(entry) = pheromones.get(cell) else {
        return raw;
    };
    if entry.drone_id == self_drone_id {
        return raw;
    }
    raw * (1.0 - swarm_penalty)
}

fn select_best_candidate(
    candidates: &[[f32; 3]],
    raw_gains: &[u32],
    pheromones: &PheromoneMap,
    self_drone_id: DroneId,
    swarm_penalty: f32,
    resolution: f32,
) -> Option<(usize, u32)> {
    if candidates.is_empty() || raw_gains.len() != candidates.len() {
        return None;
    }
    let mut best_idx: usize = 0;
    let mut best_eff: f32 = f32::NEG_INFINITY;
    for i in 0..candidates.len() {
        let eff = compute_effective_gain(
            raw_gains[i],
            candidates[i],
            pheromones,
            self_drone_id,
            swarm_penalty,
            resolution,
        );
        if eff > best_eff {
            best_eff = eff;
            best_idx = i;
        }
    }
    Some((best_idx, raw_gains[best_idx]))
}

fn maybe_publish_new_graph_node(
    swarm: Option<&SwarmState>,
    drone_id: DroneId,
    new_node_id: Option<NodeId>,
    world_pos: [f32; 3],
    timestamp_nanos: Timestamp,
) {
    let (Some(node_id), Some(swarm)) = (new_node_id, swarm) else {
        return;
    };
    let msg = GraphNodeMessage {
        drone_id,
        peer_node_id: node_id,
        x: world_pos[0],
        y: world_pos[1],
        z: world_pos[2],
        timestamp: timestamp_nanos,
    };
    if let Err(e) = swarm.publish_graph_node(&msg) {
        eprintln!("[AETHER] WARN: graph-node publish failed: {}", e);
    }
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

        let result = compute_target(&odom, &cloud, 0, &mut target);
        assert_eq!(result, -1);
    }

    #[test]
    fn test_init_with_table_4_defaults_succeeds() {
        let _g = test_guard();
        shutdown();
        assert_eq!(init(0, 0.5, 30.0), 0);
        shutdown();
    }

    #[test]
    fn test_init_accepts_swarm_penalty_boundaries() {
        let _g = test_guard();
        shutdown();
        assert_eq!(init(0, 0.0, 30.0), 0, "swarm_penalty=0.0 must succeed");
        shutdown();
        assert_eq!(init(0, 1.0, 30.0), 0, "swarm_penalty=1.0 must succeed");
        shutdown();
    }

    #[test]
    fn test_init_rejects_negative_swarm_penalty() {
        let _g = test_guard();
        shutdown();
        assert_eq!(init(0, -0.1, 30.0), -1);
        let mut t = [0.0f32; 4];
        assert_eq!(
            compute_target(&[0.0; 7], &[], 0, &mut t),
            -1,
            "planner must remain uninitialised after refused init"
        );
    }

    #[test]
    fn test_init_rejects_swarm_penalty_above_one() {
        let _g = test_guard();
        shutdown();
        assert_eq!(init(0, 1.5, 30.0), -1);
    }

    #[test]
    fn test_init_rejects_non_finite_swarm_penalty() {
        let _g = test_guard();
        shutdown();
        assert_eq!(init(0, f32::NAN, 30.0), -1);
        shutdown();
        assert_eq!(init(0, f32::INFINITY, 30.0), -1);
        shutdown();
        assert_eq!(init(0, f32::NEG_INFINITY, 30.0), -1);
    }

    #[test]
    fn test_init_rejects_zero_pheromone_decay_sec() {
        let _g = test_guard();
        shutdown();
        assert_eq!(init(0, 0.5, 0.0), -1);
    }

    #[test]
    fn test_init_rejects_negative_pheromone_decay_sec() {
        let _g = test_guard();
        shutdown();
        assert_eq!(init(0, 0.5, -5.0), -1);
    }

    #[test]
    fn test_init_rejects_non_finite_pheromone_decay_sec() {
        let _g = test_guard();
        shutdown();
        assert_eq!(init(0, 0.5, f32::NAN), -1);
        shutdown();
        assert_eq!(init(0, 0.5, f32::INFINITY), -1);
    }

    #[test]
    fn test_planner_config_default_matches_table_4() {
        let cfg = PlannerConfig::default();
        assert_eq!(cfg.swarm_penalty, 0.5);
        assert_eq!(cfg.pheromone_decay_sec, 30.0);
    }

    #[test]
    fn test_swarm_penalty_zero_disables_c3_reduction() {
        let _g = test_guard();
        shutdown();
        assert_eq!(init(0, 0.0, 30.0), 0);

        {
            let mut guard = PLANNER_STATE.lock().unwrap();
            let state = guard.as_mut().unwrap();
            state
                .pheromones
                .merge((5, 0, 0), PheromoneEntry::new(1_000, 2));
            let cfg_penalty = state.config.swarm_penalty;
            let resolution = state.grid.resolution();
            let drone_id = state.drone_id;
            let eff = compute_effective_gain(
                100,
                [1.0, 0.0, 0.0],
                &state.pheromones,
                drone_id,
                cfg_penalty,
                resolution,
            );
            assert!(
                (eff - 100.0).abs() < 1e-4,
                "penalty=0.0 must collapse to identity even on claim, got {eff}"
            );
        }
        shutdown();
    }

    #[test]
    fn test_swarm_penalty_seventy_five_scales_to_quarter() {
        let _g = test_guard();
        shutdown();
        assert_eq!(init(0, 0.75, 30.0), 0);

        {
            let mut guard = PLANNER_STATE.lock().unwrap();
            let state = guard.as_mut().unwrap();
            state
                .pheromones
                .merge((5, 0, 0), PheromoneEntry::new(1_000, 2));
            let cfg_penalty = state.config.swarm_penalty;
            let resolution = state.grid.resolution();
            let drone_id = state.drone_id;
            let eff = compute_effective_gain(
                200,
                [1.0, 0.0, 0.0],
                &state.pheromones,
                drone_id,
                cfg_penalty,
                resolution,
            );
            assert!(
                (eff - 50.0).abs() < 1e-4,
                "penalty=0.75 on raw=200 must yield 50, got {eff}"
            );
        }
        shutdown();
    }

    #[test]
    fn test_pheromone_decay_window_honored_short() {
        let _g = test_guard();
        shutdown();
        assert_eq!(init(0, 0.5, 5.0), 0);

        {
            let mut guard = PLANNER_STATE.lock().unwrap();
            let state = guard.as_mut().unwrap();
            state
                .pheromones
                .merge((5, 0, 0), PheromoneEntry::new(1_000_000_000, 2));
            assert_eq!(state.pheromones.len(), 1);
            let now = 1_000_000_000_u64 + 6 * 1_000_000_000;
            let resolution = state.grid.resolution();
            ingest_intents(&[], resolution, &mut state.pheromones, now);
            assert_eq!(
                state.pheromones.len(),
                0,
                "5s decay must purge a 1s-old entry by T + 6s"
            );
        }
        shutdown();
    }

    #[test]
    fn test_pheromone_decay_window_honored_long() {
        let _g = test_guard();
        shutdown();
        assert_eq!(init(0, 0.5, 60.0), 0);

        {
            let mut guard = PLANNER_STATE.lock().unwrap();
            let state = guard.as_mut().unwrap();
            state
                .pheromones
                .merge((5, 0, 0), PheromoneEntry::new(1_000_000_000, 2));
            let now = 1_000_000_000_u64 + 30 * 1_000_000_000;
            let resolution = state.grid.resolution();
            ingest_intents(&[], resolution, &mut state.pheromones, now);
            assert_eq!(
                state.pheromones.len(),
                1,
                "60s decay must NOT purge a 31s-old entry"
            );
        }
        shutdown();
    }

    #[test]
    fn test_init_with_band_rejects_unknown_mode() {
        let _g = test_guard();
        shutdown();
        let mut grid_buf = vec![0u8; DEFAULT_DIM_X * DEFAULT_DIM_Y * DEFAULT_DIM_Z];
        for mode in [2u32, 7, u32::MAX] {
            assert_eq!(
                init_with_band(0, 0.5, 30.0, mode, 1.0, 3.5, 1.0),
                -1,
                "mode {mode} must be rejected (only 0 and 1 are live; 2 is \
                 reserved-but-rejected)"
            );
            assert!(
                get_grid_state(&mut grid_buf).is_none(),
                "planner must remain uninitialized after refused mode {mode}"
            );
        }
    }

    #[test]
    fn test_init_with_band_mode1_rejects_non_finite_inputs() {
        let _g = test_guard();
        shutdown();
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                init_with_band(0, 0.5, 30.0, 1, bad, 3.5, 1.0),
                -1,
                "flight_band_min_z={bad} must be rejected"
            );
            assert_eq!(
                init_with_band(0, 0.5, 30.0, 1, 1.0, bad, 1.0),
                -1,
                "flight_band_max_z={bad} must be rejected"
            );
            assert_eq!(
                init_with_band(0, 0.5, 30.0, 1, 1.0, 3.5, bad),
                -1,
                "gain_band_margin_z={bad} must be rejected"
            );
        }
    }

    #[test]
    fn test_init_with_band_mode1_rejects_degenerate_band() {
        let _g = test_guard();
        shutdown();
        assert_eq!(
            init_with_band(0, 0.5, 30.0, 1, 3.5, 3.5, 1.0),
            -1,
            "max == min must be rejected (equality is degenerate)"
        );
        assert_eq!(
            init_with_band(0, 0.5, 30.0, 1, 3.5, 1.0, 1.0),
            -1,
            "inverted flight band must be rejected"
        );
        assert_eq!(
            init_with_band(0, 0.5, 30.0, 1, 1.0, 3.5, 1.0),
            0,
            "the demo config (flight [1.0, 3.5], margin 1.0) is the happy path"
        );
        shutdown();
    }

    #[test]
    fn test_init_with_band_margin_boundary_zero_legal_negative_rejected() {
        let _g = test_guard();
        shutdown();
        assert_eq!(
            init_with_band(0, 0.5, 30.0, 1, 1.0, 3.5, -0.001),
            -1,
            "negative margin must be rejected"
        );
        assert_eq!(
            init_with_band(0, 0.5, 30.0, 1, 1.0, 3.5, 0.0),
            0,
            "zero margin (gain band == flight band) is legal"
        );
        shutdown();
    }

    #[test]
    fn test_init_with_band_mode0_ignores_garbage_floats() {
        let _g = test_guard();
        shutdown();
        assert_eq!(
            init_with_band(0, 0.5, 30.0, 0, f32::NAN, f32::NEG_INFINITY, -5.0),
            0,
            "mode 0 must ignore non-finite/negative band floats"
        );
        shutdown();
        assert_eq!(
            init_with_band(0, 0.5, 30.0, 0, 3.5, 1.0, 0.0),
            0,
            "mode 0 must ignore an inverted flight-band pair"
        );
        let mut grid_buf = vec![0u8; DEFAULT_DIM_X * DEFAULT_DIM_Y * DEFAULT_DIM_Z];
        assert!(
            get_grid_state(&mut grid_buf).is_some(),
            "planner must be live after a mode-0 init with garbage floats"
        );
        shutdown();
    }

    #[test]
    fn test_init_with_band_rejection_leaves_prior_state_intact() {
        let _g = test_guard();
        shutdown();
        assert_eq!(init_with_band(0, 0.5, 30.0, 1, 1.0, 3.5, 1.0), 0);
        let mut grid_buf = vec![0u8; DEFAULT_DIM_X * DEFAULT_DIM_Y * DEFAULT_DIM_Z];
        let before = get_grid_state(&mut grid_buf).expect("planner just initialized");

        assert_eq!(
            init_with_band(0, 0.5, 30.0, 7, 1.0, 3.5, 1.0),
            -1,
            "unknown mode on re-init must be rejected"
        );

        let after = get_grid_state(&mut grid_buf)
            .expect("planner must survive a rejected re-init untouched");
        assert_eq!(before.1, after.1, "grid dims must be the originals");
        assert_eq!(before.0, after.0, "grid origin must be the original");
        assert_eq!(before.2, after.2, "resolution must be the original");
        shutdown();
    }

    #[test]
    fn test_init_with_band_still_validates_swarm_params() {
        let _g = test_guard();
        shutdown();
        assert_eq!(
            init_with_band(0, -0.1, 30.0, 0, 0.0, 0.0, 0.0),
            -1,
            "negative swarm_penalty must be rejected on the production path"
        );
        assert_eq!(
            init_with_band(0, 0.5, 0.0, 0, 0.0, 0.0, 0.0),
            -1,
            "zero pheromone_decay_sec must be rejected on the production path"
        );
    }

    #[test]
    fn test_validate_and_derive_band_arithmetic_and_containment() {
        let (fields, _) = validate_and_derive_band(1, 1.0, 3.5, 1.0).expect("demo config valid");
        assert_eq!(fields.gain_band, Some((0.0, 4.5)));
        assert_eq!(fields.flight_band, Some((1.0, 3.5)));
        assert_eq!(fields.gain_band_margin_z, 1.0);

        let (fields, _) = validate_and_derive_band(1, 1.0, 3.5, 0.0).expect("zero margin valid");
        assert_eq!(fields.gain_band, fields.flight_band);

        for &fmin in &[-10.0_f32, -1.0, 0.0, 0.5, 1.0, 2.75] {
            for &span in &[0.5_f32, 1.0, 2.5, 7.0] {
                let fmax = fmin + span;
                let mut prev_lo = f32::INFINITY;
                let mut prev_hi = f32::NEG_INFINITY;
                for &margin in &[0.0_f32, 0.25, 1.0, 2.0, 3.0] {
                    let (f, _) =
                        validate_and_derive_band(1, fmin, fmax, margin).unwrap_or_else(|e| {
                            panic!("valid input ({fmin},{fmax},{margin}) rejected: {e:?}")
                        });
                    let (gain_lo, gain_hi) = f.gain_band.expect("mode 1 derives a band");
                    assert!(gain_hi > gain_lo, "gain hi must strictly exceed lo");
                    assert!(
                        gain_lo <= fmin && gain_hi >= fmax,
                        "gain band [{gain_lo},{gain_hi}] must CONTAIN flight \
                         [{fmin},{fmax}]"
                    );
                    assert!(
                        gain_lo <= prev_lo && gain_hi >= prev_hi,
                        "widening the margin narrowed the band"
                    );
                    prev_lo = gain_lo;
                    prev_hi = gain_hi;
                }
            }
        }

        let (off, warns) = validate_and_derive_band(0, f32::NAN, f32::NEG_INFINITY, -7.0)
            .expect("mode 0 always succeeds");
        assert_eq!(off.gain_band, None);
        assert_eq!(off.flight_band, None);
        assert_eq!(off.gain_band_margin_z, 0.0);
        assert!(warns.is_empty(), "mode 0 must yield zero warnings");
    }

    #[test]
    fn test_band_warning_margin_strict_at_two() {
        let (_, warns_at_2) =
            validate_and_derive_band(1, 1.0, 3.5, 2.0).expect("margin 2.0 must succeed");
        assert!(
            !warns_at_2
                .iter()
                .any(|w| matches!(w, BandWarning::MarginAboveTwo { .. })),
            "margin exactly 2.0 must NOT warn (strict boundary), got {warns_at_2:?}"
        );

        let (fields, warns_at_2_5) =
            validate_and_derive_band(1, 1.0, 3.5, 2.5).expect("a WARN must never become −1");
        assert!(
            fields.gain_band.is_some(),
            "margin 2.5 still derives a band (WARN, not rejection)"
        );
        assert!(
            warns_at_2_5
                .iter()
                .any(|w| matches!(w, BandWarning::MarginAboveTwo { .. })),
            "margin 2.5 must yield the margin warning, got {warns_at_2_5:?}"
        );
    }

    #[test]
    fn test_band_warnings_below_ground_and_taller_than_window() {
        let (_, warns) = validate_and_derive_band(1, -10.0, -5.0, 1.0).expect("valid inputs");
        assert!(
            warns
                .iter()
                .any(|w| matches!(w, BandWarning::GainBandBelowGround { .. })),
            "gain band [−11,−4] must carry the below-ground warning, got {warns:?}"
        );
        let (_, warns) = validate_and_derive_band(1, -10.0, -0.5, 1.0).expect("valid inputs");
        assert!(
            !warns
                .iter()
                .any(|w| matches!(w, BandWarning::GainBandBelowGround { .. })),
            "gain band reaching z >= 0 must NOT warn below-ground (the \
             predicate is on the GAIN band, not the flight band), got {warns:?}"
        );
        let (_, warns) = validate_and_derive_band(1, 0.0, 8.5, 1.0).expect("valid inputs");
        assert!(
            warns
                .iter()
                .any(|w| matches!(w, BandWarning::GainBandTallerThanWindow { .. })),
            "10.5 m gain band must carry the taller-than-window warning, got {warns:?}"
        );
        let (_, warns) = validate_and_derive_band(1, 1.0, 3.5, 1.0).expect("demo config valid");
        assert!(
            warns.is_empty(),
            "the demo config must yield zero warnings, got {warns:?}"
        );
        let (_, warns) = validate_and_derive_band(1, 0.0, 8.0, 1.0).expect("valid inputs");
        assert!(
            !warns
                .iter()
                .any(|w| matches!(w, BandWarning::GainBandTallerThanWindow { .. })),
            "height exactly the window must NOT warn (strict boundary), got {warns:?}"
        );
    }

    #[test]
    #[ignore]
    fn test_enabled_band_outside_window_zeroes_all_gains() {
        let _g = test_guard();
        if !cuda_available() {
            return;
        }

        fn carve_free_bubble() {
            let mut guard = PLANNER_STATE.lock().unwrap();
            let state = guard.as_mut().expect("planner initialized");
            for iz in 15..=35_i32 {
                for iy in 40..=60_i32 {
                    for ix in 40..=60_i32 {
                        let (dx, dy, dz) = (ix - 50, iy - 50, iz - 25);
                        if dx * dx + dy * dy + dz * dz <= 100 {
                            state
                                .grid
                                .set_voxel(ix as usize, iy as usize, iz as usize, FREE);
                        }
                    }
                }
            }
        }

        let odom = [0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let empty_cloud: [f32; 0] = [];
        let mut target = [0.0_f32; 4];
        let mut gain_buf = vec![0u32; 1000];

        shutdown();
        assert_eq!(init_with_band(0, 0.5, 30.0, 1, 100.0, 101.0, 0.0), 0);
        carve_free_bubble();
        assert_eq!(
            compute_target(&odom, &empty_cloud, 0, &mut target),
            0,
            "the cycle must succeed — all-zero gain is low gain, not failure"
        );
        let n_banded = get_gains(&mut gain_buf).expect("planner initialized");
        assert!(
            n_banded > 0,
            "sampler found no candidates — dead fixture; the all-zero \
             assert below would be vacuous"
        );
        assert!(
            gain_buf[..n_banded].iter().all(|&g| g == 0),
            "an out-of-window band must zero EVERY gain; a nonzero gain \
             means the compute_gains call site is not consuming \
             config.gain_band (got max {:?})",
            gain_buf[..n_banded].iter().max()
        );

        shutdown();
        assert_eq!(init_with_band(0, 0.5, 30.0, 0, 0.0, 0.0, 0.0), 0);
        carve_free_bubble();
        assert_eq!(compute_target(&odom, &empty_cloud, 0, &mut target), 0);
        let n_disabled = get_gains(&mut gain_buf).expect("planner initialized");
        assert!(
            n_disabled > 0 && gain_buf[..n_disabled].iter().any(|&g| g > 0),
            "the disabled twin minted zero gain everywhere — the fixture \
             cannot discriminate band-on from band-off"
        );

        shutdown();
    }

    #[test]
    #[ignore]
    fn test_mode0_init_paths_produce_identical_gains() {
        let _g = test_guard();
        if !cuda_available() {
            return;
        }

        let odom = [0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let cloud = ring_cloud(500, 5.0);
        let mut target = [0.0_f32; 4];

        shutdown();
        assert_eq!(init(0, 0.5, 30.0), 0);
        assert_eq!(compute_target(&odom, &cloud, 0, &mut target), 0);
        let gains_wrapper = {
            let guard = PLANNER_STATE.lock().unwrap();
            guard.as_ref().unwrap().last_gains.clone()
        };

        shutdown();
        assert_eq!(
            init_with_band(0, 0.5, 30.0, 0, f32::NAN, f32::INFINITY, -1.0),
            0
        );
        assert_eq!(compute_target(&odom, &cloud, 0, &mut target), 0);
        let gains_direct = {
            let guard = PLANNER_STATE.lock().unwrap();
            guard.as_ref().unwrap().last_gains.clone()
        };

        assert!(
            !gains_wrapper.is_empty() && gains_wrapper.iter().any(|&g| g > 0),
            "ring-cloud fixture is degenerate (empty or all-zero gains) — \
             the equality below would prove nothing"
        );
        assert_eq!(
            gains_wrapper, gains_direct,
            "wrapper-init and mode-0 init_with_band produced different \
             gains — the ignored floats leaked into the disabled path or \
             the wrapper drifted from the body"
        );

        shutdown();
    }

    #[test]
    fn test_ingest_intents_writes_pheromones_at_cell_resolution() {
        let mut pheromones = PheromoneMap::new(30_000_000_000);
        let resolution = 0.2;
        let peer_a = IntentMessage {
            drone_id: 2,
            x: 1.0,
            y: 2.0,
            z: 3.0,
            timestamp: 1_000,
        };
        let peer_b = IntentMessage {
            drone_id: 3,
            x: -0.5,
            y: 0.5,
            z: 0.0,
            timestamp: 2_000,
        };
        ingest_intents(&[peer_a, peer_b], resolution, &mut pheromones, 3_000);

        let cell_a = pheromones.get((5, 10, 15)).expect("peer A claim present");
        assert_eq!(cell_a.drone_id, 2);
        assert_eq!(cell_a.timestamp, 1_000);
        let cell_b = pheromones.get((-3, 2, 0)).expect("peer B claim present");
        assert_eq!(cell_b.drone_id, 3);
        assert_eq!(cell_b.timestamp, 2_000);
    }

    #[test]
    fn test_ingest_intents_sweeps_expired_tail() {
        let decay_nanos = 30_000_000_000;
        let mut pheromones = PheromoneMap::new(decay_nanos);
        let stale = IntentMessage {
            drone_id: 1,
            x: 0.0,
            y: 0.0,
            z: 0.0,
            timestamp: 100,
        };
        let fresh = IntentMessage {
            drone_id: 1,
            x: 2.0,
            y: 0.0,
            z: 0.0,
            timestamp: 30_000_000_000,
        };
        ingest_intents(&[stale, fresh], 0.2, &mut pheromones, decay_nanos + 101);
        assert_eq!(pheromones.len(), 1);
        assert!(pheromones.get((0, 0, 0)).is_none(), "stale must be swept");
        assert!(pheromones.get((10, 0, 0)).is_some(), "fresh must survive");
    }

    #[test]
    fn test_ingest_intents_drops_non_finite_coords() {
        let mut pheromones = PheromoneMap::new(30_000_000_000);
        let nan = IntentMessage {
            drone_id: 1,
            x: f32::NAN,
            y: 0.0,
            z: 0.0,
            timestamp: 100,
        };
        let inf = IntentMessage {
            drone_id: 2,
            x: 0.0,
            y: f32::INFINITY,
            z: 0.0,
            timestamp: 100,
        };
        let valid = IntentMessage {
            drone_id: 3,
            x: 4.0,
            y: 4.0,
            z: 0.0,
            timestamp: 100,
        };
        ingest_intents(&[nan, inf, valid], 0.2, &mut pheromones, 200);
        assert_eq!(pheromones.len(), 1, "only the finite intent may land");
        assert_eq!(pheromones.get((20, 20, 0)).unwrap().drone_id, 3);
    }

    fn seed_claim(pheromones: &mut PheromoneMap, cell: (i32, i32, i32), claimer: DroneId) {
        pheromones.merge(cell, PheromoneEntry::new(1_000, claimer));
    }

    #[test]
    fn test_penalty_applies_on_peer_claim() {
        let mut pheromones = PheromoneMap::new(30_000_000_000);
        seed_claim(&mut pheromones, (5, 0, 0), 2);
        let eff = compute_effective_gain(100, [1.0, 0.0, 0.0], &pheromones, 1, 0.5, 0.2);
        assert!((eff - 50.0).abs() < 1e-4);
    }

    #[test]
    fn test_no_penalty_on_unclaimed_cell() {
        let pheromones = PheromoneMap::new(30_000_000_000);
        let eff = compute_effective_gain(100, [1.0, 0.0, 0.0], &pheromones, 1, 0.5, 0.2);
        assert!((eff - 100.0).abs() < 1e-4);
    }

    #[test]
    fn test_no_penalty_on_self_claim() {
        let mut pheromones = PheromoneMap::new(30_000_000_000);
        seed_claim(&mut pheromones, (5, 0, 0), 1);
        let eff = compute_effective_gain(100, [1.0, 0.0, 0.0], &pheromones, 1, 0.5, 0.2);
        assert!((eff - 100.0).abs() < 1e-4);
    }

    #[test]
    fn test_penalty_zero_is_identity_on_claim() {
        let mut pheromones = PheromoneMap::new(30_000_000_000);
        seed_claim(&mut pheromones, (5, 0, 0), 2);
        let eff = compute_effective_gain(100, [1.0, 0.0, 0.0], &pheromones, 1, 0.0, 0.2);
        assert!((eff - 100.0).abs() < 1e-4);
    }

    #[test]
    fn test_penalty_one_zeroes_claimed_gain() {
        let mut pheromones = PheromoneMap::new(30_000_000_000);
        seed_claim(&mut pheromones, (5, 0, 0), 2);
        let eff = compute_effective_gain(100, [1.0, 0.0, 0.0], &pheromones, 1, 1.0, 0.2);
        assert!(eff.abs() < 1e-4);
    }

    #[test]
    fn test_penalty_preserves_zero_raw_gain() {
        let mut pheromones = PheromoneMap::new(30_000_000_000);
        seed_claim(&mut pheromones, (5, 0, 0), 2);
        let eff = compute_effective_gain(0, [1.0, 0.0, 0.0], &pheromones, 1, 0.5, 0.2);
        assert!(eff.abs() < 1e-4);
    }

    #[test]
    fn test_penalty_non_finite_coords_short_circuits() {
        let mut pheromones = PheromoneMap::new(30_000_000_000);
        seed_claim(&mut pheromones, (5, 0, 0), 2);
        let eff_nan = compute_effective_gain(100, [f32::NAN, 0.0, 0.0], &pheromones, 1, 0.5, 0.2);
        assert!((eff_nan - 100.0).abs() < 1e-4);
        let eff_inf =
            compute_effective_gain(100, [0.0, f32::INFINITY, 0.0], &pheromones, 1, 0.5, 0.2);
        assert!((eff_inf - 100.0).abs() < 1e-4);
    }

    #[test]
    fn test_argmax_shifts_on_peer_claim() {
        let mut pheromones = PheromoneMap::new(30_000_000_000);
        seed_claim(&mut pheromones, (5, 0, 0), 2);
        let candidates = [[1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [5.0, 0.0, 0.0]];
        let gains = [100u32, 90, 80];
        let (idx, raw_at_idx) =
            select_best_candidate(&candidates, &gains, &pheromones, 1, 0.5, 0.2)
                .expect("non-empty candidates must yield a selection");
        assert_eq!(idx, 1);
        assert_eq!(raw_at_idx, 90);
    }

    #[test]
    fn test_argmax_unchanged_when_winner_unclaimed() {
        let pheromones = PheromoneMap::new(30_000_000_000);
        let candidates = [[1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [5.0, 0.0, 0.0]];
        let gains = [100u32, 90, 80];
        let (idx, raw_at_idx) =
            select_best_candidate(&candidates, &gains, &pheromones, 1, 0.5, 0.2)
                .expect("non-empty candidates must yield a selection");
        assert_eq!(idx, 0);
        assert_eq!(raw_at_idx, 100);
    }

    #[test]
    fn test_argmax_preserved_among_unclaimed_candidates() {
        let pheromones = PheromoneMap::new(30_000_000_000);
        let candidates = [[1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [5.0, 0.0, 0.0]];
        let gains = [100u32, 90, 80];
        for &penalty in &[0.0f32, 0.25, 0.5, 0.75, 1.0] {
            let (idx, _) = select_best_candidate(&candidates, &gains, &pheromones, 1, penalty, 0.2)
                .expect("non-empty");
            assert_eq!(idx, 0, "penalty={} must not shift argmax", penalty);
        }
    }

    #[test]
    fn test_select_best_candidate_empty_inputs() {
        let pheromones = PheromoneMap::new(30_000_000_000);
        let result = select_best_candidate(&[], &[], &pheromones, 1, 0.5, 0.2);
        assert!(result.is_none());
    }

    #[test]
    fn test_stale_peer_claim_does_not_penalize_after_sweep() {
        let decay = 30_000_000_000u64;
        let mut pheromones = PheromoneMap::new(decay);

        let stale = IntentMessage {
            drone_id: 2,
            x: 1.0,
            y: 0.0,
            z: 0.0,
            timestamp: 100,
        };
        ingest_intents(&[stale], 0.2, &mut pheromones, 100);
        let eff_before = compute_effective_gain(100, [1.0, 0.0, 0.0], &pheromones, 1, 0.5, 0.2);
        assert!(
            (eff_before - 50.0).abs() < 1e-4,
            "pre-sweep: claim present → penalty 50, got {eff_before}"
        );

        ingest_intents(&[], 0.2, &mut pheromones, decay + 101);
        assert_eq!(pheromones.len(), 0, "stale entry must have been swept");

        let eff_after = compute_effective_gain(100, [1.0, 0.0, 0.0], &pheromones, 1, 0.5, 0.2);
        assert!(
            (eff_after - 100.0).abs() < 1e-4,
            "post-sweep: no claim → no penalty, got {eff_after}"
        );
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

        assert_eq!(init(0, 0.5, 30.0), 0);

        let odom = [0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let cloud = ring_cloud(200, 5.0);
        let mut target = [0.0_f32; 4];

        let result = compute_target(&odom, &cloud, 0, &mut target);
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

        assert_eq!(init(0, 0.5, 30.0), 0);

        let odom = [0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let cloud = ring_cloud(1000, 6.0);
        let mut target = [0.0_f32; 4];

        let _ = compute_target(&odom, &cloud, 0, &mut target);

        let start = std::time::Instant::now();
        let result = compute_target(&odom, &cloud, 0, &mut target);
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
        assert_eq!(init(0, 0.5, 30.0), 0);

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
        assert_eq!(init(0, 0.5, 30.0), 0);

        let odom = [0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let cloud = ring_cloud(500, 5.0);
        let mut target = [0.0_f32; 4];
        assert_eq!(compute_target(&odom, &cloud, 0, &mut target), 0);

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
        let decay_nanos = (config.pheromone_decay_sec as f64 * 1.0e9) as u64;
        PlannerState {
            grid,
            graph,
            config,
            rng: Pcg32::new(0xA37_4E2),
            mode: Mode::Local,
            low_gain_streak: 0,
            global_path: None,
            global_target: None,
            drone_id: 0,
            pheromones: PheromoneMap::new(decay_nanos),
            peer_graph_nodes: PeerGraphNodes::new(),
            swarm: None,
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

    fn make_graph_msg(
        drone_id: DroneId,
        peer_node_id: u32,
        pos: [f32; 3],
        ts: Timestamp,
    ) -> GraphNodeMessage {
        GraphNodeMessage {
            drone_id,
            peer_node_id,
            x: pos[0],
            y: pos[1],
            z: pos[2],
            timestamp: ts,
        }
    }

    #[test]
    fn test_successful_local_insert_publishes_graph_node() {
        let swarm = SwarmState::new_for_test(7);
        maybe_publish_new_graph_node(Some(&swarm), 7, Some(42), [1.5, -2.25, 0.5], 1_234_567_890);
        let log = swarm.published_graph_nodes_for_test();
        assert_eq!(log.len(), 1);
        let msg = log[0];
        assert_eq!(msg.drone_id, 7);
        assert_eq!(msg.peer_node_id, 42);
        assert_eq!(msg.x, 1.5);
        assert_eq!(msg.y, -2.25);
        assert_eq!(msg.z, 0.5);
        assert_eq!(msg.timestamp, 1_234_567_890);
    }

    #[test]
    fn test_skipped_local_insert_does_not_publish() {
        let swarm = SwarmState::new_for_test(7);
        maybe_publish_new_graph_node(Some(&swarm), 7, None, [0.0, 0.0, 0.0], 100);
        assert!(swarm.published_graph_nodes_for_test().is_empty());
    }

    #[test]
    fn test_no_swarm_no_publish_no_error() {
        maybe_publish_new_graph_node(None, 7, Some(42), [1.0, 2.0, 3.0], 100);
    }

    #[test]
    fn test_peer_graph_node_does_not_populate_pheromones() {
        let mut state = make_state(PlannerConfig::default());
        let before = state.pheromones.len();
        let msg = make_graph_msg(2, 17, [1.0, 2.0, 3.0], 100);
        state.peer_graph_nodes.merge(&msg);
        assert_eq!(
            state.pheromones.len(),
            before,
            "peer graph-node merge must not touch pheromones"
        );
    }

    #[test]
    fn test_peer_graph_node_does_not_trigger_swarm_penalty() {
        let mut state = make_state(PlannerConfig::default());
        let msg = make_graph_msg(2, 17, [1.0, 0.0, 0.0], 100);
        state.peer_graph_nodes.merge(&msg);
        let eff = compute_effective_gain(
            100,
            [1.0, 0.0, 0.0],
            &state.pheromones,
            state.drone_id,
            state.config.swarm_penalty,
            state.grid.resolution(),
        );
        assert!(
            (eff - 100.0).abs() < 1e-4,
            "peer graph-node alone must not trigger swarm penalty (got {eff})"
        );
    }

    #[test]
    fn test_peer_graph_node_does_not_insert_into_local_graph() {
        let mut state = make_state(PlannerConfig::default());
        mark_free(&mut state, [0.0, 0.0, 0.0]);
        mark_free(&mut state, [6.0, 0.0, 0.0]);
        let _ = state
            .graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &state.grid);
        let _ = state
            .graph
            .insert_node_if_needed([6.0, 0.0, 0.0], &state.grid);
        let local_count_before = state.graph.len();
        let msg = make_graph_msg(2, 17, [3.0, 0.0, 0.0], 100);
        state.peer_graph_nodes.merge(&msg);
        assert_eq!(
            state.graph.len(),
            local_count_before,
            "peer graph-node merge must not touch state.graph"
        );
        assert_eq!(state.peer_graph_nodes.len(), 1);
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
        assert_eq!(init(0, 0.5, 30.0), 0);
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
        assert_eq!(init(0, 0.5, 30.0), 0);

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

    #[test]
    fn test_init_enables_world_memory_by_default() {
        let _g = test_guard();
        shutdown();
        assert!(
            PlannerConfig::default().world_memory,
            "PlannerConfig::default().world_memory flipped to false — the \
             treadmill fix silently became opt-in (Q2/D-1 violation)"
        );
        assert_eq!(init(0, 0.5, 30.0), 0);
        {
            let guard = PLANNER_STATE.lock().unwrap();
            let state = guard.as_ref().expect("init just succeeded");
            assert!(
                state.grid.world_memory().is_some(),
                "init did not enable world memory on the grid despite \
                 config.world_memory == true — the config is unwired"
            );
        }
        shutdown();
    }

    #[test]
    #[ignore]
    fn test_planning_cycle_under_budget_with_forced_recenter() {
        let _g = test_guard();
        if !cuda_available() {
            return;
        }

        let time_recenter = |shift_voxels: f32| {
            let mut g = VoxelGrid::new(100, 100, 50, 0.2);
            g.enable_world_memory();
            for iz in 0..50 {
                for iy in 0..100 {
                    for ix in 0..100 {
                        g.set_voxel(ix, iy, iz, FREE);
                    }
                }
            }
            let t0 = std::time::Instant::now();
            g.recenter(10.0 + shift_voxels * 0.2, 10.0, 5.0);
            t0.elapsed()
        };
        let worst = time_recenter(99.0);
        let typical = time_recenter(35.0);
        eprintln!(
            "[AETHER] EX3b recenter timings (dev, all-FREE 100x100x50, memory ON): \
             worst-overlap shift=99: {:.3} ms; shift=35: {:.3} ms",
            worst.as_secs_f64() * 1e3,
            typical.as_secs_f64() * 1e3,
        );

        shutdown();
        assert_eq!(init(0, 0.5, 30.0), 0);

        let cloud = ring_cloud(1000, 6.0);
        let mut target = [0.0_f32; 4];

        let odom_center = [0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let _ = compute_target(&odom_center, &cloud, 0, &mut target);
        let _ = compute_target(&odom_center, &cloud, 0, &mut target);

        let odom_edge = [7.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let start = std::time::Instant::now();
        let result = compute_target(&odom_edge, &cloud, 0, &mut target);
        let elapsed = start.elapsed();

        assert_eq!(result, 0, "timed cycle with forced recenter should succeed");
        {
            let guard = PLANNER_STATE.lock().unwrap();
            let state = guard.as_ref().expect("planner is initialized");
            let (ox, _, _) = state.grid.origin();
            assert!(
                (ox - (-10.0)).abs() > 1e-3,
                "grid origin unchanged — no recenter fired inside the timed \
                 cycle; the perf gate measured nothing"
            );
        }
        assert!(
            elapsed.as_millis() < 50,
            "planning cycle with in-cycle recenter took {}ms, over the 50ms \
             Jetson budget",
            elapsed.as_millis()
        );
        eprintln!(
            "[AETHER] test_planning_cycle_under_budget_with_forced_recenter: \
             {}ms ({} us)",
            elapsed.as_millis(),
            elapsed.as_micros()
        );

        shutdown();
    }
}
