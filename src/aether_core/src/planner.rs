// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashSet, VecDeque};
use std::fmt;
use std::sync::Mutex;

use crate::cuda_bridge;
use crate::frontier::FrontierSet;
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
const RESELECT_CAP: u32 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Local,
    Global,
    Done,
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
    cluster_min: usize,
    cluster_split_xy: f32,
    max_cluster_visits: u8,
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
            cluster_min: 25,
            cluster_split_xy: 3.0,
            max_cluster_visits: 3,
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
    global_cluster: Option<u64>,
    global_goal: Option<[f32; 3]>,
    frontiers: FrontierSet,
    reselect: Option<(u64, u32)>,
    route_skip: HashSet<u64>,
    done_logged_counts: Option<(usize, usize)>,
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

    let frontiers = FrontierSet::new(
        config.cluster_min,
        config.cluster_split_xy,
        config.flight_band,
        config.gain_band,
    );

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
        global_cluster: None,
        global_goal: None,
        frontiers,
        reselect: None,
        route_skip: HashSet::new(),
        done_logged_counts: None,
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

    let dirty = state.grid.insert_cloud(cloud, &[x, y, z]);
    state.frontiers.integrate(&state.grid, dirty);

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
        state.config.flight_band,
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

    let selection = select_first_feasible_candidate(
        &candidates,
        &gains,
        &state.pheromones,
        state.drone_id,
        state.config.swarm_penalty,
        state.grid.resolution(),
        &state.grid,
        [x, y, z],
    );
    let (local_candidate, best_gain) = match selection {
        Some((idx, raw)) => (Some(candidates[idx]), raw),
        None => {
            eprintln!(
                "[AETHER] WARN: all candidates blocked — no supercover-feasible \
                 candidate among {}; emitting hover at current pose",
                candidates.len()
            );
            (None, 0)
        }
    };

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
    state.last_target_idx = selection.map(|(idx, _)| idx);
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

#[cfg(test)]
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

#[allow(clippy::too_many_arguments)]
fn select_first_feasible_candidate(
    candidates: &[[f32; 3]],
    raw_gains: &[u32],
    pheromones: &PheromoneMap,
    self_drone_id: DroneId,
    swarm_penalty: f32,
    resolution: f32,
    grid: &VoxelGrid,
    drone_pos: [f32; 3],
) -> Option<(usize, u32)> {
    if candidates.is_empty() || raw_gains.len() != candidates.len() {
        return None;
    }
    let effective: Vec<f32> = (0..candidates.len())
        .map(|i| {
            compute_effective_gain(
                raw_gains[i],
                candidates[i],
                pheromones,
                self_drone_id,
                swarm_penalty,
                resolution,
            )
        })
        .collect();
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by(|&a, &b| effective[b].total_cmp(&effective[a]).then(a.cmp(&b)));
    for &i in &order {
        if grid.supercover_line_of_sight(drone_pos, candidates[i]) {
            return Some((i, raw_gains[i]));
        }
    }
    None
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
    goal: Option<[f32; 3]>,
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
    if let Some(goal) = goal {
        if !grid.supercover_line_of_sight(prev, goal) {
            return true;
        }
    }
    false
}

#[derive(Debug, PartialEq)]
enum RouteOutcome {
    Route {
        path: VecDeque<NodeId>,
        cluster: u64,
        approach: [f32; 3],
    },
    NoClusters,
    Unroutable,
}

fn anchor_for(approach: [f32; 3], graph: &TopologicalGraph, grid: &VoxelGrid) -> Option<NodeId> {
    let mut best_los: Option<(f32, NodeId)> = None;
    let mut best_any: Option<(f32, NodeId)> = None;
    let better = |dist: f32, id: NodeId, cur: &Option<(f32, NodeId)>| match *cur {
        None => true,
        Some((best_dist, best_id)) => dist < best_dist || (dist == best_dist && id < best_id),
    };
    for id in graph.node_ids() {
        let pos = graph.position(id).expect("id came from node_ids()");
        let dx = pos.x - approach[0];
        let dy = pos.y - approach[1];
        let dz = pos.z - approach[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        if better(dist, id, &best_any) {
            best_any = Some((dist, id));
        }
        if better(dist, id, &best_los) && grid.line_of_sight([pos.x, pos.y, pos.z], approach) {
            best_los = Some((dist, id));
        }
    }
    best_los.or(best_any).map(|(_, id)| id)
}

fn try_route_to_cluster(
    drone_pos: [f32; 3],
    frontiers: &FrontierSet,
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    max_cluster_visits: u8,
    route_skip: &HashSet<u64>,
) -> RouteOutcome {
    let from_node = graph.nearest_node(drone_pos);
    let mut any_unretired = false;
    let mut best: Option<(f32, VecDeque<NodeId>, u64, [f32; 3])> = None;
    for cluster in frontiers.clusters() {
        if cluster.visits >= max_cluster_visits {
            continue;
        }
        any_unretired = true;
        if route_skip.contains(&cluster.id) {
            continue;
        }
        let Some(from) = from_node else {
            continue;
        };
        let Some(anchor) = anchor_for(cluster.approach, graph, grid) else {
            continue;
        };
        let Some(path) = graph.shortest_path(from, anchor) else {
            continue;
        };
        let mut cost = 0.0_f32;
        for pair in path.windows(2) {
            let a = graph.position(pair[0]).expect("path node exists");
            let b = graph.position(pair[1]).expect("path node exists");
            let (dx, dy, dz) = (b.x - a.x, b.y - a.y, b.z - a.z);
            cost += (dx * dx + dy * dy + dz * dz).sqrt();
        }
        let anchor_pos = graph.position(anchor).expect("anchor exists");
        let (dx, dy, dz) = (
            cluster.approach[0] - anchor_pos.x,
            cluster.approach[1] - anchor_pos.y,
            cluster.approach[2] - anchor_pos.z,
        );
        cost += (dx * dx + dy * dy + dz * dz).sqrt();
        let score = if cost == 0.0 {
            f32::INFINITY
        } else {
            cluster.cells.len() as f32 / cost
        };
        let is_better = match &best {
            None => true,
            Some((best_score, ..)) => score > *best_score,
        };
        if is_better {
            best = Some((score, VecDeque::from(path), cluster.id, cluster.approach));
        }
    }
    if !any_unretired {
        return RouteOutcome::NoClusters;
    }
    match best {
        Some((_, path, cluster, approach)) => RouteOutcome::Route {
            path,
            cluster,
            approach,
        },
        None => RouteOutcome::Unroutable,
    }
}

fn live_retired_counts(frontiers: &FrontierSet, max_visits: u8) -> (usize, usize) {
    let clusters = frontiers.clusters();
    let live = clusters.len();
    let retired = clusters.iter().filter(|c| c.visits >= max_visits).count();
    (live, retired)
}

fn done_retired_note(retired: usize) -> &'static str {
    if retired > 0 {
        " — retired clusters remain — NOT completion evidence"
    } else {
        ""
    }
}

impl PlannerState {
    fn select_route(&mut self, drone_pos: [f32; 3]) -> RouteOutcome {
        let frontiers = &self.frontiers;
        self.route_skip.retain(|id| frontiers.is_alive(*id));
        loop {
            let outcome = try_route_to_cluster(
                drone_pos,
                &self.frontiers,
                &self.graph,
                &self.grid,
                self.config.max_cluster_visits,
                &self.route_skip,
            );
            let RouteOutcome::Route { cluster, .. } = &outcome else {
                return outcome;
            };
            let id = *cluster;
            let count = match self.reselect {
                Some((prev, n)) if prev == id => n + 1,
                _ => 1,
            };
            if count >= RESELECT_CAP {
                eprintln!(
                    "[AETHER] WARN: backstop — cluster {} re-selected {}x without \
                     arrival; skipping it for the id's lifetime and re-ranking",
                    id, count
                );
                self.route_skip.insert(id);
                self.reselect = None;
                continue;
            }
            self.reselect = Some((id, count));
            return outcome;
        }
    }

    fn update_and_select_target(
        &mut self,
        drone_pos: [f32; 3],
        local_candidate: Option<[f32; 3]>,
        best_gain: u32,
    ) -> [f32; 4] {
        debug_assert!(
            local_candidate.is_some() || best_gain == 0,
            "caller contract (SA-EX9b.4): an all-blocked cycle (None) must \
             carry best_gain == 0"
        );
        if best_gain >= self.config.gain_threshold {
            self.low_gain_streak = 0;
        } else {
            self.low_gain_streak = self.low_gain_streak.saturating_add(1);
        }

        if self.mode == Mode::Done {
            let (live, retired) =
                live_retired_counts(&self.frontiers, self.config.max_cluster_visits);
            let wake_cluster = live > retired;
            let wake_gain = best_gain >= self.config.gain_threshold;
            if wake_cluster || wake_gain {
                let reason = match (wake_cluster, wake_gain) {
                    (true, true) => "live unretired cluster + feasible gain",
                    (true, false) => "live unretired cluster",
                    _ => "feasible gain",
                };
                eprintln!(
                    "[AETHER] DONE → LOCAL: woken by {} (live={} retired={} \
                     best_gain={})",
                    reason, live, retired, best_gain
                );
                self.mode = Mode::Local;
                self.low_gain_streak = 0;
                self.done_logged_counts = None;
            } else if self.done_logged_counts != Some((live, retired)) {
                eprintln!("[AETHER] DONE: live={} retired={}", live, retired);
                self.done_logged_counts = Some((live, retired));
            }
        }

        if self.mode == Mode::Global {
            let path_is_stale = self
                .global_path
                .as_ref()
                .map(|p| {
                    global_path_blocked(p, drone_pos, self.global_goal, &self.graph, &self.grid)
                })
                .unwrap_or(true);
            let cluster_still_live = self
                .global_cluster
                .is_some_and(|id| self.frontiers.is_alive(id));
            if path_is_stale || !cluster_still_live {
                match self.select_route(drone_pos) {
                    RouteOutcome::Route {
                        path,
                        cluster,
                        approach,
                    } => {
                        eprintln!(
                            "[AETHER] GLOBAL: route invalidated — re-routed to cluster {} \
                             ({} hops, approach ({:.2}, {:.2}, {:.2}))",
                            cluster,
                            path.len(),
                            approach[0],
                            approach[1],
                            approach[2]
                        );
                        self.global_path = Some(path);
                        self.global_cluster = Some(cluster);
                        self.global_goal = Some(approach);
                    }
                    RouteOutcome::Unroutable => {
                        eprintln!(
                            "[AETHER] WARN: GLOBAL re-route unroutable (clusters live, no \
                             route) — falling back to LOCAL"
                        );
                        self.global_path = None;
                        self.global_cluster = None;
                        self.global_goal = None;
                        self.mode = Mode::Local;
                        self.low_gain_streak = 0;
                    }
                    RouteOutcome::NoClusters => {
                        let (live, retired) =
                            live_retired_counts(&self.frontiers, self.config.max_cluster_visits);
                        eprintln!(
                            "[AETHER] GLOBAL → DONE: no live unretired clusters \
                             (live={} retired={}) — hovering at current pose; \
                             reversible: a new live cluster or feasible gain \
                             ≥ {} wakes to LOCAL{}",
                            live,
                            retired,
                            self.config.gain_threshold,
                            done_retired_note(retired)
                        );
                        self.global_path = None;
                        self.global_cluster = None;
                        self.global_goal = None;
                        self.mode = Mode::Done;
                        self.low_gain_streak = 0;
                        self.done_logged_counts = Some((live, retired));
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
            }

            if self.mode == Mode::Global {
                if let (Some(goal), Some(cluster)) = (self.global_goal, self.global_cluster) {
                    let dx = goal[0] - drone_pos[0];
                    let dy = goal[1] - drone_pos[1];
                    let dz = goal[2] - drone_pos[2];
                    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                    if dist < self.config.arrival_radius && self.frontiers.is_alive(cluster) {
                        self.frontiers.record_arrival(cluster);
                        eprintln!(
                            "[AETHER] GLOBAL: arrived at cluster {} — switching to LOCAL",
                            cluster
                        );
                        self.global_path = None;
                        self.global_cluster = None;
                        self.global_goal = None;
                        self.mode = Mode::Local;
                        self.low_gain_streak = 0;
                        self.reselect = None;
                    }
                }
            }
        }

        if self.mode == Mode::Local && self.low_gain_streak >= self.config.hysteresis_k {
            match self.select_route(drone_pos) {
                RouteOutcome::Route {
                    path,
                    cluster,
                    approach,
                } => {
                    eprintln!(
                        "[AETHER] LOCAL → GLOBAL: streak {} ≥ {}, routing to cluster {} \
                         ({} hops, approach ({:.2}, {:.2}, {:.2}))",
                        self.low_gain_streak,
                        self.config.hysteresis_k,
                        cluster,
                        path.len(),
                        approach[0],
                        approach[1],
                        approach[2]
                    );
                    self.global_path = Some(path);
                    self.global_cluster = Some(cluster);
                    self.global_goal = Some(approach);
                    self.mode = Mode::Global;
                }
                RouteOutcome::Unroutable => {
                    eprintln!(
                        "[AETHER] WARN: low-gain streak {} ≥ {} but routing unroutable \
                         (clusters live, no route) — staying LOCAL",
                        self.low_gain_streak, self.config.hysteresis_k,
                    );
                }
                RouteOutcome::NoClusters => {
                    let (live, retired) =
                        live_retired_counts(&self.frontiers, self.config.max_cluster_visits);
                    eprintln!(
                        "[AETHER] LOCAL → DONE: streak {} ≥ {} and no live \
                         unretired clusters (live={} retired={}) — hovering at \
                         current pose; reversible: a new live cluster or \
                         feasible gain ≥ {} wakes to LOCAL{}",
                        self.low_gain_streak,
                        self.config.hysteresis_k,
                        live,
                        retired,
                        self.config.gain_threshold,
                        done_retired_note(retired)
                    );
                    self.mode = Mode::Done;
                    self.low_gain_streak = 0;
                    self.done_logged_counts = Some((live, retired));
                }
            }
        }

        if self.mode == Mode::Done {
            return [
                drone_pos[0],
                drone_pos[1],
                drone_pos[2],
                self.last_target[3],
            ];
        }
        if self.mode == Mode::Global {
            if let Some(path) = &self.global_path {
                if let Some(&head) = path.front() {
                    if let Some(hp) = self.graph.position(head) {
                        let yaw = (hp.y - drone_pos[1]).atan2(hp.x - drone_pos[0]);
                        return [hp.x, hp.y, hp.z, yaw];
                    }
                } else if let Some(goal) = self.global_goal {
                    let yaw = (goal[1] - drone_pos[1]).atan2(goal[0] - drone_pos[0]);
                    return [goal[0], goal[1], goal[2], yaw];
                }
            }
        }
        match local_candidate {
            Some(c) => {
                let yaw = (c[1] - drone_pos[1]).atan2(c[0] - drone_pos[0]);
                [c[0], c[1], c[2], yaw]
            }
            None => {
                [
                    drone_pos[0],
                    drone_pos[1],
                    drone_pos[2],
                    self.last_target[3],
                ]
            }
        }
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
    let anchors: HashSet<NodeId> = state
        .frontiers
        .clusters()
        .iter()
        .filter_map(|c| anchor_for(c.approach, &state.graph, &state.grid))
        .collect();
    let cap = (positions_buf.len() / 3)
        .min(frontier_buf.len())
        .min(ids.len());
    for (i, id) in ids.iter().take(cap).enumerate() {
        let pos = state.graph.position(*id).expect("id came from node_ids()");
        positions_buf[i * 3] = pos.x;
        positions_buf[i * 3 + 1] = pos.y;
        positions_buf[i * 3 + 2] = pos.z;
        frontier_buf[i] = u8::from(anchors.contains(id));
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
        Mode::Done => 2,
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

pub fn get_frontier_clusters(centroids_buf: &mut [f32], counts_buf: &mut [u32]) -> Option<usize> {
    let guard = PLANNER_STATE.lock().ok()?;
    let state = guard.as_ref()?;
    let clusters = state.frontiers.clusters();
    let cap = (centroids_buf.len() / 3)
        .min(counts_buf.len())
        .min(clusters.len());
    for (i, cluster) in clusters.iter().take(cap).enumerate() {
        centroids_buf[i * 3] = cluster.centroid[0];
        centroids_buf[i * 3 + 1] = cluster.centroid[1];
        centroids_buf[i * 3 + 2] = cluster.centroid[2];
        counts_buf[i] = cluster.cells.len() as u32;
    }
    Some(cap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel_grid::{FREE, OCCUPIED, UNKNOWN};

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
            "the run-1..4 config (flight [1.0, 3.5], margin 1.0) is the happy path"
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
        let (fields, _) = validate_and_derive_band(1, 1.0, 3.5, 1.0).expect("fixture band valid");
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
        let (_, warns) = validate_and_derive_band(1, 1.0, 3.5, 1.0).expect("fixture band valid");
        assert!(
            warns.is_empty(),
            "the run-1..4 config must yield zero warnings, got {warns:?}"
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
    fn test_enabled_band_saturated_slab_zeroes_all_gains() {
        let _g = test_guard();
        if !cuda_available() {
            return;
        }

        fn carve_free_slab() {
            let mut guard = PLANNER_STATE.lock().unwrap();
            let state = guard.as_mut().expect("planner initialized");
            let (dim_x, dim_y, _) = state.grid.dims();
            for iz in 18..=31_usize {
                for iy in 0..dim_y {
                    for ix in 0..dim_x {
                        state.grid.set_voxel(ix, iy, iz, FREE);
                    }
                }
            }
        }

        fn assert_slab_saturated() {
            let guard = PLANNER_STATE.lock().unwrap();
            let state = guard.as_ref().expect("planner initialized");
            let (dim_x, dim_y, dim_z) = state.grid.dims();
            let (_, _, origin_z) = state.grid.origin();
            let (lo_iz, hi_iz) = cuda_bridge::band_world_to_z_idx(
                Some((-1.0, 1.0)),
                origin_z,
                state.grid.resolution(),
            );
            let lo = lo_iz.max(0) as usize;
            let hi = (hi_iz.min(dim_z as i32 - 1)) as usize;
            assert!(
                lo <= hi,
                "the band must intersect the window for this fixture to mean \
                 anything (got index range [{lo_iz}, {hi_iz}])"
            );
            for iz in lo..=hi {
                for iy in 0..dim_y {
                    for ix in 0..dim_x {
                        assert_ne!(
                            state.grid.get_voxel(ix, iy, iz),
                            UNKNOWN,
                            "fixture rot: UNKNOWN voxel ({ix}, {iy}, {iz}) is \
                             inside the kernel's band index range [{lo}, {hi}] \
                             — the slab is not saturated and the all-zero \
                             assert is vacuous"
                        );
                    }
                }
            }
        }

        let odom = [0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let empty_cloud: [f32; 0] = [];
        let mut target = [0.0_f32; 4];
        let mut gain_buf = vec![0u32; 1000];

        shutdown();
        assert_eq!(init_with_band(0, 0.5, 30.0, 1, -1.0, 1.0, 0.0), 0);
        carve_free_slab();
        assert_slab_saturated();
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
            "a saturated in-band slab must zero EVERY gain; a nonzero gain \
             means the compute_gains call site is not consuming \
             config.gain_band (got max {:?})",
            gain_buf[..n_banded].iter().max()
        );

        shutdown();
        assert_eq!(init_with_band(0, 0.5, 30.0, 0, 0.0, 0.0, 0.0), 0);
        carve_free_slab();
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
    fn test_mode1_unreachable_band_cycle_returns_no_target() {
        let _g = test_guard();
        shutdown();

        let (_, warns) =
            validate_and_derive_band(1, 100.0, 101.0, 0.0).expect("mode-1 inputs are valid");
        assert!(
            warns
                .iter()
                .any(|w| matches!(w, BandWarning::GainBandOutsideInitialWindow { .. })),
            "band [100,101] must raise the initial-window L-WARN, got {warns:?}"
        );

        assert_eq!(init_with_band(0, 0.5, 30.0, 1, 100.0, 101.0, 0.0), 0);

        {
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

        {
            let guard = PLANNER_STATE.lock().unwrap();
            let state = guard.as_ref().expect("planner initialized");
            let mut probe_rng = Pcg32::new(4242);
            let unbanded = sample_candidates(
                &state.grid,
                [0.0, 0.0, 0.0],
                state.config.num_candidates,
                state.config.sample_radius,
                None,
                &mut probe_rng,
            );
            assert!(
                !unbanded.is_empty(),
                "dead fixture: the unbanded draw found nothing on this grid, \
                 so the banded emptiness below would prove nothing"
            );
            let banded = sample_candidates(
                &state.grid,
                [0.0, 0.0, 0.0],
                state.config.num_candidates,
                state.config.sample_radius,
                Some((100.0, 101.0)),
                &mut probe_rng,
            );
            assert!(
                banded.is_empty(),
                "a band 100 m up is unreachable from the origin — the clamp \
                 must yield an empty set, got {} candidates",
                banded.len()
            );
        }

        const SENTINEL: f32 = -98_765.5;
        let odom = [0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let mut target = [SENTINEL; 4];
        assert_eq!(
            compute_target(&odom, &[], 0, &mut target),
            -1,
            "a cycle with an empty in-band candidate set must publish no target"
        );
        assert_eq!(
            target, [SENTINEL; 4],
            "the no-target branch wrote the out-buffer"
        );

        let mut cand_buf = vec![0.0f32; 1500];
        assert_eq!(get_candidates(&mut cand_buf), Some(0));
        let mut gain_buf = vec![0u32; 500];
        assert_eq!(get_gains(&mut gain_buf), Some(0));
        let mut last_target = [0.0f32; 4];
        let mut last_drone = [0.0f32; 3];
        assert!(
            !get_last_target(&mut last_target, &mut last_drone),
            "nothing was emitted, so the last-target accessor must stay invalid"
        );

        assert_eq!(compute_target(&odom, &[], 0, &mut target), -1);
        {
            let guard = PLANNER_STATE.lock().unwrap();
            let state = guard.as_ref().expect("planner initialized");
            assert_eq!(
                state.mode,
                Mode::Local,
                "a logged skip must never move the mode machine"
            );
            assert_eq!(
                state.low_gain_streak, 0,
                "a logged skip is NOT a low-gain cycle — the streak must not \
                 advance toward the GLOBAL gate"
            );
        }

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
        let frontiers = FrontierSet::new(
            config.cluster_min,
            config.cluster_split_xy,
            config.flight_band,
            config.gain_band,
        );
        let decay_nanos = (config.pheromone_decay_sec as f64 * 1.0e9) as u64;
        PlannerState {
            grid,
            graph,
            config,
            rng: Pcg32::new(0xA37_4E2),
            mode: Mode::Local,
            low_gain_streak: 0,
            global_path: None,
            global_cluster: None,
            global_goal: None,
            frontiers,
            reselect: None,
            route_skip: HashSet::new(),
            done_logged_counts: None,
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

    fn carve_column_cluster(state: &mut PlannerState, cx: f32, cy: f32, top_z: f32) -> u64 {
        let before: Vec<u64> = state.frontiers.clusters().iter().map(|c| c.id).collect();
        let below_floor = state.grid.origin().2 - 0.6;
        let cloud = [cx, cy, below_floor];
        let dirty = state.grid.insert_cloud(&cloud, &[cx, cy, top_z]);
        assert!(dirty.is_some(), "column carve must produce a dirty box");
        state.frontiers.integrate(&state.grid, dirty);
        let new_ids: Vec<u64> = state
            .frontiers
            .clusters()
            .iter()
            .map(|c| c.id)
            .filter(|id| !before.contains(id))
            .collect();
        assert_eq!(
            new_ids.len(),
            1,
            "column carve must mint exactly one cluster, got {new_ids:?}"
        );
        new_ids[0]
    }

    fn occlude_column_cell(state: &mut PlannerState, cx: f32, cy: f32, top_z: f32, occlude_z: f32) {
        let cloud = [cx, cy, occlude_z];
        let dirty = state.grid.insert_cloud(&cloud, &[cx, cy, top_z]);
        assert!(dirty.is_some(), "occlusion ray must produce a dirty box");
        state.frontiers.integrate(&state.grid, dirty);
    }

    fn approach_of(state: &PlannerState, id: u64) -> [f32; 3] {
        state
            .frontiers
            .clusters()
            .iter()
            .find(|c| c.id == id)
            .expect("cluster must be live")
            .approach
    }

    fn visits_of(state: &PlannerState, id: u64) -> u8 {
        state
            .frontiers
            .clusters()
            .iter()
            .find(|c| c.id == id)
            .expect("cluster must be live")
            .visits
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
            let target =
                state.update_and_select_target([0.0, 0.0, 0.0], Some([1.0, 0.0, 0.0]), 100);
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
            arrival_radius: 0.25,
            cluster_min: 10,
            ..PlannerConfig::default()
        });
        mark_free(&mut state, [0.0, 0.0, 0.0]);
        mark_free(&mut state, [5.0, 0.0, 0.0]);
        let a = state
            .graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &state.grid)
            .expect("A must be insertable");
        let b = state
            .graph
            .insert_node_if_needed([5.0, 0.0, 0.0], &state.grid)
            .expect("B must be insertable");
        let cluster = carve_column_cluster(&mut state, 5.0, 0.0, 1.5);
        let approach = approach_of(&state, cluster);
        let d_b = ((approach[0] - 5.0).powi(2) + approach[1].powi(2) + approach[2].powi(2)).sqrt();
        assert!(d_b < 1.0, "approach must sit near B (got {approach:?})");

        for i in 0..3 {
            let _ = state.update_and_select_target([0.0, 0.0, 0.0], Some([0.5, 0.5, 0.0]), 10);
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
        assert_eq!(
            state.global_cluster,
            Some(cluster),
            "GLOBAL must target the live cluster (ports global_target == Some(b))"
        );
        assert_eq!(
            state.global_goal,
            Some(approach),
            "global_goal must be the cluster's approach point"
        );

        let target = state.update_and_select_target([0.0, 0.0, 0.0], Some([0.5, 0.5, 0.0]), 10);
        let head = state
            .global_path
            .as_ref()
            .expect("GLOBAL must cache a path")
            .front()
            .copied()
            .expect("cached path must be non-empty");
        assert_eq!(head, b, "the path (A→B, A popped underfoot) heads at B");
        let head_pos = state.graph.position(head).unwrap();
        assert!((target[0] - head_pos.x).abs() < 1e-4);
        assert!((target[1] - head_pos.y).abs() < 1e-4);
        assert!((target[2] - head_pos.z).abs() < 1e-4);
        let expected_yaw = (head_pos.y - 0.0_f32).atan2(head_pos.x - 0.0_f32);
        assert!(
            (target[3] - expected_yaw).abs() < 1e-4,
            "yaw must face next waypoint in GLOBAL"
        );
        let _ = a;

        let drone = [4.8_f32, 0.0, 0.0];
        let target = state.update_and_select_target(drone, Some([0.5, 0.5, 0.0]), 10);
        assert_eq!(
            state.mode,
            Mode::Global,
            "final hop is still GLOBAL — deque exhaustion is not arrival"
        );
        assert!(
            state.global_path.as_ref().is_some_and(|p| p.is_empty()),
            "final-hop phase keeps global_path Some(empty)"
        );
        assert!((target[0] - approach[0]).abs() < 1e-4);
        assert!((target[1] - approach[1]).abs() < 1e-4);
        assert!((target[2] - approach[2]).abs() < 1e-4);
        let expected_yaw = (approach[1] - drone[1]).atan2(approach[0] - drone[0]);
        assert!(
            (target[3] - expected_yaw).abs() < 1e-4,
            "final-hop yaw must face the approach point"
        );
    }

    #[test]
    fn test_high_gain_resets_streak_in_both_modes() {
        let mut state = make_state(PlannerConfig::default());
        state.low_gain_streak = 2;
        let _ = state.update_and_select_target([0.0, 0.0, 0.0], Some([1.0, 0.0, 0.0]), 100);
        assert_eq!(state.low_gain_streak, 0);
        assert_eq!(state.mode, Mode::Local);

        let mut state = make_state(PlannerConfig {
            node_spacing: 4.0,
            edge_max_length: 7.0,
            arrival_radius: 0.5,
            cluster_min: 10,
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
        let cluster = carve_column_cluster(&mut state, 5.0, 0.0, 1.5);
        state.mode = Mode::Global;
        state.global_path = Some(VecDeque::from([a, b]));
        state.global_cluster = Some(cluster);
        state.global_goal = Some(approach_of(&state, cluster));
        state.low_gain_streak = 2;

        let _ = state.update_and_select_target([-1.5, 0.0, 0.0], Some([99.0, 99.0, 99.0]), 100);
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
            cluster_min: 10,
            ..PlannerConfig::default()
        });
        mark_free(&mut state, [0.0, 0.0, 0.0]);
        mark_free(&mut state, [5.0, 0.0, 0.0]);
        let _a = state
            .graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &state.grid)
            .unwrap();
        let b = state
            .graph
            .insert_node_if_needed([5.0, 0.0, 0.0], &state.grid)
            .unwrap();
        let cluster = carve_column_cluster(&mut state, 5.0, 0.0, 1.5);
        let approach = approach_of(&state, cluster);
        assert_eq!(visits_of(&state, cluster), 0, "visits start at 0");

        state.mode = Mode::Global;
        state.global_path = Some(VecDeque::new());
        state.global_cluster = Some(cluster);
        state.global_goal = Some(approach);
        state.reselect = Some((cluster, 1));
        state.low_gain_streak = 3;

        let _ = state.update_and_select_target(approach, Some([99.0, 99.0, 99.0]), 0);
        assert_eq!(state.mode, Mode::Local, "arrival must flip GLOBAL → LOCAL");
        assert!(
            state.global_path.is_none(),
            "cached path must be cleared on GLOBAL → LOCAL"
        );
        assert!(state.global_cluster.is_none(), "cluster cleared on arrival");
        assert!(state.global_goal.is_none(), "goal cleared on arrival");
        assert_eq!(state.low_gain_streak, 0, "arrival zeroes the streak");
        assert_eq!(
            visits_of(&state, cluster),
            1,
            "arrival must increment visits by exactly 1 (and the cluster \
             stays live — arrival is not dissolution)"
        );
        assert_eq!(
            state.reselect, None,
            "arrival must clear the backstop counter"
        );

        for _ in 0..3 {
            let _ = state.update_and_select_target(approach, Some([5.5, 0.5, 0.0]), 10);
        }
        assert_eq!(
            state.mode,
            Mode::Global,
            "sustained low gain must re-enter GLOBAL"
        );
        assert_eq!(
            state.global_cluster,
            Some(cluster),
            "the still-live, still-unretired cluster is re-selected fresh"
        );
        assert_eq!(state.global_goal, Some(approach), "goal rebuilt fresh");
        let new_path: Vec<NodeId> = state
            .global_path
            .as_ref()
            .expect("new GLOBAL must cache a path")
            .iter()
            .copied()
            .collect();
        assert_eq!(
            new_path,
            vec![b],
            "the fresh path starts from the drone's CURRENT nearest node \
             (B) — not a leftover fragment of the prior episode"
        );
        assert_eq!(
            visits_of(&state, cluster),
            1,
            "re-entry/route selection must NOT increment visits (arrival-only)"
        );
    }

    #[test]
    fn test_global_path_invalidation_reroutes() {
        let mut state = make_state(PlannerConfig {
            node_spacing: 4.0,
            edge_max_length: 6.0,
            arrival_radius: 0.25,
            cluster_min: 5,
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

        let x = carve_column_cluster(&mut state, 10.0, 1.0, -1.0);
        let w = carve_column_cluster(&mut state, 5.0, 1.0, 1.5);

        state.mode = Mode::Global;
        state.global_path = Some(VecDeque::from([a, b, c]));
        state.global_cluster = Some(x);
        state.global_goal = Some(approach_of(&state, x));

        let (ix, iy, iz) = state.grid.world_to_grid(7.5, 0.0, 0.0).unwrap();
        state.grid.set_voxel(ix, iy, iz, OCCUPIED);
        assert!(!state.grid.line_of_sight([5.0, 0.0, 0.0], [10.0, 0.0, 0.0]));
        assert!(state.grid.line_of_sight([0.0, 0.0, 0.0], [5.0, 0.0, 0.0]));

        let _ = state.update_and_select_target([0.0, 0.0, 0.0], Some([99.0, 99.0, 99.0]), 0);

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
        let has_blocked = new_path.windows(2).any(|win| win[0] == b && win[1] == c);
        assert!(
            !has_blocked,
            "re-routed path must not contain the blocked B→C edge: {:?}",
            new_path
        );
        assert_eq!(
            state.global_cluster,
            Some(w),
            "re-route must re-rank live unretired clusters by cells/cost"
        );
        assert_eq!(
            state.global_goal,
            Some(approach_of(&state, w)),
            "goal must follow the re-selected cluster"
        );
        assert!(
            state.frontiers.is_alive(x),
            "the abandoned cluster X stays live — re-routing never dissolves"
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
        state.global_cluster = None;
        state.global_goal = None;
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
        assert_eq!(&frontier_buf[..3], &[0, 0, 0]);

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
    fn test_unroutable_stays_local_with_warning_and_retries() {
        let mut state = make_state(PlannerConfig {
            gain_threshold: 50,
            hysteresis_k: 3,
            cluster_min: 10,
            ..PlannerConfig::default()
        });
        let cluster = carve_column_cluster(&mut state, 5.0, 0.0, 1.5);
        assert!(state.frontiers.is_alive(cluster));
        assert_eq!(state.graph.len(), 0);

        for i in 0..6 {
            let target = state.update_and_select_target([0.0, 0.0, 0.0], Some([2.0, 3.0, 0.0]), 10);
            assert!((target[0] - 2.0).abs() < 1e-6);
            assert!((target[1] - 3.0).abs() < 1e-6);
            assert!((target[2] - 0.0).abs() < 1e-6);
            assert_eq!(
                state.mode,
                Mode::Local,
                "iteration {i}: Unroutable — mode must stay LOCAL"
            );
            assert!(state.global_path.is_none());
            assert!(state.global_cluster.is_none());
            assert!(state.global_goal.is_none());
        }
        assert!(state.low_gain_streak >= 6);
    }

    #[test]
    fn test_global_routes_to_persisted_out_of_window_cluster() {
        let mut state = make_state(PlannerConfig {
            gain_threshold: 50,
            hysteresis_k: 3,
            node_spacing: 4.0,
            edge_max_length: 7.0,
            arrival_radius: 0.1,
            cluster_min: 10,
            ..PlannerConfig::default()
        });
        mark_free(&mut state, [0.0, 0.0, 0.0]);
        mark_free(&mut state, [5.0, 0.0, 0.0]);
        let _a = state
            .graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &state.grid)
            .unwrap();
        let b = state
            .graph
            .insert_node_if_needed([5.0, 0.0, 0.0], &state.grid)
            .unwrap();
        let cluster = carve_column_cluster(&mut state, 5.0, 0.0, 1.5);
        let approach = approach_of(&state, cluster);

        state.grid.recenter(45.0, 0.0, 0.0);
        let approach_gv = [
            (approach[0] / 0.2).floor() as i32,
            (approach[1] / 0.2).floor() as i32,
            (approach[2] / 0.2).floor() as i32,
        ];
        assert_eq!(
            state.grid.get_voxel_world(approach_gv),
            None,
            "precondition: the approach must now lie OUTSIDE the window"
        );
        assert!(
            state.frontiers.is_alive(cluster),
            "the cluster must persist across the recenter (EX8 U12)"
        );

        let mut drone = [45.0_f32, 0.0, 0.0];
        for _ in 0..3 {
            let _ = state.update_and_select_target(drone, Some([44.0, 0.0, 0.0]), 10);
        }
        assert_eq!(state.mode, Mode::Global, "gate must fire");
        assert_eq!(
            state.global_cluster,
            Some(cluster),
            "routing must return Route with the out-of-window cluster"
        );
        assert_eq!(
            state.global_goal,
            Some(approach),
            "global_goal must be the (out-of-window) approach point"
        );
        assert_eq!(
            state.global_path.as_ref().unwrap().back().copied(),
            Some(b),
            "the node path must end at the cluster's anchor (B)"
        );

        let mut last_global_emission = [0.0_f32; 4];
        for _ in 0..10 {
            if state.mode != Mode::Global {
                break;
            }
            let emitted = state.update_and_select_target(drone, Some([44.0, 0.0, 0.0]), 10);
            if state.mode == Mode::Global {
                last_global_emission = emitted;
            }
            drone = [emitted[0], emitted[1], emitted[2]];
        }
        assert_eq!(state.mode, Mode::Local, "the walk must end in arrival");
        assert!(
            (last_global_emission[0] - approach[0]).abs() < 1e-4
                && (last_global_emission[1] - approach[1]).abs() < 1e-4
                && (last_global_emission[2] - approach[2]).abs() < 1e-4,
            "successive GLOBAL emissions must terminate at the approach \
             point (last was {last_global_emission:?}, approach {approach:?})"
        );
    }

    #[test]
    fn test_enroute_dissolution_reroutes_without_burning_visits() {
        let mut state = make_state(PlannerConfig {
            gain_threshold: 50,
            hysteresis_k: 3,
            node_spacing: 4.0,
            edge_max_length: 7.0,
            arrival_radius: 0.5,
            cluster_min: 12,
            ..PlannerConfig::default()
        });
        mark_free(&mut state, [0.0, 0.0, 0.0]);
        mark_free(&mut state, [5.0, 0.0, 0.0]);
        let _a = state
            .graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &state.grid)
            .unwrap();
        let _b = state
            .graph
            .insert_node_if_needed([5.0, 0.0, 0.0], &state.grid)
            .unwrap();
        let x = carve_column_cluster(&mut state, 5.0, 0.0, 1.5);
        let y = carve_column_cluster(&mut state, -7.0, 0.0, 1.5);

        for _ in 0..3 {
            let _ = state.update_and_select_target([0.0, 0.0, 0.0], Some([0.5, 0.5, 0.0]), 10);
        }
        assert_eq!(state.mode, Mode::Global);
        assert_eq!(
            state.global_cluster,
            Some(x),
            "the better-scoring cluster X must be the initial target"
        );
        assert_eq!(visits_of(&state, x), 0, "no visit before any arrival");

        occlude_column_cell(&mut state, 5.0, 0.0, 1.5, -0.2);
        assert!(!state.frontiers.is_alive(x), "X's id must die");
        assert!(state.frontiers.is_alive(y), "Y must be untouched");

        let _ = state.update_and_select_target([2.0, 0.0, 0.0], Some([2.5, 0.5, 0.0]), 10);
        assert_eq!(state.mode, Mode::Global, "re-route must keep GLOBAL");
        assert_eq!(
            state.global_cluster,
            Some(y),
            "the next cycle must re-route to the surviving cluster Y"
        );
        assert_eq!(
            state.global_goal,
            Some(approach_of(&state, y)),
            "goal must follow the re-selected cluster"
        );
        assert_eq!(
            visits_of(&state, y),
            0,
            "dissolution/re-route must never burn a visit"
        );
    }

    #[test]
    fn test_no_clusters_at_gate_enters_done() {
        let mut state = make_state(PlannerConfig {
            gain_threshold: 50,
            hysteresis_k: 3,
            node_spacing: 4.0,
            edge_max_length: 7.0,
            ..PlannerConfig::default()
        });
        let seeded_yaw = 1.9_f32;
        state.last_target = [0.0, 0.0, 0.0, seeded_yaw];
        mark_free(&mut state, [0.0, 0.0, 0.0]);
        mark_free(&mut state, [5.0, 0.0, 0.0]);
        let _ = state
            .graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &state.grid);
        let _ = state
            .graph
            .insert_node_if_needed([5.0, 0.0, 0.0], &state.grid);
        assert!(!state.graph.is_empty(), "graph is deliberately non-empty");
        assert!(state.frontiers.clusters().is_empty());

        for i in 1..=6_u32 {
            let target = state.update_and_select_target([0.0, 0.0, 0.0], Some([2.0, 3.0, 0.0]), 10);
            match i {
                1 | 2 => {
                    assert!((target[0] - 2.0).abs() < 1e-6, "cycle {i}");
                    assert!((target[1] - 3.0).abs() < 1e-6, "cycle {i}");
                    assert_eq!(state.mode, Mode::Local, "cycle {i}: pre-gate");
                    assert_eq!(state.low_gain_streak, i, "cycle {i}: streak arms");
                }
                3 => {
                    assert_eq!(
                        state.mode,
                        Mode::Done,
                        "cycle 3: the gate's NoClusters arm must enter Done"
                    );
                    assert_eq!(
                        target,
                        [0.0, 0.0, 0.0, seeded_yaw],
                        "cycle 3: the ENTRY cycle must emit the Done hover \
                         [drone pos, held yaw], not the candidate"
                    );
                    assert_eq!(
                        state.low_gain_streak, 0,
                        "cycle 3: Done entry zeroes the streak (SA-EX10.2)"
                    );
                }
                _ => {
                    assert_eq!(state.mode, Mode::Done, "cycle {i}: Done persists");
                    assert_eq!(
                        target,
                        [0.0, 0.0, 0.0, seeded_yaw],
                        "cycle {i}: hover re-emitted; the present Some \
                         candidate must never be emitted while Done"
                    );
                    assert_eq!(
                        state.low_gain_streak,
                        i - 3,
                        "cycle {i}: step-1 maintenance stays alive in Done"
                    );
                }
            }
            assert!(state.global_path.is_none());
            assert!(state.global_cluster.is_none());
            assert!(state.global_goal.is_none());
        }
        assert_eq!(
            live_retired_counts(&state.frontiers, state.config.max_cluster_visits),
            (0, 0),
            "empty store: counts read (0, 0) — the acceptance shape, \
             retired == 0"
        );
    }

    #[test]
    fn test_route_outcome_no_clusters_vs_unroutable_typed_separation() {
        let no_skip: HashSet<u64> = HashSet::new();

        let mut state = make_state(PlannerConfig {
            cluster_min: 10,
            ..PlannerConfig::default()
        });
        mark_free(&mut state, [0.0, 0.0, 0.0]);
        let _ = state
            .graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &state.grid);
        assert_eq!(
            try_route_to_cluster(
                [0.0, 0.0, 0.0],
                &state.frontiers,
                &state.graph,
                &state.grid,
                state.config.max_cluster_visits,
                &no_skip,
            ),
            RouteOutcome::NoClusters,
            "(a) empty store must be NoClusters even with a good graph"
        );

        let mut state = make_state(PlannerConfig {
            cluster_min: 10,
            ..PlannerConfig::default()
        });
        let id = carve_column_cluster(&mut state, 5.0, 0.0, 1.5);
        assert_eq!(state.graph.len(), 0);
        assert_eq!(
            try_route_to_cluster(
                [0.0, 0.0, 0.0],
                &state.frontiers,
                &state.graph,
                &state.grid,
                state.config.max_cluster_visits,
                &no_skip,
            ),
            RouteOutcome::Unroutable,
            "(b) a disconnected/empty graph must be Unroutable, never NoClusters"
        );

        mark_free(&mut state, [0.0, 0.0, 0.0]);
        mark_free(&mut state, [5.0, 0.0, 0.0]);
        let _ = state
            .graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &state.grid);
        let _ = state
            .graph
            .insert_node_if_needed([5.0, 0.0, 0.0], &state.grid);
        for _ in 0..state.config.max_cluster_visits {
            assert!(state.frontiers.record_arrival(id));
        }
        assert_eq!(
            try_route_to_cluster(
                [0.0, 0.0, 0.0],
                &state.frontiers,
                &state.graph,
                &state.grid,
                state.config.max_cluster_visits,
                &no_skip,
            ),
            RouteOutcome::NoClusters,
            "(c) an all-retired store must read NoClusters (amended §7(b))"
        );

        let mut state = make_state(PlannerConfig {
            cluster_min: 10,
            ..PlannerConfig::default()
        });
        let id = carve_column_cluster(&mut state, 5.0, 0.0, 1.5);
        mark_free(&mut state, [0.0, 0.0, 0.0]);
        let _ = state
            .graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &state.grid);
        let skip: HashSet<u64> = [id].into_iter().collect();
        assert_eq!(
            try_route_to_cluster(
                [0.0, 0.0, 0.0],
                &state.frontiers,
                &state.graph,
                &state.grid,
                state.config.max_cluster_visits,
                &skip,
            ),
            RouteOutcome::Unroutable,
            "(d) skip exhaustion must be Unroutable, never NoClusters \
             (→ never Done)"
        );
    }

    #[test]
    fn test_cluster_ranking_score_monotone_and_smaller_id_tie_break() {
        let build = |bar1: (usize, usize), bar2: (usize, usize), node_x: f32| {
            let mut grid = VoxelGrid::new(40, 16, 8, 0.25);
            let mut set = FrontierSet::new(1, 1.0e9, None, None);
            for x in bar1.0..=bar1.1 {
                grid.set_voxel(x, 4, 1, FREE);
            }
            for x in bar2.0..=bar2.1 {
                grid.set_voxel(x, 4, 1, FREE);
            }
            set.integrate(&grid, Some(([0, 0, 0], [39, 15, 7])));
            assert_eq!(set.clusters().len(), 2, "fixture must mint two bars");
            let left = set.clusters()[0].id;
            let right = set.clusters()[1].id;
            assert!(
                set.clusters()[0].approach[0] < set.clusters()[1].approach[0],
                "mint order must be left-to-right"
            );
            let node_pos = [node_x, 1.125, 0.375];
            let (ix, iy, iz) = grid
                .world_to_grid(node_pos[0], node_pos[1], node_pos[2])
                .unwrap();
            grid.set_voxel(ix, iy, iz, FREE);
            let mut graph = TopologicalGraph::new(5.0, 15.0);
            graph
                .insert_node_if_needed(node_pos, &grid)
                .expect("node must insert");
            (grid, set, graph, node_pos, left, right)
        };
        let no_skip: HashSet<u64> = HashSet::new();
        let route =
            |grid: &VoxelGrid, set: &FrontierSet, graph: &TopologicalGraph, drone: [f32; 3]| {
                try_route_to_cluster(drone, set, graph, grid, 3, &no_skip)
            };
        let routed_cluster = |outcome: RouteOutcome| match outcome {
            RouteOutcome::Route { cluster, .. } => cluster,
            other => panic!("expected Route, got {other:?}"),
        };

        let (grid, set, graph, node_pos, left, _right) = build((2, 6), (12, 14), 2.25);
        assert_eq!(
            routed_cluster(route(&grid, &set, &graph, node_pos)),
            left,
            "(i) at exactly equal cost the bigger cluster must win"
        );

        let (grid, set, graph, node_pos, _left, right) = build((2, 4), (12, 14), 2.75);
        assert_eq!(
            routed_cluster(route(&grid, &set, &graph, node_pos)),
            right,
            "(ii) at equal cells the cheaper cluster must win"
        );

        let (grid, set, graph, node_pos, left, _right) = build((2, 4), (12, 14), 2.125);
        assert_eq!(
            routed_cluster(route(&grid, &set, &graph, node_pos)),
            left,
            "(iii) exactly equal scores must break to the smaller id"
        );

        let (grid_a, set_a, graph_a, node_pos, _, _) = build((2, 6), (12, 14), 2.25);
        let (grid_b, set_b, graph_b, _, _, _) = build((2, 6), (12, 14), 2.25);
        assert_eq!(
            route(&grid_a, &set_a, &graph_a, node_pos),
            route(&grid_b, &set_b, &graph_b, node_pos),
            "(iv) identical histories must produce identical outcomes"
        );
    }

    #[test]
    fn test_anchor_prefers_los_node_with_nearest_fallback() {
        let mut grid = VoxelGrid::new(80, 80, 10, 0.2);
        let p = [5.0_f32, 1.0, 1.0];
        let n1_pos = [5.0_f32, 5.0, 1.0];
        let n2_pos = [11.0_f32, 1.0, 1.0];
        let (ix, iy, iz) = grid.world_to_grid(n1_pos[0], n1_pos[1], n1_pos[2]).unwrap();
        grid.set_voxel(ix, iy, iz, FREE);
        let (ix, iy, iz) = grid.world_to_grid(n2_pos[0], n2_pos[1], n2_pos[2]).unwrap();
        grid.set_voxel(ix, iy, iz, FREE);
        let mut graph = TopologicalGraph::new(5.0, 15.0);
        let n1 = graph.insert_node_if_needed(n1_pos, &grid).unwrap();
        let n2 = graph.insert_node_if_needed(n2_pos, &grid).unwrap();

        let (ix, iy, iz) = grid.world_to_grid(5.0, 3.0, 1.0).unwrap();
        grid.set_voxel(ix, iy, iz, OCCUPIED);
        assert!(!grid.line_of_sight(n1_pos, p), "N1's LOS must be blocked");
        assert!(grid.line_of_sight(n2_pos, p));

        assert_eq!(
            anchor_for(p, &graph, &grid),
            Some(n2),
            "LOS-preferred (6 m, clear) must beat nearer-without-LOS (4 m); \
             UNKNOWN along the segment must not disqualify"
        );

        let (ix, iy, iz) = grid.world_to_grid(8.0, 1.0, 1.0).unwrap();
        grid.set_voxel(ix, iy, iz, OCCUPIED);
        assert!(!grid.line_of_sight(n2_pos, p));
        assert_eq!(
            anchor_for(p, &graph, &grid),
            Some(n1),
            "with all LOS blocked the anchor must fall back to the nearest node"
        );
    }

    #[test]
    fn test_visits_increment_on_arrival_only() {
        let mut state = make_state(PlannerConfig {
            gain_threshold: 50,
            hysteresis_k: 3,
            node_spacing: 4.0,
            edge_max_length: 7.0,
            arrival_radius: 0.3,
            cluster_min: 10,
            ..PlannerConfig::default()
        });
        mark_free(&mut state, [0.0, 0.0, 0.0]);
        mark_free(&mut state, [5.0, 0.0, 0.0]);
        let _a = state
            .graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &state.grid)
            .unwrap();
        let _b = state
            .graph
            .insert_node_if_needed([5.0, 0.0, 0.0], &state.grid)
            .unwrap();
        let x = carve_column_cluster(&mut state, 5.0, 0.0, 1.5);

        for _ in 0..3 {
            let _ = state.update_and_select_target([0.0, 0.0, 0.0], Some([0.5, 0.5, 0.0]), 10);
            assert_eq!(visits_of(&state, x), 0, "arming must not record visits");
        }
        assert_eq!(state.mode, Mode::Global);
        let mut drone = [0.0_f32, 0.0, 0.0];
        for _ in 0..10 {
            if state.mode != Mode::Global {
                break;
            }
            assert_eq!(visits_of(&state, x), 0, "en-route cycles must not record");
            let emitted = state.update_and_select_target(drone, Some([0.5, 0.5, 0.0]), 10);
            drone = [emitted[0], emitted[1], emitted[2]];
        }
        assert_eq!(state.mode, Mode::Local, "episode 1 must end in arrival");
        assert_eq!(
            visits_of(&state, x),
            1,
            "arrival must record exactly one visit"
        );

        for _ in 0..3 {
            let _ = state.update_and_select_target(drone, Some([0.5, 0.5, 0.0]), 10);
        }
        assert_eq!(state.mode, Mode::Global);
        assert_eq!(state.global_cluster, Some(x), "X re-selected at visits 1");
        occlude_column_cell(&mut state, 5.0, 0.0, 1.5, 0.8);
        assert!(!state.frontiers.is_alive(x), "X must dissolve");
        let successor = state
            .frontiers
            .clusters()
            .iter()
            .map(|c| c.id)
            .find(|&id| id != x)
            .expect("a re-minted successor must exist");
        assert_eq!(
            visits_of(&state, successor),
            0,
            "dissolution must NOT carry visits onto the re-minted successor"
        );
        let _ = state.update_and_select_target([0.0, 0.0, 0.0], Some([0.5, 0.5, 0.0]), 10);
        assert_eq!(state.mode, Mode::Global);
        assert_eq!(state.global_cluster, Some(successor));
        assert_eq!(
            visits_of(&state, successor),
            0,
            "re-route selection must never mutate visits"
        );
    }

    #[test]
    fn test_cluster_retires_at_max_visits_and_leaves_ranking() {
        let mut state = make_state(PlannerConfig {
            node_spacing: 4.0,
            edge_max_length: 7.0,
            cluster_min: 5,
            ..PlannerConfig::default()
        });
        mark_free(&mut state, [0.0, 0.0, 0.0]);
        mark_free(&mut state, [5.0, 0.0, 0.0]);
        let _a = state
            .graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &state.grid)
            .unwrap();
        let _b = state
            .graph
            .insert_node_if_needed([5.0, 0.0, 0.0], &state.grid)
            .unwrap();
        let x = carve_column_cluster(&mut state, 5.0, 0.0, 1.5);
        let y = carve_column_cluster(&mut state, -5.0, 0.0, -1.0);
        let no_skip: HashSet<u64> = HashSet::new();

        let outcome = try_route_to_cluster(
            [0.0, 0.0, 0.0],
            &state.frontiers,
            &state.graph,
            &state.grid,
            state.config.max_cluster_visits,
            &no_skip,
        );
        assert!(
            matches!(outcome, RouteOutcome::Route { cluster, .. } if cluster == x),
            "precondition: X must out-rank Y while unretired"
        );

        for _ in 0..state.config.max_cluster_visits {
            assert!(state.frontiers.record_arrival(x));
        }
        let outcome = try_route_to_cluster(
            [0.0, 0.0, 0.0],
            &state.frontiers,
            &state.graph,
            &state.grid,
            state.config.max_cluster_visits,
            &no_skip,
        );
        assert!(
            matches!(outcome, RouteOutcome::Route { cluster, .. } if cluster == y),
            "the retired cluster must leave the ranking — the worse-scoring \
             live cluster wins"
        );
        assert!(
            state.frontiers.is_alive(x),
            "retirement ≠ death: is_alive must stay true (the cluster is \
             still frontier and still flags its anchor)"
        );

        occlude_column_cell(&mut state, -5.0, 0.0, -1.0, -1.6);
        assert!(!state.frontiers.is_alive(y));
        assert!(state.frontiers.is_alive(x), "X must still be in the store");
        assert_eq!(
            try_route_to_cluster(
                [0.0, 0.0, 0.0],
                &state.frontiers,
                &state.graph,
                &state.grid,
                state.config.max_cluster_visits,
                &no_skip,
            ),
            RouteOutcome::NoClusters,
            "only-retired-remaining must read NoClusters (no live \
             UNRETIRED clusters remain)"
        );
    }

    #[test]
    fn test_reselection_backstop_caps_skips_and_resets_on_remint() {
        let mut state = make_state(PlannerConfig {
            gain_threshold: 50,
            hysteresis_k: 3,
            node_spacing: 4.0,
            edge_max_length: 7.0,
            arrival_radius: 0.25,
            cluster_min: 5,
            ..PlannerConfig::default()
        });
        mark_free(&mut state, [0.0, 0.0, 0.0]);
        mark_free(&mut state, [5.0, 0.0, 0.0]);
        let _a = state
            .graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &state.grid)
            .unwrap();
        let _b = state
            .graph
            .insert_node_if_needed([5.0, 0.0, 0.0], &state.grid)
            .unwrap();
        let x = carve_column_cluster(&mut state, 5.0, 1.0, 1.5);
        let y = carve_column_cluster(&mut state, -5.0, 0.0, -1.0);
        for ix in 84..=101 {
            for iz in 8..=10 {
                state.grid.set_voxel(ix, 77, iz, OCCUPIED);
            }
        }

        for _ in 0..3 {
            let _ = state.update_and_select_target([0.0, 0.0, 0.0], Some([0.5, 0.5, 0.0]), 10);
        }
        assert_eq!(state.mode, Mode::Global);
        assert_eq!(state.global_cluster, Some(x), "X wins the first ranking");
        assert_eq!(state.reselect, Some((x, 1)));

        let _ = state.update_and_select_target([0.0, 0.0, 0.0], Some([0.5, 0.5, 0.0]), 10);
        assert_eq!(state.global_cluster, Some(x));
        assert_eq!(state.reselect, Some((x, 2)));
        assert!(!state.route_skip.contains(&x), "not yet capped");

        let _ = state.update_and_select_target([0.0, 0.0, 0.0], Some([0.5, 0.5, 0.0]), 10);
        assert!(
            state.route_skip.contains(&x),
            "capped id must enter route_skip"
        );
        assert_eq!(
            state.global_cluster,
            Some(y),
            "ranking must fall to the next live cluster"
        );
        assert_eq!(state.mode, Mode::Global);
        assert_eq!(state.reselect, Some((y, 1)));

        occlude_column_cell(&mut state, 5.0, 1.0, 1.5, 0.8);
        assert!(!state.frontiers.is_alive(x), "old X id must die");
        let x2 = state
            .frontiers
            .clusters()
            .iter()
            .map(|c| c.id)
            .find(|&id| id != y)
            .expect("re-minted successor must exist");
        assert!(x2 > x, "re-mint must be a NEW monotonic id");

        let outcome = state.select_route([0.0, 0.0, 0.0]);
        assert!(
            !state.route_skip.contains(&x),
            "the skip set must drop the dead id at the next routing call"
        );
        assert!(
            matches!(outcome, RouteOutcome::Route { cluster, .. } if cluster == x2),
            "the re-minted id must be selectable (fresh identity)"
        );
        assert_eq!(
            state.reselect,
            Some((x2, 1)),
            "the re-minted id must start with a fresh counter"
        );
    }

    #[test]
    fn test_planner_config_cluster_defaults_are_single_source() {
        let _g = test_guard();

        let config = PlannerConfig::default();
        assert_eq!(config.cluster_min, 25, "cluster_min default drifted");
        assert_eq!(
            config.cluster_split_xy, 3.0,
            "cluster_split_xy default drifted"
        );
        assert_eq!(
            config.max_cluster_visits, 3,
            "max_cluster_visits default drifted"
        );

        shutdown();
        assert_eq!(init_with_band(0, 0.5, 30.0, 1, 0.5, 3.5, 0.0), 0);
        {
            let mut guard = PLANNER_STATE.lock().unwrap();
            let state = guard.as_mut().expect("init just succeeded");
            for iy in 0..=5_usize {
                for ix in 0..=5_usize {
                    state.grid.set_voxel(ix, iy, 41, FREE);
                    state.grid.set_voxel(ix, iy, 42, FREE);
                }
            }
            state
                .frontiers
                .integrate(&state.grid, Some(([-50, -50, 16], [-45, -45, 17])));
            let member = |gv: [i32; 3]| {
                state
                    .frontiers
                    .clusters()
                    .iter()
                    .any(|c| c.cells.contains(&gv))
            };
            assert!(
                member([-50, -50, 16]),
                "a bottom-layer cell (z 3.3, in-gain evidence at 3.1) must \
                 be frontier — the flight/gain bands did not reach the store"
            );
            let interior_top_leak = state.frontiers.clusters().iter().any(|c| {
                c.cells
                    .iter()
                    .any(|&gv| gv[2] == 17 && gv[0] <= -46 && gv[1] <= -46)
            });
            assert!(
                !interior_top_leak,
                "an interior top-layer cell (only UNKNOWN neighbor at 3.7, \
                 above the DERIVED gain band 3.5) minted as frontier — the \
                 gain band in the store diverges from the config band"
            );
        }

        shutdown();
        assert_eq!(init_with_band(0, 0.5, 30.0, 1, 0.5, 2.5, 1.0), 0);
        {
            let mut guard = PLANNER_STATE.lock().unwrap();
            let state = guard.as_mut().expect("init just succeeded");
            for iy in 10..=14_usize {
                for ix in 10..=14_usize {
                    state.grid.set_voxel(ix, iy, 39, FREE);
                }
            }
            for iy in 30..=34_usize {
                for ix in 30..=34_usize {
                    state.grid.set_voxel(ix, iy, 35, FREE);
                }
            }
            for iy in 60..=64_usize {
                for ix in 60..=64_usize {
                    if (ix, iy) != (64, 64) {
                        state.grid.set_voxel(ix, iy, 35, FREE);
                    }
                }
            }
            state
                .frontiers
                .integrate(&state.grid, Some(([-50, -50, 5], [30, 30, 20])));
            assert_eq!(
                state.frontiers.clusters().len(),
                1,
                "exactly the in-flight 25-cell slab must mint (the \
                 above-flight slab is flight-gated; the 24-cell slab is \
                 under cluster_min)"
            );
            assert!(
                state.frontiers.clusters()[0]
                    .cells
                    .contains(&[-20, -20, 10]),
                "the minted cluster must be the in-flight control slab"
            );
            state.grid.set_voxel(64, 64, 35, FREE);
            state
                .frontiers
                .integrate(&state.grid, Some(([10, 10, 10], [16, 16, 10])));
            assert_eq!(
                state.frontiers.clusters().len(),
                2,
                "at exactly 25 cells the slab must mint — cluster_min 25 \
                 is threaded from the config (inclusive ≥)"
            );
        }
        shutdown();
    }

    #[test]
    fn test_final_hop_blocked_by_supercover_triggers_reroute() {
        let mut state = make_state(PlannerConfig {
            gain_threshold: 50,
            hysteresis_k: 3,
            node_spacing: 1.0,
            edge_max_length: 7.0,
            arrival_radius: 0.25,
            cluster_min: 10,
            ..PlannerConfig::default()
        });
        let cluster = carve_column_cluster(&mut state, 5.0, 5.0, 1.5);
        let approach = approach_of(&state, cluster);
        let drone = [approach[0] - 2.2, approach[1] - 2.2, approach[2]];
        mark_free(&mut state, drone);
        let n = state
            .graph
            .insert_node_if_needed(drone, &state.grid)
            .expect("drone node must insert");
        let _ = n;
        for i in 92..=97_usize {
            for iz in 8..=10_usize {
                state.grid.set_voxel(i, 189 - i, iz, OCCUPIED);
            }
        }
        assert!(
            state.grid.line_of_sight(drone, approach),
            "Bresenham must corner-cut this geometry (that is the bug class)"
        );
        assert!(
            global_path_blocked(
                &VecDeque::new(),
                drone,
                Some(approach),
                &state.graph,
                &state.grid
            ),
            "empty path + goal must run supercover(drone → goal) and block"
        );

        state.mode = Mode::Global;
        state.global_path = Some(VecDeque::new());
        state.global_cluster = Some(cluster);
        state.global_goal = Some(approach);
        for _ in 0..5 {
            if state.mode != Mode::Global {
                break;
            }
            let _ = state.update_and_select_target(drone, Some([0.5, 0.5, 0.0]), 10);
        }
        assert!(
            state.route_skip.contains(&cluster),
            "the corner-blocked cluster must get backstop-skipped"
        );
        assert_eq!(
            state.mode,
            Mode::Local,
            "with the only cluster skipped the tri-state must fall back \
             LOCAL (Unroutable), not livelock on the blocked final hop"
        );

        let mut state = make_state(PlannerConfig {
            gain_threshold: 50,
            hysteresis_k: 3,
            node_spacing: 1.0,
            edge_max_length: 7.0,
            arrival_radius: 0.25,
            cluster_min: 10,
            ..PlannerConfig::default()
        });
        let cluster = carve_column_cluster(&mut state, 5.5, 5.5, 1.5);
        let approach = approach_of(&state, cluster);
        let n2_pos = [5.1_f32, 5.1, approach[2]];
        let n1_pos = [n2_pos[0] - 2.2, n2_pos[1] - 2.2, n2_pos[2]];
        mark_free(&mut state, n1_pos);
        mark_free(&mut state, n2_pos);
        let _n1 = state
            .graph
            .insert_node_if_needed(n1_pos, &state.grid)
            .unwrap();
        let n2 = state
            .graph
            .insert_node_if_needed(n2_pos, &state.grid)
            .unwrap();
        for i in 92..=97_usize {
            for iz in 8..=10_usize {
                state.grid.set_voxel(i, 189 - i, iz, OCCUPIED);
            }
        }
        assert!(
            state.grid.line_of_sight(n1_pos, n2_pos),
            "precondition: the node edge corner-cuts the same wall"
        );
        assert!(
            state.grid.supercover_line_of_sight(n2_pos, approach),
            "precondition: the FINAL hop beyond N2 is clear"
        );
        state.mode = Mode::Global;
        state.global_path = Some(VecDeque::from([n2]));
        state.global_cluster = Some(cluster);
        state.global_goal = Some(approach);
        state.reselect = None;
        let target = state.update_and_select_target(n1_pos, Some([0.5, 0.5, 0.0]), 10);
        assert_eq!(state.mode, Mode::Global);
        assert_eq!(
            state.reselect, None,
            "the corner mid-node-edge must NOT invalidate (edge walks \
             stay Bresenham — no re-route may have run)"
        );
        assert_eq!(state.global_cluster, Some(cluster));
        let n2_p = state.graph.position(n2).unwrap();
        assert!(
            (target[0] - n2_p.x).abs() < 1e-4 && (target[1] - n2_p.y).abs() < 1e-4,
            "emission must still be the node head — the cached path survived"
        );
    }

    fn room_ray_hit(p: [f32; 3], dir: [f32; 3], max_range: f32) -> Option<[f32; 3]> {
        let mut best: Option<(f32, [f32; 3])> = None;
        let mut consider = |t: f32, nudge: [f32; 3]| {
            if t <= 1e-6 || t > max_range {
                return;
            }
            let hit = [
                p[0] + dir[0] * t + nudge[0],
                p[1] + dir[1] * t + nudge[1],
                p[2] + dir[2] * t + nudge[2],
            ];
            if best.is_none() || t < best.unwrap().0 {
                best = Some((t, hit));
            }
        };
        if dir[0] < 0.0 {
            consider((-5.0 - p[0]) / dir[0], [-0.05, 0.0, 0.0]);
        }
        if dir[0] > 0.0 {
            consider((5.0 - p[0]) / dir[0], [0.05, 0.0, 0.0]);
        }
        if dir[1] > 0.0 {
            consider((3.0 - p[1]) / dir[1], [0.0, 0.05, 0.0]);
        }
        if dir[1] < 0.0 {
            consider((-3.0 - p[1]) / dir[1], [0.0, -0.05, 0.0]);
        }
        if dir[2] > 0.0 {
            consider((2.2 - p[2]) / dir[2], [0.0, 0.0, 0.05]);
        }
        if dir[2] < 0.0 {
            consider((-2.2 - p[2]) / dir[2], [0.0, 0.0, -0.05]);
        }
        if dir[0] > 0.0 && p[0] < 0.0 {
            let t = (0.0 - p[0]) / dir[0];
            if (p[1] + dir[1] * t).abs() > 0.7 {
                consider(t, [0.05, 0.0, 0.0]);
            }
        }
        if dir[0] < 0.0 && p[0] > 0.2 {
            let t = (0.2 - p[0]) / dir[0];
            if (p[1] + dir[1] * t).abs() > 0.7 {
                consider(t, [-0.05, 0.0, 0.0]);
            }
        }
        best.map(|(_, hit)| hit)
    }

    fn room_sweep_cloud(p: [f32; 3]) -> Vec<f32> {
        let mut cloud = Vec::new();
        for e in 0..19 {
            let el = (-81.0_f32 + e as f32 * 9.0).to_radians();
            for a in 0..72 {
                let az = a as f32 * (std::f32::consts::TAU / 72.0);
                let dir = [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()];
                if let Some(hit) = room_ray_hit(p, dir, 6.0) {
                    cloud.extend_from_slice(&hit);
                }
            }
        }
        cloud
    }

    fn count_free_in_box(grid: &VoxelGrid, lo: [f32; 3], hi: [f32; 3]) -> usize {
        let f = |w: f32| (w / 0.2).floor() as i32;
        let mut n = 0;
        for gz in f(lo[2])..=f(hi[2]) {
            for gy in f(lo[1])..=f(hi[1]) {
                for gx in f(lo[0])..=f(hi[0]) {
                    if grid.get_voxel_world([gx, gy, gz]) == Some(FREE) {
                        n += 1;
                    }
                }
            }
        }
        n
    }

    #[test]
    fn test_two_room_closed_loop_routes_through_doorway_cluster() {
        let mut state = make_state(PlannerConfig {
            gain_threshold: 50,
            hysteresis_k: 3,
            node_spacing: 1.0,
            edge_max_length: 7.0,
            arrival_radius: 0.5,
            ..PlannerConfig::default()
        });

        let poses: [[f32; 3]; 4] = [
            [-4.0, -2.0, 0.0],
            [-4.0, 2.0, 0.0],
            [-2.5, 0.0, 0.0],
            [-1.2, 0.0, 0.0],
        ];
        for pose in poses {
            let cloud = room_sweep_cloud(pose);
            let dirty = state.grid.insert_cloud(&cloud, &pose);
            assert!(dirty.is_some(), "sweep must produce a dirty box");
            state.frontiers.integrate(&state.grid, dirty);
            state.graph.insert_node_if_needed(pose, &state.grid);
        }
        assert!(state.graph.len() >= 3, "sweep poses must build the graph");
        assert!(
            !state.frontiers.clusters().is_empty(),
            "room-A sweeps must leave live frontier (the doorway)"
        );

        let b_lo = [0.4_f32, -2.8, -1.8];
        let b_hi = [4.8_f32, 2.8, 1.8];
        let pre_b_free = count_free_in_box(&state.grid, b_lo, b_hi);

        let mut drone = poses[3];
        for _ in 0..3 {
            let _ = state.update_and_select_target(drone, Some([-1.5, 0.5, 0.0]), 10);
        }
        assert_eq!(state.mode, Mode::Global, "the gate must fire");
        let door_cluster = state.global_cluster.expect("Route must set a cluster");
        let goal = state.global_goal.expect("Route must set the goal");
        assert!(
            goal[0] > -0.5,
            "global_goal must sit at the doorway-adjacent cluster's \
             approach (at/through the divider plane), not inside swept \
             room A — got {goal:?}"
        );
        assert!(goal[1].abs() < 3.0, "goal must be inside the rooms' y span");

        let mut arrived = false;
        for _ in 0..30 {
            if state.mode != Mode::Global {
                arrived = true;
                break;
            }
            let emitted = state.update_and_select_target(drone, Some([-1.5, 0.5, 0.0]), 10);
            if state.mode == Mode::Global {
                drone = [emitted[0], emitted[1], emitted[2]];
            }
        }
        assert!(
            arrived,
            "the walk must terminate in arrival (mode back to LOCAL)"
        );
        assert!(
            drone[0] > -0.5,
            "the walk must carry the drone to the doorway (got {drone:?})"
        );

        let cloud = room_sweep_cloud(drone);
        let dirty = state.grid.insert_cloud(&cloud, &drone);
        assert!(dirty.is_some());
        state.frontiers.integrate(&state.grid, dirty);
        let post_b_free = count_free_in_box(&state.grid, b_lo, b_hi);
        assert!(
            post_b_free > pre_b_free,
            "the post-arrival sweep must strictly grow room-B FREE \
             ({pre_b_free} → {post_b_free})"
        );
        assert!(
            !state.frontiers.is_alive(door_cluster),
            "the doorway cluster must dissolve once the space behind it \
             is observed (dissolution-by-observation is the designed \
             replan trigger)"
        );
    }

    #[test]
    fn test_graph_node_flag_marks_anchors_of_live_clusters() {
        let _g = test_guard();
        shutdown();
        assert_eq!(init(0, 0.5, 30.0), 0);
        {
            let mut guard = PLANNER_STATE.lock().unwrap();
            let state = guard.as_mut().expect("init just succeeded");
            for x in [-6.0_f32, 0.0, 6.0] {
                let (ix, iy, iz) = state.grid.world_to_grid(x, 0.0, 0.0).unwrap();
                state.grid.set_voxel(ix, iy, iz, FREE);
                state
                    .graph
                    .insert_node_if_needed([x, 0.0, 0.0], &state.grid)
                    .expect("chain node must insert");
            }
            let below_floor = state.grid.origin().2 - 0.6;
            let dirty = state
                .grid
                .insert_cloud(&[0.0, 0.0, below_floor], &[0.0, 0.0, 1.5]);
            assert!(dirty.is_some());
            state.frontiers.integrate(&state.grid, dirty);
            assert_eq!(state.frontiers.clusters().len(), 1);
        }

        let mut pos_buf = vec![0.0_f32; 30];
        let mut flag_buf = vec![0_u8; 10];
        let n = get_graph_nodes(&mut pos_buf, &mut flag_buf).unwrap();
        assert_eq!(n, 3);
        assert_eq!(
            &flag_buf[..3],
            &[0, 1, 0],
            "exactly the cluster's anchor (B, NodeId order a<b<c) must flag"
        );

        {
            let mut guard = PLANNER_STATE.lock().unwrap();
            let state = guard.as_mut().expect("still initialized");
            let dirty = state.grid.insert_cloud(&[0.0, 0.0, -1.7], &[0.0, 0.0, 1.5]);
            assert!(dirty.is_some());
            state.frontiers.integrate(&state.grid, dirty);
            assert!(
                state.frontiers.clusters().is_empty(),
                "fixture: the occlusion must fully dissolve the column"
            );
        }
        let n = get_graph_nodes(&mut pos_buf, &mut flag_buf).unwrap();
        assert_eq!(n, 3);
        assert_eq!(
            &flag_buf[..3],
            &[0, 0, 0],
            "with no live clusters every anchor flag must read 0"
        );
        shutdown();
    }

    const FRONTIER_F_SENTINEL: f32 = -777.25;
    const FRONTIER_U_SENTINEL: u32 = 0xDEAD_BEEF;

    fn seed_shared_two_pocket_store() -> Vec<([f32; 3], u32)> {
        shutdown();
        assert_eq!(init(0, 0.5, 30.0), 0);
        let mut guard = PLANNER_STATE.lock().unwrap();
        let state = guard.as_mut().expect("init just succeeded");
        let below_floor = state.grid.origin().2 - 0.6;
        for cx in [3.0_f32, -3.0] {
            let dirty = state
                .grid
                .insert_cloud(&[cx, 0.0, below_floor], &[cx, 0.0, 1.5]);
            assert!(dirty.is_some(), "column carve must produce a dirty box");
            state.frontiers.integrate(&state.grid, dirty);
        }
        let clusters = state.frontiers.clusters();
        assert_eq!(
            clusters.len(),
            2,
            "fixture must mint exactly two disjoint clusters"
        );
        clusters
            .iter()
            .map(|c| (c.centroid, c.cells.len() as u32))
            .collect()
    }

    #[test]
    fn test_frontier_accessor_uninitialized_none_then_empty_zero() {
        let _g = test_guard();
        shutdown();

        let mut centroids = vec![FRONTIER_F_SENTINEL; 24];
        let mut counts = vec![FRONTIER_U_SENTINEL; 8];

        assert_eq!(
            get_frontier_clusters(&mut centroids, &mut counts),
            None,
            "no planner ⇒ None — uninitialized must stay distinct from empty"
        );
        assert!(
            centroids
                .iter()
                .all(|v| v.to_bits() == FRONTIER_F_SENTINEL.to_bits()),
            "uninitialized call must not write the centroid buffer"
        );
        assert!(
            counts.iter().all(|v| *v == FRONTIER_U_SENTINEL),
            "uninitialized call must not write the counts buffer"
        );

        assert_eq!(init(0, 0.5, 30.0), 0);
        assert_eq!(
            get_frontier_clusters(&mut centroids, &mut counts),
            Some(0),
            "initialized-empty store ⇒ Some(0) — success, not error"
        );
        assert!(
            centroids
                .iter()
                .all(|v| v.to_bits() == FRONTIER_F_SENTINEL.to_bits()),
            "empty-store call must leave the centroid buffer byte-untouched"
        );
        assert!(
            counts.iter().all(|v| *v == FRONTIER_U_SENTINEL),
            "empty-store call must leave the counts buffer byte-untouched"
        );
        shutdown();
    }

    #[test]
    fn test_frontier_accessor_round_trip_matches_store() {
        let _g = test_guard();
        let expected = seed_shared_two_pocket_store();
        assert!(
            expected[0].0[0] > expected[1].0[0],
            "fixture precondition: first-minted cluster sits at larger x \
             (store order must differ from position-sorted order)"
        );

        let mut centroids = vec![0.0_f32; 30];
        let mut counts = vec![0_u32; 10];
        let n = get_frontier_clusters(&mut centroids, &mut counts)
            .expect("initialized planner must not return None");
        assert_eq!(n, expected.len(), "returned count must equal store count");
        for (i, (centroid, cell_count)) in expected.iter().enumerate() {
            for (axis, expect_component) in centroid.iter().enumerate() {
                assert_eq!(
                    centroids[i * 3 + axis].to_bits(),
                    expect_component.to_bits(),
                    "cluster {i} axis {axis}: centroid must be a bit-exact \
                     copy in store order"
                );
            }
            assert!(
                *cell_count >= 1,
                "fixture clusters have ≥ 1 member by construction"
            );
            assert_eq!(
                counts[i], *cell_count,
                "cluster {i}: counts_buf must carry its cells.len()"
            );
        }
        shutdown();
    }

    #[test]
    fn test_frontier_accessor_truncates_by_min_capacity() {
        let _g = test_guard();
        let expected = seed_shared_two_pocket_store();

        let mut centroids = vec![FRONTIER_F_SENTINEL; 3];
        let mut counts = vec![FRONTIER_U_SENTINEL; 8];
        assert_eq!(
            get_frontier_clusters(&mut centroids, &mut counts),
            Some(1),
            "centroid capacity must govern: min(1, 8, 2) = 1"
        );
        for (axis, expect_component) in expected[0].0.iter().enumerate() {
            assert_eq!(
                centroids[axis].to_bits(),
                expect_component.to_bits(),
                "the one emitted entry must be store cluster 0 (prefix)"
            );
        }
        assert_eq!(counts[0], expected[0].1);
        assert!(
            counts[1..].iter().all(|v| *v == FRONTIER_U_SENTINEL),
            "counts beyond the written size must stay untouched"
        );

        let mut centroids = vec![FRONTIER_F_SENTINEL; 8];
        let mut counts = vec![FRONTIER_U_SENTINEL; 1];
        assert_eq!(
            get_frontier_clusters(&mut centroids, &mut counts),
            Some(1),
            "count capacity must govern: min(2, 1, 2) = 1"
        );
        for (axis, expect_component) in expected[0].0.iter().enumerate() {
            assert_eq!(
                centroids[axis].to_bits(),
                expect_component.to_bits(),
                "truncated emission must still be the store prefix"
            );
        }
        assert_eq!(counts[0], expected[0].1);
        assert!(
            centroids[3..]
                .iter()
                .all(|v| v.to_bits() == FRONTIER_F_SENTINEL.to_bits()),
            "centroid floats beyond the written clusters must stay untouched"
        );

        let mut centroids: Vec<f32> = Vec::new();
        let mut counts: Vec<u32> = Vec::new();
        assert_eq!(
            get_frontier_clusters(&mut centroids, &mut counts),
            Some(0),
            "zero-capacity call must be a clean Some(0)"
        );
        shutdown();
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

    #[test]
    #[ignore]
    fn test_bait_wall_emitted_target_supercover_reachable() {
        let _g = test_guard();
        if !cuda_available() {
            return;
        }
        shutdown();
        assert_eq!(init_with_band(0, 0.5, 30.0, 1, 1.0, 3.5, 1.0), 0);

        let drone = [-3.0_f32, 0.0, 1.0];
        {
            let mut guard = PLANNER_STATE.lock().unwrap();
            let state = guard.as_mut().expect("initialized above");
            let (dim_x, dim_y, dim_z) = state.grid.dims();
            assert_eq!((dim_x, dim_y, dim_z), (100, 100, 50));
            for ix in 0..50 {
                for iy in 0..dim_y {
                    for iz in 0..dim_z {
                        state.grid.set_voxel(ix, iy, iz, FREE);
                    }
                }
            }
            for iy in 0..dim_y {
                for iz in 0..dim_z {
                    state.grid.set_voxel(50, iy, iz, OCCUPIED);
                }
            }
            for ix in 51..56 {
                for iy in 40..60 {
                    for iz in 25..36 {
                        state.grid.set_voxel(ix, iy, iz, FREE);
                    }
                }
            }
        }

        let odom = [drone[0], drone[1], drone[2], 0.0, 0.0, 0.0, 1.0];
        let mut target = [0.0_f32; 4];
        assert_eq!(compute_target(&odom, &[], 0, &mut target), 0);

        {
            let guard = PLANNER_STATE.lock().unwrap();
            let state = guard.as_ref().expect("still initialized");

            let far: Vec<usize> = (0..state.last_candidates.len())
                .filter(|&i| state.last_candidates[i][0] > 0.0)
                .collect();
            assert!(
                !far.is_empty(),
                "fixture rot: no sampled candidate landed on the far side \
                 — the bait does not exist and the test is vacuous"
            );
            let far_max = far.iter().map(|&i| state.last_gains[i]).max().unwrap();
            let near_max = (0..state.last_candidates.len())
                .filter(|&i| state.last_candidates[i][0] <= 0.0)
                .map(|i| state.last_gains[i])
                .max()
                .unwrap_or(0);
            assert!(
                far_max > near_max,
                "fixture rot: far-side max raw gain {} does not exceed \
                 near-side max {} — the bait is not the argmax pull",
                far_max,
                near_max
            );

            assert!(
                state.last_target_idx.is_some(),
                "a candidate cycle must record last_target_idx"
            );
            let emitted = [target[0], target[1], target[2]];
            assert!(
                state.grid.supercover_line_of_sight(drone, emitted),
                "EMITTED TARGET IS THE BEHIND-WALL BAIT: target ({:.2}, {:.2}, \
                 {:.2}) is not supercover-reachable from the drone ({:.2}, \
                 {:.2}, {:.2}) — far-side max raw gain {} vs near-side max {}",
                emitted[0],
                emitted[1],
                emitted[2],
                drone[0],
                drone[1],
                drone[2],
                far_max,
                near_max
            );
            assert!(
                emitted != drone,
                "emitted target equals the drone pose — the hover arm fired; \
                 CG1 must prove a genuinely SELECTED candidate"
            );
        }

        shutdown();
    }

    #[test]
    fn test_bait_wall_blocked_max_gain_candidate_never_selected() {
        let mut grid = VoxelGrid::new(60, 60, 20, 0.2);
        grid.set_origin(-6.0, -6.0, -2.0);
        for iy in 0..60 {
            for iz in 0..20 {
                grid.set_voxel(30, iy, iz, OCCUPIED);
            }
        }
        let drone = [-1.0_f32, 0.0, 0.0];
        let candidates = [[-0.5_f32, 0.5, 0.0], [1.0, 0.0, 0.0]];
        let pheromones = PheromoneMap::new(30_000_000_000);
        for bait in [60_u32, 322, 728, u32::MAX / 2] {
            let raw_gains = [40_u32, bait];
            let (idx, gain) = select_first_feasible_candidate(
                &candidates,
                &raw_gains,
                &pheromones,
                0,
                0.5,
                0.2,
                &grid,
                drone,
            )
            .expect("the near-side candidate is feasible — selection must succeed");
            assert_eq!(
                idx, 0,
                "bait gain {bait}: the supercover-blocked far-side candidate \
                 won selection — infeasible re-admission"
            );
            assert_eq!(
                gain, 40,
                "bait gain {bait}: returned gain must be the WINNER's raw gain"
            );
        }
    }

    #[test]
    fn test_all_feasible_selection_identical_to_parent_argmax() {
        let mut grid = VoxelGrid::new(60, 60, 20, 0.2);
        grid.set_origin(-6.0, -6.0, -2.0);
        let drone = [0.0_f32, 0.0, 0.0];
        let mut rng = Pcg32::new(0xEB9BF2);
        let mut penalized_trials = 0_u32;
        for trial in 0..30 {
            let n = 10 + (rng.next_u32() % 30) as usize;
            let mut candidates = Vec::with_capacity(n);
            let mut raw_gains = Vec::with_capacity(n);
            for _ in 0..n {
                candidates.push([
                    rng.next_signed_f32() * 5.0,
                    rng.next_signed_f32() * 5.0,
                    rng.next_signed_f32() * 1.5,
                ]);
                raw_gains.push(rng.next_u32() % 1000);
            }
            let mut pheromones = PheromoneMap::new(30_000_000_000);
            for c in &candidates {
                if rng.next_f32() < 0.35 {
                    if let Some(cell) = world_to_pheromone_cell(*c, 0.2) {
                        pheromones.merge(cell, PheromoneEntry::new(1, 99));
                    }
                }
            }
            let parent = select_best_candidate(&candidates, &raw_gains, &pheromones, 0, 0.5, 0.2);
            let f4 = select_first_feasible_candidate(
                &candidates,
                &raw_gains,
                &pheromones,
                0,
                0.5,
                0.2,
                &grid,
                drone,
            );
            assert_eq!(
                f4, parent,
                "trial {trial}: all-feasible F4 must be a no-op relative to \
                 parent semantics"
            );
            let raw_argmax = raw_gains
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(&a.0)))
                .map(|(i, _)| i)
                .unwrap();
            if parent.map(|(i, _)| i) != Some(raw_argmax) {
                penalized_trials += 1;
            }
        }
        assert!(
            penalized_trials > 0,
            "fixture rot: no trial had effective-order ≠ raw-order — the \
             equivalence never exercised the penalty path"
        );
    }

    #[test]
    fn test_all_blocked_hover_emit_streak_arms_gate_routes_global() {
        let mut state = make_state(PlannerConfig {
            gain_threshold: 50,
            hysteresis_k: 3,
            node_spacing: 4.0,
            edge_max_length: 7.0,
            arrival_radius: 0.25,
            cluster_min: 10,
            ..PlannerConfig::default()
        });
        state.last_target = [0.0, 0.0, 0.0, 1.5];
        mark_free(&mut state, [0.0, 0.0, 0.0]);
        mark_free(&mut state, [5.0, 0.0, 0.0]);
        let _a = state
            .graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &state.grid)
            .expect("A must be insertable");
        let b = state
            .graph
            .insert_node_if_needed([5.0, 0.0, 0.0], &state.grid)
            .expect("B must be insertable");
        let cluster = carve_column_cluster(&mut state, 5.0, 0.0, 1.5);
        let approach = approach_of(&state, cluster);

        for iy in 40..110 {
            for iz in 0..20 {
                state.grid.set_voxel(70, iy, iz, OCCUPIED);
            }
        }
        let drone = [0.0_f32, 0.0, 0.0];
        let candidates = [[-2.0_f32, 0.3, 0.0], [-3.0, -0.5, 0.0], [-2.5, 1.0, 0.2]];
        let raw_gains = [900_u32, 700, 500];
        let assert_all_blocked = |state: &PlannerState| {
            let sel = select_first_feasible_candidate(
                &candidates,
                &raw_gains,
                &state.pheromones,
                0,
                state.config.swarm_penalty,
                state.grid.resolution(),
                &state.grid,
                drone,
            );
            assert_eq!(
                sel, None,
                "boxed-in fixture: every candidate must be supercover-blocked"
            );
        };

        for cycle in 1..=2_u32 {
            assert_all_blocked(&state);
            let emitted = state.update_and_select_target(drone, None, 0);
            assert_eq!(
                emitted,
                [0.0, 0.0, 0.0, 1.5],
                "cycle {cycle}: hover must be [drone pos, PREVIOUS emitted \
                 yaw] — never yaw 0.0"
            );
            assert_eq!(
                state.low_gain_streak, cycle,
                "streak grows 1 per blocked cycle"
            );
            assert_eq!(state.mode, Mode::Local);
        }

        assert_all_blocked(&state);
        let emitted = state.update_and_select_target(drone, None, 0);
        assert_eq!(
            state.mode,
            Mode::Global,
            "the run-3 endgame state must ARM the gate, not pin it"
        );
        assert_eq!(state.global_cluster, Some(cluster));
        assert_eq!(state.global_goal, Some(approach));
        let head = state
            .global_path
            .as_ref()
            .expect("gate must cache a route")
            .front()
            .copied()
            .expect("cached path must be non-empty");
        let head_pos = state.graph.position(head).unwrap();
        assert!((emitted[0] - head_pos.x).abs() < 1e-4);
        assert!((emitted[1] - head_pos.y).abs() < 1e-4);
        assert!((emitted[2] - head_pos.z).abs() < 1e-4);
        assert!(
            (emitted[3] - 1.5).abs() > 1e-3,
            "flip-cycle emission carried the HELD yaw — the hover arm fired \
             inside GLOBAL"
        );

        let emitted = state.update_and_select_target(drone, None, 0);
        assert_eq!(state.mode, Mode::Global);
        let head = state
            .global_path
            .as_ref()
            .expect("route still cached")
            .front()
            .copied()
            .expect("B remains");
        assert_eq!(head, b, "A popped underfoot — the head must be B");
        let b_pos = state.graph.position(b).unwrap();
        assert!(
            (emitted[0] - b_pos.x).abs() < 1e-4
                && (emitted[1] - b_pos.y).abs() < 1e-4
                && (emitted[2] - b_pos.z).abs() < 1e-4,
            "a GLOBAL cycle with None selection must emit the waypoint, not \
             the hover (got {emitted:?})"
        );
    }

    #[test]
    fn test_all_blocked_no_clusters_enters_done_and_unroutable_hover_persists() {
        let config = || PlannerConfig {
            gain_threshold: 50,
            hysteresis_k: 3,
            cluster_min: 10,
            ..PlannerConfig::default()
        };
        let drone = [1.0_f32, -2.0, 0.5];

        let mut state = make_state(config());
        state.last_target = [0.0, 0.0, 0.0, 2.25];
        mark_free(&mut state, [0.0, 0.0, 0.0]);
        mark_free(&mut state, [6.0, 0.0, 0.0]);
        let _ = state
            .graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &state.grid)
            .expect("node A");
        let _ = state
            .graph
            .insert_node_if_needed([6.0, 0.0, 0.0], &state.grid)
            .expect("node B");
        assert!(state.frontiers.clusters().is_empty(), "arm (a) premise");
        for cycle in 1..=5_u32 {
            let emitted = state.update_and_select_target(drone, None, 0);
            assert_eq!(
                emitted,
                [1.0, -2.0, 0.5, 2.25],
                "cycle {cycle}: hover [drone pos, held yaw] — continuous \
                 across the LOCAL → Done handoff"
            );
            match cycle {
                1 | 2 => {
                    assert_eq!(
                        state.mode,
                        Mode::Local,
                        "cycle {cycle}: pre-gate all-blocked LOCAL hover"
                    );
                    assert_eq!(state.low_gain_streak, cycle, "cycle {cycle}");
                }
                3 => {
                    assert_eq!(
                        state.mode,
                        Mode::Done,
                        "cycle 3: the gate must enter Done — the run-3 \
                         livelock state terminates in the RIGHT arm"
                    );
                    assert_eq!(
                        state.low_gain_streak, 0,
                        "cycle 3: Done entry zeroes the streak"
                    );
                }
                _ => {
                    assert_eq!(
                        state.mode,
                        Mode::Done,
                        "cycle {cycle}: Done persists — empty store → no \
                         wake-1; gain 0 → no wake-2"
                    );
                    assert_eq!(
                        state.low_gain_streak,
                        cycle - 3,
                        "cycle {cycle}: step-1 maintenance alive in Done"
                    );
                }
            }
        }

        let mut state = make_state(config());
        state.last_target = [0.0, 0.0, 0.0, -0.75];
        let _cluster = carve_column_cluster(&mut state, 5.0, 0.0, 1.5);
        for cycle in 1..=5_u32 {
            let emitted = state.update_and_select_target(drone, None, 0);
            assert_eq!(
                state.mode,
                Mode::Local,
                "cycle {cycle}: Unroutable must stay LOCAL — never drift \
                 into Done"
            );
            assert_eq!(
                emitted,
                [1.0, -2.0, 0.5, -0.75],
                "cycle {cycle}: hover [drone pos, held yaw]"
            );
            assert_eq!(
                state.low_gain_streak, cycle,
                "cycle {cycle}: streak must keep growing past K — never \
                 reset by the Unroutable arm"
            );
        }
    }

    #[test]
    fn test_unknown_only_path_candidate_stays_feasible() {
        let mut grid = VoxelGrid::new(60, 60, 20, 0.2);
        grid.set_origin(-6.0, -6.0, -2.0);
        let drone = [0.0_f32, 0.0, 0.0];
        let (ix, iy, iz) = grid.world_to_grid(drone[0], drone[1], drone[2]).unwrap();
        grid.set_voxel(ix, iy, iz, FREE);
        let candidates = [[3.0_f32, 2.0, 0.5], [0.5, -0.5, 0.0]];
        let raw_gains = [800_u32, 100];
        let pheromones = PheromoneMap::new(30_000_000_000);
        let (idx, gain) = select_first_feasible_candidate(
            &candidates,
            &raw_gains,
            &pheromones,
            0,
            0.5,
            0.2,
            &grid,
            drone,
        )
        .expect("an all-UNKNOWN grid must never read as all-blocked");
        assert_eq!(
            idx, 0,
            "the UNKNOWN-only-path candidate must WIN — UNKNOWN \
             transparency is load-bearing; exploration into unknown space \
             must not die"
        );
        assert_eq!(gain, 800);
    }

    #[test]
    fn test_occupied_start_cell_exempt_and_adjacent_garbage_blocks_one_bearing_only() {
        let pheromones = PheromoneMap::new(30_000_000_000);

        let mut grid = VoxelGrid::new(60, 60, 20, 0.2);
        grid.set_origin(-6.0, -6.0, -2.0);
        let drone = [0.1_f32, 0.1, 0.1];
        let cand = [2.1_f32, 0.1, 0.1];
        let (dix, diy, diz) = grid.world_to_grid(drone[0], drone[1], drone[2]).unwrap();
        grid.set_voxel(dix, diy, diz, OCCUPIED);
        let (cix, ciy, ciz) = grid.world_to_grid(cand[0], cand[1], cand[2]).unwrap();
        for ix in (dix + 1)..=cix {
            grid.set_voxel(ix, ciy, ciz, FREE);
        }
        let sel = select_first_feasible_candidate(
            &[cand],
            &[500],
            &pheromones,
            0,
            0.5,
            0.2,
            &grid,
            drone,
        );
        assert_eq!(
            sel,
            Some((0, 500)),
            "the OCCUPIED start cell must NEVER block (one-cell start \
             exclusion; an argument swap would test the drone cell and fail \
             here)"
        );

        let mut grid = VoxelGrid::new(60, 60, 20, 0.2);
        grid.set_origin(-6.0, -6.0, -2.0);
        grid.set_voxel(31, 30, 10, OCCUPIED);
        let candidates = [[2.1_f32, 0.1, 0.1], [0.1, 2.1, 0.1]];
        let raw_gains = [900_u32, 200];
        let sel = select_first_feasible_candidate(
            &candidates,
            &raw_gains,
            &pheromones,
            0,
            0.5,
            0.2,
            &grid,
            drone,
        );
        assert_eq!(
            sel,
            Some((1, 200)),
            "a single adjacent garbage cell must block ONE bearing only — \
             the clear-bearing candidate wins; selection must not degrade \
             to all-blocked"
        );
    }

    #[test]
    fn test_equal_effective_gain_tie_break_and_feasibility_order() {
        let pheromones = PheromoneMap::new(30_000_000_000);
        let drone = [0.0_f32, 0.0, 0.0];
        let candidates = [[1.0_f32, 1.0, 0.0], [-1.0, 1.0, 0.0]];
        let raw_gains = [500_u32, 500];

        let mut grid = VoxelGrid::new(60, 60, 20, 0.2);
        grid.set_origin(-6.0, -6.0, -2.0);
        let sel = select_first_feasible_candidate(
            &candidates,
            &raw_gains,
            &pheromones,
            0,
            0.5,
            0.2,
            &grid,
            drone,
        );
        assert_eq!(
            sel,
            Some((0, 500)),
            "exact effective tie, both feasible: the LOWER index must win"
        );

        for iy in 28..38 {
            for iz in 8..13 {
                grid.set_voxel(32, iy, iz, OCCUPIED);
            }
        }
        let sel = select_first_feasible_candidate(
            &candidates,
            &raw_gains,
            &pheromones,
            0,
            0.5,
            0.2,
            &grid,
            drone,
        );
        assert_eq!(
            sel,
            Some((1, 500)),
            "exact tie with the lower index blocked: the higher-index tied \
             candidate must win — first FEASIBLE in the tie order"
        );
    }

    #[test]
    #[ignore]
    fn test_planning_cycle_under_budget_all_blocked() {
        let _g = test_guard();
        if !cuda_available() {
            return;
        }
        shutdown();
        assert_eq!(init(0, 0.5, 30.0), 0);

        let drone = [0.5_f32, -0.7, 0.3];
        {
            let mut guard = PLANNER_STATE.lock().unwrap();
            let state = guard.as_mut().expect("initialized above");
            for ix in 25..75 {
                for iy in 25..75 {
                    for iz in 5..45 {
                        state.grid.set_voxel(ix, iy, iz, FREE);
                    }
                }
            }
            let (dix, diy, diz) = state
                .grid
                .world_to_grid(drone[0], drone[1], drone[2])
                .expect("drone inside the grid");
            for ox in -1..=1_i32 {
                for oy in -1..=1_i32 {
                    for oz in -1..=1_i32 {
                        if (ox, oy, oz) == (0, 0, 0) {
                            continue;
                        }
                        state.grid.set_voxel(
                            (dix as i32 + ox) as usize,
                            (diy as i32 + oy) as usize,
                            (diz as i32 + oz) as usize,
                            OCCUPIED,
                        );
                    }
                }
            }
            state.grid.set_voxel(dix, diy, diz, FREE);
        }

        let odom = [drone[0], drone[1], drone[2], 0.0, 0.0, 0.0, 1.0];
        let mut target = [0.0_f32; 4];

        let _ = compute_target(&odom, &[], 0, &mut target);

        let start = std::time::Instant::now();
        let result = compute_target(&odom, &[], 1, &mut target);
        let elapsed = start.elapsed();
        assert_eq!(
            result, 0,
            "an all-blocked cycle is a SUCCESS cycle (hover emitted), not -1"
        );

        {
            let guard = PLANNER_STATE.lock().unwrap();
            let state = guard.as_ref().expect("still initialized");
            let total = state.last_candidates.len();
            let blocked = state
                .last_candidates
                .iter()
                .filter(|c| !state.grid.supercover_line_of_sight(drone, **c))
                .count();
            assert!(
                blocked >= 400,
                "adversarial precondition: ≥ 400 supercover-blocked \
                 candidates required, got {blocked} of {total}"
            );
            assert_eq!(
                blocked, total,
                "fixture must be STRICTLY all-blocked for the hover asserts"
            );
            assert!(
                !state.last_candidates.is_empty() && !state.last_gains.is_empty(),
                "blocked field must stay visible (contract 6)"
            );
        }

        assert!(
            elapsed.as_millis() < 50,
            "all-blocked planning cycle took {}ms, over the 50ms Jetson \
             budget — the F4 walk regressed toward the rejected \
             shadow-raycaster cost class",
            elapsed.as_millis()
        );
        assert_eq!(
            [target[0], target[1], target[2]],
            drone,
            "the all-blocked emission must be the hover AT the drone pose"
        );

        let mut tgt = [0.0_f32; 4];
        let mut drn = [0.0_f32; 3];
        assert!(
            !get_last_target(&mut tgt, &mut drn),
            "get_last_target must report false on an all-blocked cycle \
             (last_target_idx None — the empty-candidates precedent)"
        );
        let mut cand_buf = vec![0.0_f32; 1500];
        assert!(
            get_candidates(&mut cand_buf).expect("initialized") > 0,
            "candidate markers must still be served on a blocked cycle"
        );

        eprintln!(
            "[AETHER] test_planning_cycle_under_budget_all_blocked: {}ms ({} us)",
            elapsed.as_millis(),
            elapsed.as_micros()
        );

        shutdown();
    }

    #[test]
    fn test_last_cluster_dissolution_mid_global_enters_done() {
        let mut state = make_state(PlannerConfig {
            gain_threshold: 50,
            hysteresis_k: 3,
            node_spacing: 4.0,
            edge_max_length: 7.0,
            arrival_radius: 0.5,
            cluster_min: 12,
            ..PlannerConfig::default()
        });
        let seeded_yaw = 1.1_f32;
        state.last_target = [9.0, 9.0, 9.0, seeded_yaw];
        mark_free(&mut state, [0.0, 0.0, 0.0]);
        mark_free(&mut state, [5.0, 0.0, 0.0]);
        let _a = state
            .graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &state.grid)
            .unwrap();
        let _b = state
            .graph
            .insert_node_if_needed([5.0, 0.0, 0.0], &state.grid)
            .unwrap();
        let x = carve_column_cluster(&mut state, 5.0, 0.0, 1.5);

        for _ in 0..3 {
            let _ = state.update_and_select_target([0.0, 0.0, 0.0], Some([0.5, 0.5, 0.0]), 10);
        }
        assert_eq!(state.mode, Mode::Global, "precondition: en route");
        assert_eq!(state.global_cluster, Some(x), "precondition: to X");
        assert_eq!(visits_of(&state, x), 0, "no arrival ever happened");

        occlude_column_cell(&mut state, 5.0, 0.0, 1.5, -0.2);
        assert!(!state.frontiers.is_alive(x), "X's id must die");
        assert!(state.frontiers.clusters().is_empty(), "store must be empty");

        let drone = [2.0_f32, 0.0, 0.0];
        let emitted = state.update_and_select_target(drone, Some([2.5, 0.5, 0.0]), 10);
        assert_eq!(
            state.mode,
            Mode::Done,
            "the maintenance site must enter Done — not the EX9 LOCAL \
             fall-through"
        );
        assert!(state.global_path.is_none(), "path cleared");
        assert!(state.global_cluster.is_none(), "cluster cleared");
        assert!(state.global_goal.is_none(), "goal cleared");
        assert_eq!(
            state.low_gain_streak, 0,
            "Done entry zeroes the streak (one transition this cycle — \
             an armed streak surviving entry could double-transition)"
        );
        assert_eq!(
            emitted,
            [2.0, 0.0, 0.0, seeded_yaw],
            "entry-cycle emission is the Done hover at the CURRENT drone \
             pos with the held yaw"
        );
        assert_eq!(
            live_retired_counts(&state.frontiers, state.config.max_cluster_visits),
            (0, 0),
            "counts read (0, 0) — the acceptance shape"
        );
    }

    #[test]
    fn test_done_wakes_to_local_on_new_live_cluster_and_gate_reroutes() {
        let mut state = make_state(PlannerConfig {
            gain_threshold: 50,
            hysteresis_k: 3,
            node_spacing: 4.0,
            edge_max_length: 7.0,
            cluster_min: 10,
            ..PlannerConfig::default()
        });
        state.last_target = [0.0, 0.0, 0.0, 0.8];
        mark_free(&mut state, [0.0, 0.0, 0.0]);
        mark_free(&mut state, [5.0, 0.0, 0.0]);
        let _a = state
            .graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &state.grid)
            .unwrap();
        let _b = state
            .graph
            .insert_node_if_needed([5.0, 0.0, 0.0], &state.grid)
            .unwrap();

        for _ in 0..3 {
            let _ = state.update_and_select_target([0.0, 0.0, 0.0], Some([2.0, 3.0, 0.0]), 10);
        }
        assert_eq!(state.mode, Mode::Done, "precondition: in Done");
        for _ in 0..2 {
            let _ = state.update_and_select_target([0.0, 0.0, 0.0], Some([2.0, 3.0, 0.0]), 10);
        }
        assert_eq!(state.mode, Mode::Done, "hovered ≥ 2 cycles");
        assert_eq!(
            state.low_gain_streak, 2,
            "two Done cycles ticked the streak"
        );

        let minted = carve_column_cluster(&mut state, 5.0, 0.0, 1.5);

        let emitted = state.update_and_select_target([0.0, 0.0, 0.0], Some([2.0, 3.0, 0.0]), 10);
        assert_eq!(state.mode, Mode::Local, "wake-1 → LOCAL");
        assert_eq!(
            state.low_gain_streak, 0,
            "wake never leaves an armed streak — without the explicit \
             zero, streak K would gate the SAME cycle (double transition)"
        );
        assert!(
            (emitted[0] - 2.0).abs() < 1e-6 && (emitted[1] - 3.0).abs() < 1e-6,
            "the wake cycle emits the LOCAL candidate, not the hover — \
             the machine genuinely left Done's arm (got {emitted:?})"
        );
        assert!(
            state.global_path.is_none()
                && state.global_cluster.is_none()
                && state.global_goal.is_none(),
            "the gate did NOT fire the wake cycle — one transition per call"
        );

        for _ in 0..3 {
            let _ = state.update_and_select_target([0.0, 0.0, 0.0], Some([2.0, 3.0, 0.0]), 10);
        }
        assert_eq!(
            state.mode,
            Mode::Global,
            "the gate re-routes within ≤ K cycles"
        );
        assert_eq!(
            state.global_cluster,
            Some(minted),
            "routed GLOBAL to the minted cluster — the full wake → gate \
             → route chain"
        );
    }

    #[test]
    fn test_done_wakes_on_feasible_gain_only_through_f4_seam() {
        let mut state = make_state(PlannerConfig {
            gain_threshold: 50,
            hysteresis_k: 3,
            ..PlannerConfig::default()
        });
        state.last_target = [0.0, 0.0, 0.0, 0.4];
        let drone = [-1.0_f32, 0.0, 0.0];
        mark_free(&mut state, drone);
        for iy in 0..150 {
            for iz in 0..20 {
                state.grid.set_voxel(75, iy, iz, OCCUPIED);
            }
        }
        for _ in 0..3 {
            let _ = state.update_and_select_target(drone, None, 0);
        }
        assert_eq!(state.mode, Mode::Done, "precondition: in Done");

        let candidates = [[1.0_f32, 0.0, 0.0], [-2.0, 0.5, 0.0]];
        let raw_gains = [400_u32, 10];
        assert!(
            !state.grid.supercover_line_of_sight(drone, candidates[0]),
            "precondition: the bait must be supercover-blocked"
        );
        let sel = select_first_feasible_candidate(
            &candidates,
            &raw_gains,
            &state.pheromones,
            0,
            state.config.swarm_penalty,
            state.grid.resolution(),
            &state.grid,
            drone,
        );
        assert_eq!(
            sel,
            Some((1, 10)),
            "the seam must return the FEASIBLE candidate's (idx, raw) — \
             never the blocked bait's"
        );
        let (idx, gain) = sel.unwrap();
        let _ = state.update_and_select_target(drone, Some(candidates[idx]), gain);
        assert_eq!(
            state.mode,
            Mode::Done,
            "Done persists — a bait gain the drone cannot reach can NEVER \
             wake Done (best_gain is best-FEASIBLE)"
        );

        let clear = [[-2.5_f32, -0.5, 0.0]];
        let sel = select_first_feasible_candidate(
            &clear,
            &[400],
            &state.pheromones,
            0,
            state.config.swarm_penalty,
            state.grid.resolution(),
            &state.grid,
            drone,
        );
        assert_eq!(sel, Some((0, 400)), "the clear candidate is feasible");
        let (idx, gain) = sel.unwrap();
        let emitted = state.update_and_select_target(drone, Some(clear[idx]), gain);
        assert_eq!(state.mode, Mode::Local, "wake-2 fired");
        assert_eq!(state.low_gain_streak, 0, "streak 0 on every wake cycle");
        assert!(
            (emitted[0] - clear[0][0]).abs() < 1e-6 && (emitted[1] - clear[0][1]).abs() < 1e-6,
            "the wake cycle emits the LOCAL candidate (got {emitted:?})"
        );
    }

    #[test]
    fn test_done_hover_drift_follows_drone_with_held_yaw() {
        let mut state = make_state(PlannerConfig {
            gain_threshold: 50,
            hysteresis_k: 3,
            ..PlannerConfig::default()
        });
        let held_yaw = 2.4_f32;
        state.last_target = [0.0, 0.0, 0.0, held_yaw];
        for _ in 0..3 {
            let _ = state.update_and_select_target([0.0, 0.0, 0.0], None, 0);
        }
        assert_eq!(state.mode, Mode::Done, "precondition: in Done");

        let poses = [
            [0.3_f32, -0.1, 0.55],
            [0.7, 0.2, 0.6],
            [1.1, 0.6, 0.62],
            [0.9, 0.9, 0.58],
        ];
        for (i, p) in poses.iter().enumerate() {
            let emitted = state.update_and_select_target(*p, Some([3.0, 1.0, 0.5]), 10);
            assert_eq!(state.mode, Mode::Done, "cycle {i}: stays Done");
            assert_eq!(
                emitted,
                [p[0], p[1], p[2], held_yaw],
                "cycle {i}: the hover must equal THIS cycle's drone_pos \
                 exactly, with yaw Y — never the entry-time pose, never \
                 the candidate, never yaw 0.0"
            );
        }
    }

    #[test]
    fn test_retired_only_store_enters_done_with_counts_not_completion() {
        let mut state = make_state(PlannerConfig {
            gain_threshold: 50,
            hysteresis_k: 3,
            node_spacing: 4.0,
            edge_max_length: 7.0,
            cluster_min: 10,
            ..PlannerConfig::default()
        });
        state.last_target = [0.0, 0.0, 0.0, 0.6];
        let id = carve_column_cluster(&mut state, 5.0, 0.0, 1.5);
        for _ in 0..state.config.max_cluster_visits {
            assert!(state.frontiers.record_arrival(id));
        }
        assert!(state.frontiers.is_alive(id), "retired but ALIVE");
        mark_free(&mut state, [0.0, 0.0, 0.0]);
        mark_free(&mut state, [5.0, 0.0, 0.0]);
        let _ = state
            .graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &state.grid)
            .unwrap();
        let _ = state
            .graph
            .insert_node_if_needed([5.0, 0.0, 0.0], &state.grid)
            .unwrap();

        for _ in 0..3 {
            let _ = state.update_and_select_target([0.0, 0.0, 0.0], Some([2.0, 3.0, 0.0]), 10);
        }
        assert_eq!(
            state.mode,
            Mode::Done,
            "an all-retired store must enter Done (STORE property) — \
             never Unroutable"
        );
        assert_eq!(
            live_retired_counts(&state.frontiers, state.config.max_cluster_visits),
            (1, 1),
            "OVERLAPPING counts: a retired-only store reads (1, 1) — \
             retired > 0 exposed, NOT completion evidence"
        );

        for cycle in 0..3 {
            let _ = state.update_and_select_target([0.0, 0.0, 0.0], Some([2.0, 3.0, 0.0]), 10);
            assert_eq!(state.mode, Mode::Done, "cycle {cycle}: Done persists");
            assert_eq!(
                live_retired_counts(&state.frontiers, state.config.max_cluster_visits),
                (1, 1),
                "cycle {cycle}: live == retired throughout a full Done cycle"
            );
        }

        occlude_column_cell(&mut state, 5.0, 0.0, 1.5, -0.2);
        assert!(
            !state.frontiers.is_alive(id),
            "the retired cluster dissolved"
        );
        let _ = state.update_and_select_target([0.0, 0.0, 0.0], Some([2.0, 3.0, 0.0]), 10);
        assert_eq!(
            state.mode,
            Mode::Done,
            "a count change without a live-unretired mint never wakes"
        );
        assert_eq!(
            live_retired_counts(&state.frontiers, state.config.max_cluster_visits),
            (0, 0),
            "post-dissolution counts read (0, 0)"
        );
    }

    #[test]
    fn test_get_mode_and_path_reports_done_as_mode_2() {
        let _g = test_guard();
        shutdown();
        assert_eq!(init(0, 0.5, 30.0), 0);
        {
            let mut guard = PLANNER_STATE.lock().unwrap();
            let state = guard.as_mut().expect("init just succeeded");
            state.mode = Mode::Done;
            state.low_gain_streak = 7;
            state.global_path = None;
            state.global_cluster = None;
            state.global_goal = None;
        }
        let mut path_buf = vec![0.0f32; 30];
        let mut mode = 99u8;
        let mut streak = 99u32;
        assert_eq!(
            get_mode_and_path(&mut path_buf, &mut mode, &mut streak),
            Some(0),
            "path is None in Done → zero waypoints written"
        );
        assert_eq!(mode, 2, "Done must report mode_out == 2 over the FFI");
        assert_eq!(streak, 7, "streak_out is a pure projection of PlannerState");
        shutdown();
    }
}
