// SPDX-License-Identifier: Apache-2.0
// Core planning logic: candidate scoring, global graph routing, swarm coordination.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt;
use std::sync::Mutex;

use crate::cuda_bridge;
use crate::frontier::{FrontierCluster, FrontierSet, GVox, LEDGER_MATCH_M};
use crate::graph::{NodeId, TopologicalGraph};
use crate::gridpath::Via;
use crate::residue::{
    held_targets, subset_of, targets as residue_targets, weakened_counted, weakened_units,
    witness_counts, witness_needs_front, DoubtReason, Meter, ProofJob, ResiduePolicy, ResidueProof,
    ResidueVerdict, WeakScan, Witness, RESIDUE_RANGE_M, RESIDUE_RAY_BUDGET,
};
use crate::sampler::{sample_candidates, Pcg32};
use crate::swarm::{
    DroneId, GraphNodeMessage, IntentMessage, PeerGraphNodes, PheromoneEntry, PheromoneMap,
    SwarmState, Timestamp,
};
use crate::voxel_grid::{
    CorridorPolicy, CorridorReach, DirtyBox, VoxelGrid, CORRIDOR_CLEARANCE_MAX_CELLS,
    CORRIDOR_NON_FINITE_BLOCK, FREE,
};

const DEFAULT_DIM_X: usize = 100;
const DEFAULT_DIM_Y: usize = 100;
const DEFAULT_DIM_Z: usize = 50;
const DEFAULT_RESOLUTION: f32 = 0.2;
/// Fraction of the window xy extent; derived for a 2.0 m/s pilot, re-derive if faster.
const RECENTER_MARGIN_XY: f32 = 0.3;
const RECENTER_MARGIN_Z: f32 = 0.2;
/// Selections of one cluster since its last arrival before it is skipped for its lifetime.
const RESELECT_CAP: u32 = 3;
/// Final-approach re-selections per lineage not counted toward RESELECT_CAP.
const RESELECT_EXIT_CAP: u32 = 2;
const SKIP_RETIRE_RANKS: u32 = 10;
/// Times a cluster retired for a routing reason may be revived once routable again.
const REVIVE_CAP: u8 = 3;
const ANCHOR_NODE_CAP: usize = 8;
const FALLBACK_WALKS_PER_NODE: usize = 4;
const FALLBACK_WALK_BUDGET: usize = ANCHOR_NODE_CAP * FALLBACK_WALKS_PER_NODE;
const GOAL_WALK_BUDGET: usize = 72;
const VIEW_LOS_NODES: usize = 2 * ANCHOR_NODE_CAP;
const ARRIVAL_DWELL_NS: Timestamp = 2_000_000_000;
/// Route-entry cost per radian of turn: pilot max_velocity over max_yaw_rate, m/rad.
const RSTART_TURN_M_PER_RAD: f32 = 2.0;

/// Candidates within this 3D distance (inclusive) of a suppressed target are excluded.
const RING_RADIUS_M: f32 = 1.0;
const RING_TTL_NS: Timestamp = 10_000_000_000;
const RING_CAP: usize = 32;
/// A commitment stalls unless its distance improves this much within STALL_WINDOW_NS.
const STALL_PROGRESS_M: f32 = 0.10;
const STALL_WINDOW_NS: Timestamp = 3_000_000_000;
const STALL_ABANDON_CAP: u32 = 3;
/// Below this xy distance there is no bearing; matches the pilot's HEADING_GATE_MIN_XY_M.
const HEADING_MIN_XY_M: f32 = 0.3;
/// Matches the pilot's HEADING_GATE_MAX_DEG so both refuse the same inputs.
const HEADING_GATE_MAX_DEG: f64 = 180.0;
const LIFTOFF_XY_M: f32 = 0.5;
const REFUSAL_MATCH_VOXELS: f32 = 1.0;

const ROUTE_SKIP_TTL_NS: Timestamp = RING_TTL_NS;
/// Caps the pivot pause per emission: the vehicle never turns to a refused target.
const PIVOT_PAUSE_CAP_NS: Timestamp = STALL_WINDOW_NS;

const MARGIN_WAIT_NS: Timestamp = STALL_WINDOW_NS;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MarginWait {
    node: NodeId,
    since: Timestamp,
    cycles: u32,
    lapsed: bool,
}

/// Stop model lag (s): age of the planned pose when the pilot reads the emission.
const TURNSTOP_LATENCY_S: f32 = 0.41;
/// Stop model PX4 trail (s): the vehicle lags the setpoint by this times its speed.
const TURNSTOP_TRAIL_S: f32 = 0.95;
const TURNSTOP_VELOCITY_MAX_GAP_NS: Timestamp = 1_000_000_000;
const BRAKE_RELEASE_MPS: f32 = 0.3;
const BRAKE_MAX_NS: Timestamp = 4_000_000_000;
const BRAKE_TURN_MPS: f32 = 1.0;
const BRAKE_TURN_DEG: f64 = 90.0;
const START_REVERSAL_DEG: f64 = 120.0;

#[derive(Debug, Clone, Copy, PartialEq)]
struct StopPoint {
    at: [f32; 3],
    speed: f32,
    offset: f32,
}

fn pose_velocity(
    prev: Option<([f32; 3], Timestamp)>,
    pos: [f32; 3],
    now: Timestamp,
) -> Option<[f32; 3]> {
    let (p0, t0) = prev?;
    if now <= t0 || now - t0 > TURNSTOP_VELOCITY_MAX_GAP_NS {
        return None;
    }
    let dt = (now - t0) as f64 * 1e-9;
    let v = [0, 1, 2].map(|k| ((f64::from(pos[k]) - f64::from(p0[k])) / dt) as f32);
    v.iter().all(|c| c.is_finite()).then_some(v)
}

fn stop_point(pos: [f32; 3], vel: Option<[f32; 3]>, decel: f32) -> Option<StopPoint> {
    let v = vel?;
    let speed = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let offset = speed * (TURNSTOP_LATENCY_S + TURNSTOP_TRAIL_S) + speed * speed / (2.0 * decel);
    if !(speed.is_finite() && offset.is_finite()) || speed <= BRAKE_RELEASE_MPS {
        return None;
    }
    let at = [0, 1, 2].map(|k| pos[k] + v[k] / speed * offset);
    Some(StopPoint { at, speed, offset })
}

fn stop_block(
    grid: &VoxelGrid,
    stop: Option<StopPoint>,
    to: [f32; 3],
    policy: CorridorPolicy,
) -> Option<[i32; 3]> {
    stop.and_then(|s| grid.corridor_first_block(s.at, to, policy))
}

fn motion_turn(vel: Option<[f32; 3]>, from: [f32; 3], to: [f32; 3]) -> Option<(f32, f64)> {
    let v = vel?;
    let speed = f64::from(v[0]).hypot(f64::from(v[1]));
    if below_heading_min_xy(from, to) || !(speed.is_finite() && speed > 0.0) {
        return None;
    }
    let (dx, dy) = (
        f64::from(to[0]) - f64::from(from[0]),
        f64::from(to[1]) - f64::from(from[1]),
    );
    let turn = principal_turn(dy.atan2(dx) - f64::from(v[1]).atan2(f64::from(v[0])));
    turn.is_finite()
        .then_some((speed as f32, turn.to_degrees()))
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum BrakeWhy {
    Refused { cell: [i32; 3], stop: StopPoint },
    Turn,
    Reversal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BrakeHead {
    Node(NodeId),
    Waypoint(usize),
    Goal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BrakeSource {
    Pop,
    RouteStart,
    NewHead,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Brake {
    since: Timestamp,
    cycles: u32,
    last: Option<[f32; 3]>,
    stall: Option<GlobalStall>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Dwell {
    cluster: u64,
    goal: [f32; 3],
    since: Timestamp,
    cycles: u32,
    at_selection: bool,
    hover_logged: bool,
    facing_since: Option<Timestamp>,
    yaw_cycles: u32,
    seen_cycles: u32,
    face_yaw: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DwellEnd {
    Visit,
    Dissolved,
    Unseen,
    Labelled,
}

/// Half the camera's horizontal field of view, so the centroid is in the image.
const DWELL_FACING_DEG: f64 = 36.0;
/// Extra time to turn and face the cluster: pi at the pilot's 1.0 rad/s yaw rate.
const DWELL_TURN_BOUND_NS: Timestamp = 3_141_592_654;

/// Brake at the pose, not the stop point: the drone then comes to rest at the stop point.
fn brake_target(pos: [f32; 3], band: Option<(f32, f32)>) -> [f32; 3] {
    [pos[0], pos[1], clamp_z_to_flight_band(pos[2], band)]
}

fn head_brake_why(
    grid: &VoxelGrid,
    stop: Option<StopPoint>,
    vel: Option<[f32; 3]>,
    pos: [f32; 3],
    head: [f32; 3],
    policy: CorridorPolicy,
) -> Option<BrakeWhy> {
    if let (Some(s), Some(cell)) = (stop, stop_block(grid, stop, head, policy)) {
        return Some(BrakeWhy::Refused { cell, stop: s });
    }
    motion_turn(vel, pos, head)
        .filter(|&(speed, deg)| speed > BRAKE_TURN_MPS && deg >= BRAKE_TURN_DEG)
        .map(|_| BrakeWhy::Turn)
}

fn start_reversal_why(vel: Option<[f32; 3]>, pos: [f32; 3], start: [f32; 3]) -> Option<BrakeWhy> {
    motion_turn(vel, pos, start)
        .filter(|&(speed, deg)| speed > BRAKE_TURN_MPS && deg >= START_REVERSAL_DEG)
        .map(|_| BrakeWhy::Reversal)
}

/// Per-cluster re-selection counts since the last arrival, for the RESELECT_CAP backstop.
#[derive(Debug, Clone, Default, PartialEq)]
struct Reselect {
    counts: HashMap<u64, u32>,
    uncounted: HashMap<u64, u32>,
    brake_uncounted: HashMap<u64, u32>,
    exit_uncounted: HashMap<u64, u32>,
    last: Option<u64>,
}

impl Reselect {
    fn select(&mut self, id: u64) -> u32 {
        let n = self.counts.entry(id).or_insert(0);
        *n += 1;
        self.last = Some(id);
        *n
    }

    fn select_exempt(&mut self, id: u64) -> Option<u32> {
        let n = self.uncounted.entry(id).or_insert(0);
        if *n >= RESELECT_CAP {
            return None;
        }
        *n += 1;
        self.last = Some(id);
        Some(*n)
    }

    fn select_brake_exempt(&mut self, id: u64) -> Option<u32> {
        let n = self.brake_uncounted.entry(id).or_insert(0);
        if *n >= RESELECT_CAP {
            return None;
        }
        *n += 1;
        self.last = Some(id);
        Some(*n)
    }

    fn select_exit_exempt(&mut self, id: u64) -> Option<u32> {
        let n = self.exit_uncounted.entry(id).or_insert(0);
        if *n >= RESELECT_EXIT_CAP {
            return None;
        }
        *n += 1;
        self.last = Some(id);
        Some(*n)
    }

    fn refund_leave(&mut self, id: u64, arm: LeaveArm) -> Option<(u32, u32)> {
        let n = self.count(id);
        if n == 0 {
            return None;
        }
        let budget = match arm {
            LeaveArm::Bans => &mut self.uncounted,
            LeaveArm::Brake => &mut self.brake_uncounted,
        };
        let u = budget.entry(id).or_insert(0);
        if *u >= RESELECT_CAP {
            return None;
        }
        *u += 1;
        let used = *u;
        self.counts.insert(id, n - 1);
        Some((n - 1, used))
    }

    /// Clears `id`'s counts; the final-approach budget is per lineage, so it is never cleared.
    fn clear(&mut self, id: u64) {
        self.counts.remove(&id);
        self.uncounted.remove(&id);
        self.brake_uncounted.remove(&id);
        if self.last == Some(id) {
            self.last = None;
        }
    }

    /// Moves `from`'s counts to its re-minted successor `to`; taking the max never loosens the cap.
    fn carry(&mut self, from: u64, to: u64) -> u32 {
        if let Some(n) = self.counts.remove(&from) {
            let slot = self.counts.entry(to).or_insert(0);
            *slot = (*slot).max(n);
        }
        if let Some(n) = self.uncounted.remove(&from) {
            let slot = self.uncounted.entry(to).or_insert(0);
            *slot = (*slot).max(n);
        }
        if let Some(n) = self.brake_uncounted.remove(&from) {
            let slot = self.brake_uncounted.entry(to).or_insert(0);
            *slot = (*slot).max(n);
        }
        if let Some(n) = self.exit_uncounted.remove(&from) {
            let slot = self.exit_uncounted.entry(to).or_insert(0);
            *slot = (*slot).max(n);
        }
        if self.last == Some(from) {
            self.last = Some(to);
        }
        self.count(to)
    }

    fn count(&self, id: u64) -> u32 {
        self.counts.get(&id).copied().unwrap_or(0)
    }

    fn retain_alive(&mut self, alive: impl Fn(u64) -> bool) {
        self.counts.retain(|id, _| alive(*id));
        self.uncounted.retain(|id, _| alive(*id));
        self.brake_uncounted.retain(|id, _| alive(*id));
        self.exit_uncounted.retain(|id, _| alive(*id));
        if self.last.is_some_and(|id| !alive(id)) {
            self.last = None;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReselectArm {
    Gref,
    Exit,
    Brake,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LeaveArm {
    Bans,
    Brake,
}

/// No-progress tracker for the current GLOBAL emission, re-anchored on each new emission.
#[derive(Debug, Clone, Copy, PartialEq)]
struct GlobalStall {
    emission: [f32; 3],
    progress: Option<(f32, Timestamp)>,
    pivot_paused: Timestamp,
    last_sample: Timestamp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct StallPause {
    before_liftoff: bool,
    pivoting: bool,
    dwell: bool,
}

/// Pivot pauses are capped: a pause longer than one stall window is not a pivot.
fn bounded_stall_pause(
    pivot_paused: Timestamp,
    interval: Timestamp,
    pause: StallPause,
) -> (bool, Timestamp) {
    if pause.before_liftoff || pause.dwell {
        return (true, pivot_paused);
    }
    if pause.pivoting {
        let accrued = pivot_paused.saturating_add(interval);
        return (accrued <= PIVOT_PAUSE_CAP_NS, accrued);
    }
    (false, pivot_paused)
}

impl GlobalStall {
    fn anchor(emission: [f32; 3], dist: f32, now: Timestamp, pause: StallPause) -> Self {
        GlobalStall {
            emission,
            progress: None,
            pivot_paused: 0,
            last_sample: now,
        }
        .sample(dist, now, pause)
    }

    fn sample(mut self, dist: f32, now: Timestamp, pause: StallPause) -> Self {
        let interval = now.saturating_sub(self.last_sample);
        self.last_sample = now;
        let (paused, accrued) = bounded_stall_pause(self.pivot_paused, interval, pause);
        self.pivot_paused = accrued;
        self.progress = stall_progress_update(self.progress, dist, paused, now);
        self
    }

    fn stalled(&self, now: Timestamp) -> bool {
        stall_expired(self.progress, now)
    }

    /// Excludes the brake interval: the window resumes at its pre-brake age, never fresh.
    fn resumed(mut self, now: Timestamp) -> Self {
        let paused = now.saturating_sub(self.last_sample);
        self.progress = self
            .progress
            .map(|(best, since)| (best, since.saturating_add(paused)));
        self.last_sample = now;
        self
    }
}

/// K_exit = this x the gate's K: leaving GLOBAL needs stronger evidence than entering it.
const GAIN_EXIT_K_MULTIPLE: u32 = 2;
/// Min 3D distance from the arming pose, in node spacings; stops an exit then re-arm in place.
const GAIN_EXIT_DISPLACEMENT_OF_SPACING: f32 = 1.0;

#[derive(Debug, Clone, Copy, PartialEq)]
struct GlobalEpisode {
    armed_at: [f32; 3],
    gain_cycles: u32,
}

impl GlobalEpisode {
    fn armed(pos: [f32; 3]) -> Self {
        GlobalEpisode {
            armed_at: pos,
            gain_cycles: 0,
        }
    }

    fn sample(mut self, best_gain: u32, threshold: u32, dwell: bool) -> Self {
        if !dwell {
            self.gain_cycles = if best_gain >= threshold {
                self.gain_cycles.saturating_add(1)
            } else {
                0
            };
        }
        self
    }

    fn exit_due(&self, pos: [f32; 3], k_exit: u32, min_displacement: f32, dwell: bool) -> bool {
        !dwell && self.gain_cycles >= k_exit && dist3(pos, self.armed_at) >= min_displacement
    }
}

/// A refusal matches the last this-many distinct GLOBAL emissions, so late ones still match.
const GLOBAL_EMISSION_HISTORY: usize = 8;
const GLOBAL_RING_TTL_NS: Timestamp = RING_TTL_NS;
/// Tuples within this many metres per axis are the same emission; nodes are >= 1 m apart.
const BAN_SAME_TUPLE_M: f32 = 0.005;
const BAN_BLOCKED_RETIRE_NS: Timestamp = 60_000_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RefusalClass {
    Transient,
    Final,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct GlobalBan {
    tuple: [f32; 3],
    /// `None` = flight-long ban; else the ring's expiry (cloud-stamp ns).
    until: Option<Timestamp>,
    block: Option<[i32; 3]>,
}

fn same_tuple(a: [f32; 3], b: [f32; 3]) -> bool {
    (0..3).all(|k| (a[k] - b[k]).abs() < BAN_SAME_TUPLE_M)
}

#[derive(Debug, Clone, Default)]
struct BanView {
    tuples: Vec<[f32; 3]>,
    block_cells: Vec<[i32; 3]>,
    keep_out_cells: i32,
    res: f32,
    flight_band: Option<(f32, f32)>,
}

impl BanView {
    fn is_empty(&self) -> bool {
        self.tuples.is_empty()
    }

    fn banned(&self, t: [f32; 3]) -> bool {
        self.tuples.iter().any(|&b| same_tuple(b, t))
    }

    fn node_banned(&self, graph: &TopologicalGraph, id: NodeId) -> bool {
        !self.is_empty()
            && graph.position(id).is_some_and(|p| {
                self.banned([p.x, p.y, clamp_z_to_flight_band(p.z, self.flight_band)])
            })
    }

    fn goal_ok(&self, g: [f32; 3]) -> bool {
        let cell = |p: [f32; 3]| p.map(|v| (v / self.res).floor() as i32);
        let c = cell(g);
        self.tuples.iter().all(|&b| {
            let e = cell(b);
            (0..3).map(|k| (c[k] - e[k]).abs()).max().unwrap_or(0) >= self.keep_out_cells
        })
    }

    fn hop_clear(
        &self,
        grid: &VoxelGrid,
        a: [f32; 3],
        b: [f32; 3],
        policy: CorridorPolicy,
    ) -> bool {
        grid.corridor_clear_avoiding(a, b, policy, &self.block_cells)
    }
}

const REPLACEMENT_RADIUS_M: f32 = 1.5;
/// Cost bound: candidates one replacement search walks before it fails.
const REPLACEMENT_WALK_CAP: usize = 64;
/// Graph-growth bound: replacement nodes one banned node may mint per flight.
const REPLACEMENTS_PER_BAN: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum BridgeEnd {
    Node(NodeId),
    Goal([i32; 3]),
}

/// Failed ranking-bridge searches, so an unchanged map never repeats one.
#[derive(Debug, Clone, Default)]
struct BridgeMemo {
    bans: Vec<GlobalBan>,
    failed: HashMap<(NodeId, NodeId, BridgeEnd), (crate::voxel_grid::DirtyBox, usize)>,
}

impl BridgeMemo {
    fn touch(&mut self, dirty: crate::voxel_grid::DirtyBox) {
        let (lo, hi) = dirty;
        self.failed
            .retain(|_, ((blo, bhi), _)| !(0..3).all(|k| blo[k] <= hi[k] && bhi[k] >= lo[k]));
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum LegEnd {
    Drone([f32; 3]),
    Node(NodeId, [f32; 3]),
    Goal([f32; 3]),
}

impl LegEnd {
    fn pos(self) -> [f32; 3] {
        match self {
            LegEnd::Drone(p) | LegEnd::Node(_, p) | LegEnd::Goal(p) => p,
        }
    }

    fn describe(self) -> String {
        match self {
            LegEnd::Drone(_) => "the drone".to_string(),
            LegEnd::Node(n, _) => format!("node {n}"),
            LegEnd::Goal(_) => "the goal".to_string(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ReplacementPick {
    at: [f32; 3],
    reuse: Option<NodeId>,
    margin: bool,
}

fn replacement_cells(
    banned: [f32; 3],
    grid: &VoxelGrid,
    routing: CorridorPolicy,
    bans: &BanView,
    flight_band: Option<(f32, f32)>,
) -> Vec<[f32; 3]> {
    let res = grid.resolution();
    let centre = banned.map(|v| (v / res).floor() as i32);
    let reach = (REPLACEMENT_RADIUS_M / res).ceil() as i32;
    let mut cells: Vec<(f32, [i32; 3])> = Vec::new();
    for dx in -reach..=reach {
        for dy in -reach..=reach {
            for dz in -reach..=reach {
                let gv = [centre[0] + dx, centre[1] + dy, centre[2] + dz];
                if grid.get_voxel_world(gv) != Some(FREE) {
                    continue;
                }
                let c = gv.map(|v| (v as f32 + 0.5) * res);
                let d = dist3(c, banned);
                if d > REPLACEMENT_RADIUS_M
                    || flight_band.is_some_and(|(lo, hi)| !(lo..=hi).contains(&c[2]))
                    || !bans.goal_ok(c)
                    || grid.occupied_within(gv, routing.clearance_cells, routing.reach)
                {
                    continue;
                }
                cells.push((d, gv));
            }
        }
    }
    cells.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    cells
        .into_iter()
        .map(|(_, gv)| gv.map(|v| (v as f32 + 0.5) * res))
        .collect()
}

/// Spaces candidates `keep_out` cells apart: a nearer cell shares a walked one's fate.
fn replacement_order(
    candidates: impl Iterator<Item = (Option<NodeId>, [f32; 3])>,
    keep_out: i32,
    res: f32,
) -> Vec<(Option<NodeId>, [f32; 3])> {
    let cell = |p: [f32; 3]| p.map(|v| (v / res).floor() as i32);
    let mut out: Vec<(Option<NodeId>, [f32; 3])> = Vec::with_capacity(REPLACEMENT_WALK_CAP);
    let mut taken: Vec<[i32; 3]> = Vec::with_capacity(REPLACEMENT_WALK_CAP);
    for (reuse, at) in candidates {
        if out.len() == REPLACEMENT_WALK_CAP {
            break;
        }
        let c = cell(at);
        if taken
            .iter()
            .any(|t| (0..3).map(|k| (c[k] - t[k]).abs()).max().unwrap_or(0) < keep_out)
        {
            continue;
        }
        taken.push(c);
        out.push((reuse, at));
    }
    out
}

fn replacement_join_clear(
    grid: &VoxelGrid,
    w: [f32; 3],
    p: [f32; 3],
    pilot: CorridorPolicy,
    bans: &BanView,
) -> bool {
    grid.corridor_clear_observed_avoiding(p, w, pilot, &bans.block_cells)
        && grid.corridor_clear_observed_avoiding(w, p, pilot, &bans.block_cells)
}

/// Replacement for a banned node: the first margin-clear candidate, else the first R-clear.
#[allow(clippy::too_many_arguments)]
fn replacement_search(
    banned: [f32; 3],
    prev: LegEnd,
    next: LegEnd,
    joins: &[(NodeId, [f32; 3])],
    existing: &[(NodeId, [f32; 3])],
    may_mint: bool,
    grid: &VoxelGrid,
    graph: &TopologicalGraph,
    pilot: CorridorPolicy,
    routing: CorridorPolicy,
    bans: &BanView,
    flight_band: Option<(f32, f32)>,
) -> Option<ReplacementPick> {
    let legs = |w: [f32; 3], walk: CorridorPolicy, hop: CorridorPolicy| -> bool {
        let observed = |a: [f32; 3], b: [f32; 3]| {
            grid.corridor_clear_observed_avoiding(a, b, walk, &bans.block_cells)
        };
        let end_ok = |end: LegEnd, into_w: bool| match end {
            LegEnd::Drone(d) => into_w && observed(d, w),
            LegEnd::Node(_, p) => observed(p, w) && observed(w, p),
            LegEnd::Goal(g) => !into_w && bans.hop_clear(grid, w, g, hop),
        };
        end_ok(prev, true) && end_ok(next, false)
    };
    let needs_join = !matches!(prev, LegEnd::Node(..)) && !matches!(next, LegEnd::Node(..));
    let joined = |w: [f32; 3]| -> bool {
        !needs_join
            || joins
                .iter()
                .any(|&(_, p)| replacement_join_clear(grid, w, p, pilot, bans))
    };
    let reused = existing
        .iter()
        .filter(|&&(_, p)| dist3(p, banned) <= REPLACEMENT_RADIUS_M && bans.goal_ok(p))
        .map(|&(id, p)| (Some(id), p));
    let minted = may_mint
        .then(|| replacement_cells(banned, grid, routing, bans, flight_band))
        .into_iter()
        .flatten()
        .map(|c| (None, c));
    let order = replacement_order(reused.chain(minted), bans.keep_out_cells, bans.res);
    let (margin_walk, margin_hop) = (graph.margin_policy(pilot), graph.margin_policy(routing));
    let mut r_pick: Option<ReplacementPick> = None;
    for (reuse, at) in order {
        let margin = if r_pick.is_none() {
            if !legs(at, pilot, routing) || !joined(at) {
                continue;
            }
            r_pick = Some(ReplacementPick {
                at,
                reuse,
                margin: false,
            });
            legs(at, margin_walk, margin_hop)
        } else {
            legs(at, margin_walk, margin_hop) && joined(at)
        };
        if margin {
            return Some(ReplacementPick {
                at,
                reuse,
                margin: true,
            });
        }
    }
    r_pick
}

#[allow(clippy::too_many_arguments)]
fn format_replacement_line(
    banned: NodeId,
    w: NodeId,
    pick: &ReplacementPick,
    dist_m: f32,
    site: &str,
    prev: LegEnd,
    next: LegEnd,
    cell: [i32; 3],
    joined: &[NodeId],
) -> String {
    let joined = match joined {
        [] => String::new(),
        [n] => format!("; joined to node {n}"),
        ns => format!(
            "; joined to nodes {}",
            ns.iter()
                .map(|n| n.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    format!(
        "[AETHER] GLOBAL: banned node {banned} replaced by node {w} at ({:.2}, {:.2}, {:.2}) ({}, {}, \
         {dist_m:.2} m from it) in {site} — its pass-through leg {} → {} is refused (first blocking \
         cell ({}, {}, {})){joined}",
        pick.at[0],
        pick.at[1],
        pick.at[2],
        if pick.reuse.is_some() {
            "reused"
        } else {
            "minted"
        },
        if pick.margin {
            "legs clear R+1"
        } else {
            "legs clear R only"
        },
        prev.describe(),
        next.describe(),
        cell[0],
        cell[1],
        cell[2]
    )
}

fn reselect_exempt(causes: &[InvalidationCause], route_cluster: Option<u64>) -> Option<u64> {
    let only_bans = !causes.is_empty()
        && causes.iter().all(|c| {
            matches!(
                c,
                InvalidationCause::Banned { .. }
                    | InvalidationCause::Forced(ForcedKind::Ban | ForcedKind::Ring)
            )
        });
    route_cluster.filter(|_| only_bans)
}

fn reselect_exit_exempt(causes: &[InvalidationCause], route_cluster: Option<u64>) -> Option<u64> {
    let only_final_approach = !causes.is_empty()
        && causes.iter().all(|c| {
            matches!(
                c,
                InvalidationCause::Blocked {
                    row: RouteBlock::FinalHop { .. } | RouteBlock::ApproachLeg { .. },
                    ..
                } | InvalidationCause::Banned {
                    flight: true,
                    on: BanOn::Goal | BanOn::Via(_),
                    ..
                }
            )
        });
    route_cluster.filter(|_| only_final_approach)
}

fn format_exit_reselect_uncounted_line(cluster: u64, count: u32, uncounted: u32) -> String {
    format!(
        "[AETHER] GLOBAL: final-approach re-selection of cluster {cluster} not counted toward \
         RESELECT_CAP — a re-route caused only by a final-approach geometry discovery re-selected \
         the route's own cluster ({count} of {RESELECT_CAP} selections since its last arrival; \
         {uncounted} of {RESELECT_EXIT_CAP} uncounted in its lineage)"
    )
}

fn format_exit_reselect_spent_line(cluster: u64, count: u32) -> String {
    format!(
        "[AETHER] GLOBAL: final-approach re-selection of cluster {cluster} counted toward \
         RESELECT_CAP — its lineage's {RESELECT_EXIT_CAP} uncounted final-approach re-selections \
         are spent ({count} of {RESELECT_CAP} selections since its last arrival)"
    )
}

fn format_reselect_uncounted_line(cluster: u64, count: u32, uncounted: u32) -> String {
    format!(
        "[AETHER] GLOBAL: re-selection of cluster {cluster} not counted toward RESELECT_CAP — a \
         re-route forced only by bans / rings re-selected the route's own cluster ({count} of \
         {RESELECT_CAP} selections since its last arrival; {uncounted} of {RESELECT_CAP} uncounted)"
    )
}

fn format_reselect_spent_line(cluster: u64, count: u32) -> String {
    format!(
        "[AETHER] GLOBAL: re-selection of cluster {cluster} counted toward RESELECT_CAP — its \
         {RESELECT_CAP} uncounted ban / ring re-selections / leave refunds since its last arrival \
         are spent ({count} of {RESELECT_CAP} selections since its last arrival)"
    )
}

fn format_brake_reselect_uncounted_line(cluster: u64, count: u32, uncounted: u32) -> String {
    format!(
        "[AETHER] GLOBAL: brake re-selection of cluster {cluster} not counted toward RESELECT_CAP \
         — the brake before a turn re-selected the route's own cluster ({count} of {RESELECT_CAP} \
         selections since its last arrival; {uncounted} of {RESELECT_CAP} uncounted)"
    )
}

fn format_leave_refund_line(
    cluster: u64,
    arm: LeaveArm,
    to: Option<u64>,
    count: u32,
    uncounted: u32,
) -> String {
    let why = match arm {
        LeaveArm::Brake => "a brake before a turn",
        LeaveArm::Bans => "bans / rings",
    };
    let to = to.map_or_else(
        || "read Unroutable".to_string(),
        |y| format!("selected cluster {y}"),
    );
    format!(
        "[AETHER] GLOBAL: leave of cluster {cluster} refunded — a re-selection forced only by {why} \
         {to}; its last counted selection toward RESELECT_CAP is refunded ({count} of \
         {RESELECT_CAP} selections since its last arrival; {uncounted} of {RESELECT_CAP} uncounted)"
    )
}

fn format_brake_reselect_spent_line(cluster: u64, count: u32) -> String {
    format!(
        "[AETHER] GLOBAL: brake re-selection of cluster {cluster} counted toward RESELECT_CAP — its \
         {RESELECT_CAP} uncounted brake re-selections / leave refunds since its last arrival are \
         spent ({count} of {RESELECT_CAP} selections since its last arrival)"
    )
}

fn format_brake_line(
    speed: f32,
    head: BrakeHead,
    at: [f32; 3],
    source: BrakeSource,
    turn: Option<f64>,
    why: BrakeWhy,
    target: [f32; 3],
) -> String {
    let head = match head {
        BrakeHead::Node(n) => n.to_string(),
        BrakeHead::Waypoint(k) => format!("waypoint {k}"),
        BrakeHead::Goal => "goal".to_string(),
    };
    let source = match source {
        BrakeSource::Pop => "pop",
        BrakeSource::RouteStart => "route start",
        BrakeSource::NewHead => "new head",
    };
    let turn = turn.map_or_else(
        || "no bearing".to_string(),
        |d| format!("{d:.0} deg off the motion"),
    );
    let why = match why {
        BrakeWhy::Refused { cell, stop } => format!(
            "its leg is corridor-blocked at cell ({}, {}, {}) from the stop point ({:.2}, {:.2}, \
             {:.2}) ({:.2} m ahead)",
            cell[0], cell[1], cell[2], stop.at[0], stop.at[1], stop.at[2], stop.offset
        ),
        BrakeWhy::Turn => format!(
            "its bearing is >= {BRAKE_TURN_DEG:.0} deg off the motion above {BRAKE_TURN_MPS:.1} m/s"
        ),
        BrakeWhy::Reversal => format!(
            "a route start >= {START_REVERSAL_DEG:.0} deg off the motion is never installed above \
             {BRAKE_TURN_MPS:.1} m/s"
        ),
    };
    format!(
        "[AETHER] GLOBAL: braking before turn (v={speed:.2} m/s, head {head} at ({:.2}, {:.2}, \
         {:.2}), {source}, {turn}) — {why}; brake target ({:.2}, {:.2}, {:.2}) held while v > \
         {BRAKE_RELEASE_MPS:.2} m/s (at most {:.1} s), then the route is re-selected from the \
         near-stationary pose",
        at[0],
        at[1],
        at[2],
        target[0],
        target[1],
        target[2],
        BRAKE_MAX_NS as f64 * 1e-9
    )
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum BrakeRelease {
    Slowed(f32),
    Bound(f32),
    /// Time bound reached with no velocity reading; a missing reading never releases early.
    NoVelocity,
}

fn format_brake_release_line(cycles: u32, waited: Timestamp, why: BrakeRelease) -> String {
    let why = match why {
        BrakeRelease::Slowed(v) => format!("v={v:.2} m/s <= {BRAKE_RELEASE_MPS:.2} m/s"),
        BrakeRelease::Bound(v) => format!(
            "the {:.1} s bound (v={v:.2} m/s)",
            BRAKE_MAX_NS as f64 * 1e-9
        ),
        BrakeRelease::NoVelocity => format!(
            "the {:.1} s bound (no velocity reading)",
            BRAKE_MAX_NS as f64 * 1e-9
        ),
    };
    format!(
        "[AETHER] GLOBAL: brake released after {cycles} cycles ({:.2} s) — {why}; re-selecting \
         from the near-stationary pose",
        waited as f64 * 1e-9
    )
}

/// Metres (3D, inclusive) between approaches for a live cluster to succeed a dead target.
const SUCCESSOR_M: f32 = 1.5;
/// Metres between centroids for a pure id re-mint, whose approach may jump between arms.
const SUCCESSOR_CENTROID_M: f32 = 0.6;

#[derive(Debug, Clone, Copy, PartialEq)]
struct TargetRef {
    id: u64,
    approach: [f32; 3],
    centroid: [f32; 3],
}

impl TargetRef {
    fn of(c: &FrontierCluster) -> Self {
        TargetRef {
            id: c.id,
            approach: c.approach,
            centroid: c.centroid,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct SuccessorCandidate {
    id: u64,
    approach: [f32; 3],
    d_approach: f32,
    d_centroid: f32,
}

fn successor_candidates(
    old: &TargetRef,
    clusters: &[FrontierCluster],
    eligible: impl Fn(&FrontierCluster) -> bool,
) -> Vec<SuccessorCandidate> {
    let mut out: Vec<SuccessorCandidate> = clusters
        .iter()
        .filter(|c| c.id != old.id && eligible(c))
        .map(|c| SuccessorCandidate {
            id: c.id,
            approach: c.approach,
            d_approach: dist3(c.approach, old.approach),
            d_centroid: dist3(c.centroid, old.centroid),
        })
        .filter(|s| s.d_approach <= SUCCESSOR_M || s.d_centroid <= SUCCESSOR_CENTROID_M)
        .collect();
    out.sort_by(|a, b| {
        a.d_approach
            .total_cmp(&b.d_approach)
            .then(a.d_centroid.total_cmp(&b.d_centroid))
            .then(a.id.cmp(&b.id))
    });
    out
}

#[allow(clippy::too_many_arguments)]
fn origin_goal_for(
    origin: [f32; 3],
    target: GoalTarget<'_>,
    grid: &VoxelGrid,
    rank: RankPolicy,
    bans: &BanView,
    margin: CorridorPolicy,
    grid_on: bool,
) -> Option<([f32; 3], GoalKind, Option<Via>)> {
    // The origin is no graph node: its id is never read back.
    let one = [(NodeId::MAX, origin)];
    let view_nodes = |p: [f32; 3]| -> ViewNodes {
        if grid.line_of_sight_reach(origin, p, rank.corridor.reach) {
            one.to_vec()
        } else {
            Vec::new()
        }
    };
    let (pick, _, via, _) = goal_search(
        target,
        &one,
        &one,
        view_nodes,
        |p| dist3(p, origin),
        grid_on.then_some(one.as_slice()),
        grid,
        rank,
        bans,
        margin,
        &mut crate::gridpath::Cache::default(),
    );
    pick.map(|(_, g, k)| (g, k, via))
}

#[derive(Debug, Clone, Copy)]
struct GoalTarget<'a> {
    approach: [f32; 3],
    view: Option<([f32; 3], &'a [GVox])>,
    /// Members for the visibility bar; apart from `view` so dropping viewpoints keeps the bar.
    vis: Option<&'a [GVox]>,
}

impl<'a> GoalTarget<'a> {
    fn of(c: &'a FrontierCluster) -> Self {
        GoalTarget {
            approach: c.approach,
            view: Some((c.centroid, c.cells.as_slice())),
            vis: Some(c.cells.as_slice()),
        }
    }

    fn approach_only(approach: [f32; 3]) -> Self {
        GoalTarget {
            approach,
            view: None,
            vis: None,
        }
    }

    fn without_viewpoints(self) -> Self {
        GoalTarget { view: None, ..self }
    }
}

type ViewNodes = Vec<(NodeId, [f32; 3])>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GoalKind {
    Approach,
    Fallback,
    Viewpoint,
}

type GoalPick = Option<(NodeId, [f32; 3], GoalKind)>;

struct HopJudge<'g> {
    grid: &'g VoxelGrid,
    bans: &'g BanView,
    rule: CorridorPolicy,
    margin: CorridorPolicy,
    walks: usize,
    r_pick: GoalPick,
}

/// Keeps a goal only if a camera in its cell sees at least half the sampled members.
struct GoalVis<'g> {
    grid: &'g VoxelGrid,
    members: Option<Vec<GVox>>,
    reach: CorridorReach,
    memo: HashMap<GVox, bool>,
}

impl<'g> GoalVis<'g> {
    fn new(grid: &'g VoxelGrid, target: GoalTarget<'_>, rank: RankPolicy) -> Self {
        #[cfg(test)]
        let on = !(rank.vis_off || rank.parent_goal_rule || rank.gridpath_off);
        #[cfg(not(test))]
        let on = true;
        GoalVis {
            grid,
            members: target
                .vis
                .filter(|_| on)
                .map(crate::viewpoint::sample_members)
                .filter(|m| !m.is_empty()),
            reach: rank.corridor.reach,
            memo: HashMap::new(),
        }
    }

    fn sees(&mut self, p: [f32; 3]) -> bool {
        let Some(members) = self.members.as_deref() else {
            return true;
        };
        let res = self.grid.resolution();
        let cell = p.map(|v| (v / res).floor() as i32);
        let (grid, reach) = (self.grid, self.reach);
        *self.memo.entry(cell).or_insert_with(|| {
            #[cfg(test)]
            VIS_SCORED.with(|n| n.set(n.get() + 1));
            crate::viewpoint::goal_sees(grid, cell, members, reach).is_some()
        })
    }
}

struct SeeingFallbacks<'f> {
    all: &'f [[f32; 3]],
    next: usize,
    kept: Vec<[f32; 3]>,
}

impl SeeingFallbacks<'_> {
    fn get(&mut self, i: usize, vis: &mut GoalVis<'_>) -> Option<[f32; 3]> {
        while self.kept.len() <= i && self.next < self.all.len() {
            let c = self.all[self.next];
            self.next += 1;
            if vis.sees(c) {
                self.kept.push(c);
            }
        }
        self.kept.get(i).copied()
    }
}

impl HopJudge<'_> {
    fn judge(&mut self, id: NodeId, pos: [f32; 3], goal: [f32; 3], kind: GoalKind) -> GoalPick {
        self.walks += 1;
        if self.r_pick.is_none() {
            if !self.bans.hop_clear(self.grid, pos, goal, self.rule) {
                return None;
            }
            self.r_pick = Some((id, goal, kind));
        }
        self.bans
            .hop_clear(self.grid, pos, goal, self.margin)
            .then_some((id, goal, kind))
    }
}

/// Finds a cluster's goal; returns (pick, first rule-clear pick, grid-path via, deferred).
#[allow(clippy::too_many_arguments)]
fn goal_search(
    target: GoalTarget<'_>,
    pass_a: &[(NodeId, [f32; 3])],
    pass_b: &[(NodeId, [f32; 3])],
    view_nodes: impl Fn([f32; 3]) -> ViewNodes,
    nearest_node: impl Fn([f32; 3]) -> f32,
    grid_anchors: Option<&[(NodeId, [f32; 3])]>,
    grid: &VoxelGrid,
    rank: RankPolicy,
    bans: &BanView,
    margin: CorridorPolicy,
    cache: &mut crate::gridpath::Cache,
) -> (GoalPick, GoalPick, Option<Via>, bool) {
    let mut j = HopJudge {
        grid,
        bans,
        rule: rank.corridor,
        margin,
        walks: 0,
        r_pick: None,
    };
    #[cfg(test)]
    let grid_anchors = grid_anchors.filter(|_| !rank.gridpath_off);
    let mut via: Option<Via> = None;
    // A deferred grid-path pass ends the search: no answer, so viewpoints never pre-empt it.
    let mut deferred = false;
    let mut b_walks = 0;
    let mut vis = GoalVis::new(grid, target, rank);
    let pick = 'search: {
        let approach_ok = bans.goal_ok(target.approach) && vis.sees(target.approach);
        if approach_ok {
            for &(id, pos) in pass_a.iter().take(ANCHOR_NODE_CAP) {
                if let Some(p) = j.judge(id, pos, target.approach, GoalKind::Approach) {
                    break 'search Some(p);
                }
            }
        }
        let fallbacks: Vec<[f32; 3]> = fallback_cells(target.approach, grid, rank)
            .into_iter()
            .filter(|&c| bans.goal_ok(c))
            .collect();
        let mut seeing = SeeingFallbacks {
            all: &fallbacks,
            next: 0,
            kept: Vec::new(),
        };
        let b_start = j.walks;
        for &(id, pos) in pass_b.iter().take(ANCHOR_NODE_CAP) {
            for k in 0..FALLBACK_WALKS_PER_NODE {
                let Some(cell) = seeing.get(k, &mut vis) else {
                    break;
                };
                if let Some(p) = j.judge(id, pos, cell, GoalKind::Fallback) {
                    b_walks = j.walks - b_start;
                    break 'search Some(p);
                }
            }
        }
        b_walks = j.walks - b_start;
        if j.r_pick.is_some() {
            break 'search j.r_pick;
        }
        #[cfg(test)]
        if rank.parent_goal_rule {
            break 'search None;
        }
        // Skip when pass_b is empty, so no fallback's visibility is scored with no node to judge.
        let mut k = FALLBACK_WALKS_PER_NODE;
        'b_prime: while !pass_b.is_empty() && j.walks - b_start < FALLBACK_WALK_BUDGET {
            let Some(cell) = seeing.get(k, &mut vis) else {
                break;
            };
            k += 1;
            for &(id, pos) in pass_b.iter().take(ANCHOR_NODE_CAP) {
                if j.walks - b_start >= FALLBACK_WALK_BUDGET {
                    break 'b_prime;
                }
                if let Some(p) = j.judge(id, pos, cell, GoalKind::Fallback) {
                    b_walks = j.walks - b_start;
                    break 'search Some(p);
                }
            }
        }
        b_walks = j.walks - b_start;
        if j.r_pick.is_some() {
            break 'search j.r_pick;
        }
        // gridpath::find searches only the first target's layer, so list only fallbacks on it.
        if let Some(anchors) = grid_anchors {
            let mut targets: Vec<([f32; 3], GoalKind)> = Vec::new();
            if approach_ok {
                targets.push((target.approach, GoalKind::Approach));
            }
            let first = targets
                .first()
                .map(|t| t.0)
                .or_else(|| seeing.get(0, &mut vis));
            if let Some(first) = first {
                let res = grid.resolution();
                let layer = |p: [f32; 3]| (p[2] / res).floor() as i32;
                let z = layer(first);
                for &c in &fallbacks {
                    if layer(c) == z && vis.sees(c) {
                        targets.push((c, GoalKind::Fallback));
                    }
                }
            }
            match grid_pick(anchors, &targets, grid, rank, bans, margin, cache) {
                GridPick::Found(id, goal, kind, v) => {
                    via = Some(v);
                    break 'search Some((id, goal, kind));
                }
                GridPick::Deferred => {
                    deferred = true;
                    break 'search None;
                }
                GridPick::NoPath => {}
            }
        }
        let Some((centroid, cells)) = target.view else {
            break 'search None;
        };
        let tried = crate::viewpoint::tried_viewpoints(
            centroid,
            cells,
            grid,
            rank.corridor.clearance_cells,
            rank.corridor.reach,
            rank.flight_band,
            &nearest_node,
            |p| bans.goal_ok(p),
            crate::viewpoint::VIEW_POINTS_MAX,
        );
        'c: for vp in &tried {
            for (id, pos) in view_nodes(vp.pos) {
                if j.walks >= GOAL_WALK_BUDGET {
                    break 'c;
                }
                if let Some(p) = j.judge(id, pos, vp.pos, GoalKind::Viewpoint) {
                    break 'search Some(p);
                }
            }
        }
        if j.r_pick.is_some() {
            break 'search j.r_pick;
        }
        if let Some(anchors) = grid_anchors {
            let targets: Vec<([f32; 3], GoalKind)> = tried
                .iter()
                .map(|vp| (vp.pos, GoalKind::Viewpoint))
                .collect();
            match grid_pick(anchors, &targets, grid, rank, bans, margin, cache) {
                GridPick::Found(id, goal, kind, v) => {
                    via = Some(v);
                    break 'search Some((id, goal, kind));
                }
                GridPick::Deferred => deferred = true,
                GridPick::NoPath => {}
            }
        }
        None
    };
    #[cfg(test)]
    S38_LAST_WALKS.with(|w| w.set((j.walks, b_walks)));
    let _ = b_walks;
    (pick, j.r_pick, via, deferred)
}

#[allow(clippy::too_many_arguments)]
fn grid_pick(
    anchors: &[(NodeId, [f32; 3])],
    targets: &[([f32; 3], GoalKind)],
    grid: &VoxelGrid,
    rank: RankPolicy,
    bans: &BanView,
    margin: CorridorPolicy,
    cache: &mut crate::gridpath::Cache,
) -> GridPick {
    if targets.is_empty() || anchors.is_empty() {
        return GridPick::NoPath;
    }
    let q = crate::gridpath::Query {
        grid,
        rule: rank.corridor,
        margin,
        flight_band: rank.flight_band,
        blocks: &bans.block_cells,
    };
    let pts: Vec<[f32; 3]> = anchors.iter().map(|a| a.1).collect();
    let tg: Vec<[f32; 3]> = targets.iter().map(|t| t.0).collect();
    #[cfg(test)]
    let t0 = std::time::Instant::now();
    let found = crate::gridpath::find_cached(&q, &pts, &tg, |w| bans.goal_ok(w), cache);
    #[cfg(test)]
    GP_CALL_MS.with(|v| v.borrow_mut().push(t0.elapsed().as_secs_f64() * 1e3));
    match found {
        crate::gridpath::Outcome::Found(p) => {
            let (goal, kind) = targets[p.target];
            GridPick::Found(anchors[p.anchor].0, goal, kind, p.via)
        }
        crate::gridpath::Outcome::NoPath => GridPick::NoPath,
        crate::gridpath::Outcome::Deferred => GridPick::Deferred,
    }
}

enum GridPick {
    /// The final approach: (anchor, goal, the goal's pass, its waypoints).
    Found(NodeId, [f32; 3], GoalKind, Via),
    NoPath,
    /// Not searched: the ranking's grid-path budget was already spent.
    Deferred,
}

#[cfg(test)]
thread_local! {
    static GP_CALL_MS: std::cell::RefCell<Vec<f64>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
thread_local! {
    static S38_LAST_WALKS: std::cell::Cell<(usize, usize)> =
        const { std::cell::Cell::new((0, 0)) };
}

#[cfg(test)]
thread_local! {
    static VIS_SCORED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn format_successor_adopted_line(
    old: u64,
    s: &SuccessorCandidate,
    hops: usize,
    goal: [f32; 3],
    goal_kind: GoalKind,
    count: u32,
) -> String {
    let kind = if s.d_centroid <= SUCCESSOR_CENTROID_M {
        "pure id re-mint"
    } else {
        "successor"
    };
    let goal_note = match goal_kind {
        GoalKind::Approach => String::new(),
        GoalKind::Viewpoint => format!(
            ", a viewpoint {:.2} m from the approach",
            dist3(goal, s.approach)
        ),
        GoalKind::Fallback => format!(
            ", a shell-clear fallback {:.2} m from the approach",
            dist3(goal, s.approach)
        ),
    };
    format!(
        "[AETHER] GLOBAL: successor adopted: cluster {old} → cluster {} ({kind}: approach \
         ({:.2}, {:.2}, {:.2}) {:.2} m from the old approach, centroid moved {:.2} m) — route kept \
         ({hops} hops left, no select_route), goal ({:.2}, {:.2}, {:.2}){goal_note}; re-selection \
         count {count} of {RESELECT_CAP} carried",
        s.id,
        s.approach[0],
        s.approach[1],
        s.approach[2],
        s.d_approach,
        s.d_centroid,
        goal[0],
        goal[1],
        goal[2],
    )
}

fn format_dwell_start_line(
    cluster: u64,
    goal: [f32; 3],
    centroid: Option<[f32; 3]>,
    at_selection: Option<f32>,
) -> String {
    let facing = match centroid {
        Some(c) => format!(
            "facing the cluster (centroid ({:.2}, {:.2}, {:.2}))",
            c[0], c[1], c[2]
        ),
        None => "facing the cluster".to_string(),
    };
    let how = match at_selection {
        Some(d) => format!(
            " at its selection — the goal lies {d:.2} m away, within arrival_radius: no route \
             installed, no brake;"
        ),
        None => " —".to_string(),
    };
    format!(
        "[AETHER] GLOBAL: arrived at cluster {cluster}{how} dwelling {:.1} s at the goal ({:.2}, \
         {:.2}, {:.2}) {facing}; the visit is recorded when the dwell ends",
        ARRIVAL_DWELL_NS as f64 * 1e-9,
        goal[0],
        goal[1],
        goal[2],
    )
}

fn format_dwell_successor_line(
    old: u64,
    s: &SuccessorCandidate,
    waited: Timestamp,
    count: u32,
) -> String {
    format!(
        "[AETHER] GLOBAL: dwell continues on cluster {} after {:.2} s — cluster {old} re-minted \
         (approach {:.2} m from the old, centroid moved {:.2} m): the same pocket, one dwell; \
         re-selection count {count} of {RESELECT_CAP} carried",
        s.id,
        waited as f64 * 1e-9,
        s.d_approach,
        s.d_centroid,
    )
}

fn format_dwell_end_line(
    cluster: u64,
    waited: Timestamp,
    cycles: u32,
    faced: Timestamp,
    visits: Option<u8>,
    max_visits: u8,
) -> String {
    match visits {
        Some(v) if faced >= ARRIVAL_DWELL_NS => format!(
            "[AETHER] GLOBAL: dwell at cluster {cluster} complete after {:.2} s ({cycles} cycles, \
             {:.2} s facing the cluster) — visit recorded ({v} of {max_visits}); switching to LOCAL",
            waited as f64 * 1e-9,
            faced as f64 * 1e-9
        ),
        Some(v) => format!(
            "[AETHER] GLOBAL: dwell at cluster {cluster} complete after {:.2} s ({cycles} cycles) at \
             its bound — faced the cluster {:.2} s of {:.1} s (yaw within {DWELL_FACING_DEG:.0} deg \
             of its bearing, a member in view) — visit recorded ({v} of {max_visits}); switching to \
             LOCAL",
            waited as f64 * 1e-9,
            faced as f64 * 1e-9,
            ARRIVAL_DWELL_NS as f64 * 1e-9
        ),
        None => format!(
            "[AETHER] GLOBAL: dwell at cluster {cluster} ended after {:.2} s ({cycles} cycles) — the \
             cluster dissolved under observation (no visit); switching to LOCAL",
            waited as f64 * 1e-9
        ),
    }
}

fn format_dwell_labelled_line(cluster: u64, waited: Timestamp, cycles: u32) -> String {
    format!(
        "[AETHER] GLOBAL: dwell at cluster {cluster} ended after {:.2} s ({cycles} cycles) — the \
         cluster was labelled unobservable residue (no visit); switching to LOCAL",
        waited as f64 * 1e-9
    )
}

fn format_dwell_unseen_line(
    cluster: u64,
    waited: Timestamp,
    cycles: u32,
    yaw_cycles: u32,
    seen_cycles: u32,
) -> String {
    format!(
        "[AETHER] GLOBAL: dwell at cluster {cluster} unseen after {:.2} s ({cycles} cycles) at its \
         bound — never faced the cluster with a member in view (yaw within {DWELL_FACING_DEG:.0} deg \
         of its bearing on {yaw_cycles} cycles, a member in the camera's view on {seen_cycles}) — \
         no visit recorded; one stall on its region; switching to LOCAL",
        waited as f64 * 1e-9,
    )
}

fn format_ledger_arrival_line(cluster: u64, anchor: [f32; 3], v: u8, max_visits: u8) -> String {
    format!(
        "[AETHER] LEDGER: region at ({:.2}, {:.2}, {:.2}) — arrival {v} of {max_visits} \
         (cluster {cluster}; the region's count carries across re-mints)",
        anchor[0], anchor[1], anchor[2],
    )
}

fn format_ledger_retired_line(cluster: u64, anchor: [f32; 3], v: u8, arrived: u64) -> String {
    let written = if arrived == cluster {
        String::new()
    } else {
        format!("the region's count written back from the arrival at cluster {arrived}; ")
    };
    format!(
        "[AETHER] cluster retired: region-visits {v} arrivals at ({:.2}, {:.2}, {:.2}) — cluster \
         {cluster} leaves GLOBAL ranking, with every cluster minted within {LEDGER_MATCH_M:.1} m of \
         it ({written}bounded fate; a DONE with retired > 0 is NOT completion evidence)",
        anchor[0], anchor[1], anchor[2],
    )
}

fn format_ledger_stall_line(cluster: u64, anchor: [f32; 3], n: u8) -> String {
    format!(
        "[AETHER] LEDGER: region at ({:.2}, {:.2}, {:.2}) — stall {n} of {RESELECT_CAP} since its \
         last arrival (cluster {cluster}; counted across re-mints)",
        anchor[0], anchor[1], anchor[2],
    )
}

fn format_skin_mark_line(cluster: u64, anchor: [f32; 3]) -> String {
    format!(
        "[AETHER] LEDGER: region at ({:.2}, {:.2}, {:.2}) — unseen dwell recorded (cluster {cluster}; \
         carried across re-mints): SKIN-V — its clusters' residue witnesses must also pass the VIS bar \
         until an arrival there",
        anchor[0], anchor[1], anchor[2],
    )
}

fn format_skin_clear_line(cluster: u64, anchor: [f32; 3], n: usize) -> String {
    format!(
        "[AETHER] LEDGER: region at ({:.2}, {:.2}, {:.2}) — unseen mark cleared by the arrival \
         (cluster {cluster}; {n} mark{}): SKIN-V — U3's letter there again (no VIS bar)",
        anchor[0],
        anchor[1],
        anchor[2],
        if n == 1 { "" } else { "s" },
    )
}

fn format_ledger_stall_backstop_line(anchor: [f32; 3], n: u8, ids: &[u64]) -> String {
    format!(
        "[AETHER] WARN: region stall backstop — region at ({:.2}, {:.2}, {:.2}) stalled {n}x without \
         an arrival (across re-mints); skipping its cluster{} {} for their lifetime, and every \
         cluster minted within {LEDGER_MATCH_M:.1} m of it (the region retires after \
         {SKIP_RETIRE_RANKS} rankings that skip it), and re-ranking",
        anchor[0],
        anchor[1],
        anchor[2],
        if ids.len() == 1 { "" } else { "s" },
        format_id_list(ids)
    )
}

fn format_ledger_stall_retired_line(
    anchor: [f32; 3],
    ranks: u8,
    stalls: u8,
    ids: &[u64],
) -> String {
    format!(
        "[AETHER] cluster retired: region-stalls {ranks} skipped ranks at ({:.2}, {:.2}, {:.2}) — \
         cluster{} {} leave{} GLOBAL ranking, with every cluster minted within \
         {LEDGER_MATCH_M:.1} m of the region (its routes stalled {stalls}x without an arrival; \
         bounded fate; a DONE with retired > 0 is NOT completion evidence)",
        anchor[0],
        anchor[1],
        anchor[2],
        if ids.len() == 1 { "" } else { "s" },
        format_id_list(ids),
        if ids.len() == 1 { "s" } else { "" },
    )
}

fn format_id_list(ids: &[u64]) -> String {
    ids.iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

fn goal_selection_line(
    c: &FrontierCluster,
    goal: [f32; 3],
    choice: Option<&AnchorChoice>,
    grid: &VoxelGrid,
    reach: CorridorReach,
    arrival_radius: f32,
    vis: bool,
) -> Option<String> {
    let d = dist3(goal, c.approach);
    let kind = choice
        .and_then(|ch| ch.kind_of(goal))
        .unwrap_or(if goal == c.approach {
            GoalKind::Approach
        } else if d < arrival_radius {
            GoalKind::Fallback
        } else {
            GoalKind::Viewpoint
        });
    match kind {
        GoalKind::Approach => None,
        GoalKind::Fallback => {
            let marginal = choice.is_some_and(|ch| {
                ch.goal == Some(goal) && ch.r_tier.is_some_and(|(_, g, _)| g == c.approach)
            });
            if vis && !marginal {
                let res = grid.resolution();
                let members = crate::viewpoint::sample_members(&c.cells);
                let cell_of = |p: [f32; 3]| p.map(|v| (v / res).floor() as i32);
                let a_seen =
                    crate::viewpoint::view_score(grid, cell_of(c.approach), &members, reach);
                if 2 * a_seen < members.len() as u32 {
                    let g_seen = crate::viewpoint::view_score(grid, cell_of(goal), &members, reach);
                    return Some(format_blind_approach_fallback_line(
                        c.id,
                        a_seen,
                        g_seen,
                        members.len() as u32,
                        goal,
                        d,
                    ));
                }
            }
            Some(format_approach_fallback_line(c.id, marginal, goal, d))
        }
        GoalKind::Viewpoint => {
            let res = grid.resolution();
            let cell = goal.map(|v| (v / res).floor() as i32);
            let members = crate::viewpoint::sample_members(&c.cells);
            let seen = crate::viewpoint::view_score(grid, cell, &members, reach);
            Some(format_viewpoint_line(
                c.id,
                goal,
                c.centroid,
                d,
                seen,
                members.len() as u32,
                vis,
            ))
        }
    }
}

fn format_blind_approach_fallback_line(
    cluster: u64,
    a_seen: u32,
    g_seen: u32,
    sampled: u32,
    goal: [f32; 3],
    from_approach_m: f32,
) -> String {
    format!(
        "[AETHER] GLOBAL: cluster {cluster} approach out of view — it sees {a_seen} of {sampled} \
         sampled members, below half — routing to the shell-clear fallback ({:.2}, {:.2}, {:.2}), \
         {from_approach_m:.2} m from the approach, seeing {g_seen} of {sampled}",
        goal[0], goal[1], goal[2],
    )
}

fn format_dwell_pose_line(p: [f32; 3], goal: [f32; 3], banned: bool, cluster: u64) -> String {
    format!(
        "[AETHER] GLOBAL: dwell holds the pose ({:.2}, {:.2}, {:.2}) — the drone's leg to the goal \
         ({:.2}, {:.2}, {:.2}) {} (cluster {cluster}); facing the cluster from here",
        p[0],
        p[1],
        p[2],
        goal[0],
        goal[1],
        goal[2],
        if banned {
            "is banned or ringed"
        } else {
            "is refused by the pilot's rule"
        },
    )
}

fn format_gridpath_line(
    cluster: u64,
    anchor: Option<NodeId>,
    from: Option<[f32; 3]>,
    goal: [f32; 3],
    kind: GoalKind,
    via: &Via,
) -> String {
    let what = match kind {
        GoalKind::Approach => "its approach",
        GoalKind::Fallback => "a shell-clear fallback",
        GoalKind::Viewpoint => "a viewpoint",
    };
    let anchor = match (anchor, from) {
        (Some(a), Some(p)) => format!("node {a} at ({:.2}, {:.2}, {:.2})", p[0], p[1], p[2]),
        _ => "the route's end".to_string(),
    };
    let pts = via
        .points()
        .iter()
        .chain(std::iter::once(&goal))
        .map(|p| format!("({:.2}, {:.2}, {:.2})", p[0], p[1], p[2]))
        .collect::<Vec<_>>()
        .join(" → ");
    format!(
        "[AETHER] GLOBAL: final approach by grid path to cluster {cluster} — no straight hop clears \
         the corridor rule; {what} reached from {anchor} via {pts} ({:.2} m, {} waypoint{}, {})",
        via.metres,
        via.points().len() + 1,
        if via.points().is_empty() { "" } else { "s" },
        if via.margin {
            "R+1 clear"
        } else {
            "clear at the pilot's rule R"
        }
    )
}

fn format_via_hold_line(at: [f32; 3], next: [f32; 3], cell: [i32; 3]) -> String {
    format!(
        "[AETHER] GLOBAL: holding final-approach waypoint ({:.2}, {:.2}, {:.2}) — the drone's leg to \
         ({:.2}, {:.2}, {:.2}) is corridor-blocked at cell ({}, {}, {}); it stays the emission until \
         the leg clears",
        at[0], at[1], at[2], next[0], next[1], next[2], cell[0], cell[1], cell[2]
    )
}

fn format_via_speed_hold_line(at: [f32; 3], next: [f32; 3], speed: f32, why: BrakeWhy) -> String {
    let why = match why {
        BrakeWhy::Refused { cell, stop } => format!(
            "its leg is corridor-blocked at cell ({}, {}, {}) from the stop point ({:.2}, {:.2}, \
             {:.2}) ({:.2} m ahead)",
            cell[0], cell[1], cell[2], stop.at[0], stop.at[1], stop.at[2], stop.offset
        ),
        BrakeWhy::Turn | BrakeWhy::Reversal => format!(
            "its bearing is >= {BRAKE_TURN_DEG:.0} deg off the motion above {BRAKE_TURN_MPS:.1} m/s"
        ),
    };
    format!(
        "[AETHER] GLOBAL: holding final-approach waypoint ({:.2}, {:.2}, {:.2}) — the hand-over to \
         ({:.2}, {:.2}, {:.2}) waits for the drone to slow (v={speed:.2} m/s: {why}); the route is \
         kept",
        at[0], at[1], at[2], next[0], next[1], next[2]
    )
}

fn format_via_release_line(at: [f32; 3]) -> String {
    format!(
        "[AETHER] GLOBAL: hold on final-approach waypoint ({:.2}, {:.2}, {:.2}) released — popped \
         over a corridor-clear leg to the next waypoint",
        at[0], at[1], at[2]
    )
}

fn format_grid_deferred_line(ids: &[u64]) -> String {
    format!(
        "[AETHER] GLOBAL: grid-path budget spent — {} cluster{} deferred ({}): no answer this \
         ranking (neither scored nor counted toward retirement); searched first at the next",
        ids.len(),
        if ids.len() == 1 { "" } else { "s" },
        ids.iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ViaHold {
    Leg,
    /// Hand-over refused at speed; held, never braked, since a brake restarts the final approach.
    Speed,
}

fn format_viewpoint_line(
    cluster: u64,
    goal: [f32; 3],
    centroid: [f32; 3],
    from_approach: f32,
    seen: u32,
    sampled: u32,
    vis: bool,
) -> String {
    let why = if vis {
        "shell-blocked or out of view"
    } else {
        "shell-blocked"
    };
    format!(
        "[AETHER] GLOBAL: cluster {cluster} approach and fallbacks {why} — routing to the \
         viewpoint ({:.2}, {:.2}, {:.2}), {:.2} m from the centroid and {from_approach:.2} m from \
         the approach, seeing {seen} of {sampled} sampled members",
        goal[0],
        goal[1],
        goal[2],
        dist3(goal, centroid),
    )
}

// Route-invalidation causes are only logged; routing never acts on them.

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ForcedReroute {
    stall: bool,
    ban: bool,
    ring: bool,
}

impl ForcedReroute {
    fn any(self) -> bool {
        self.stall || self.ban || self.ring
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum RouteBlock {
    NoRoute,
    BannedGoal,
    MissingNode(NodeId),
    Leg {
        from: Option<NodeId>,
        to: NodeId,
        a: [f32; 3],
        b: [f32; 3],
        passed: bool,
    },
    Edge {
        from: NodeId,
        to: NodeId,
    },
    FinalHop {
        from: Option<NodeId>,
        a: [f32; 3],
        goal: [f32; 3],
        passed: bool,
    },
    TrailingBanned,
    BannedVia(usize),
    /// Refused final-approach leg to vertex `to` of `of` (1-based; `to == of` is the goal).
    ApproachLeg {
        to: usize,
        of: usize,
        a: [f32; 3],
        b: [f32; 3],
    },
}

impl RouteBlock {
    fn describe(self) -> String {
        match self {
            RouteBlock::NoRoute => "a missing route (none cached)".to_string(),
            RouteBlock::BannedGoal => "the banned goal".to_string(),
            RouteBlock::MissingNode(n) => format!("node {n} (no position)"),
            RouteBlock::Leg {
                from: None,
                to,
                passed: false,
                ..
            } => format!("the drone leg to node {to}"),
            RouteBlock::Leg { from: None, to, .. } => {
                format!("the drone's pass-through leg to node {to}")
            }
            RouteBlock::Leg {
                from: Some(f), to, ..
            } => format!("the pass-through leg node {f} → node {to}"),
            RouteBlock::Edge { from, to } => format!("edge node {from} → node {to}"),
            RouteBlock::FinalHop { from: Some(n), .. } => {
                format!("the final hop from node {n} to the goal")
            }
            RouteBlock::FinalHop { from: None, .. } => {
                "the final hop from the drone to the goal".to_string()
            }
            RouteBlock::TrailingBanned => "trailing banned nodes (no goal)".to_string(),
            RouteBlock::BannedVia(k) => format!("the banned final-approach waypoint {k}"),
            RouteBlock::ApproachLeg { to, of, .. } if to == of => {
                format!("the grid-path final approach's leg {to} of {of} to the goal")
            }
            RouteBlock::ApproachLeg { to, of, .. } => {
                format!("the grid-path final approach's leg {to} of {of} to waypoint {to}")
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BanOn {
    Goal,
    Node(NodeId),
    Via(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ForcedKind {
    Stall,
    Ban,
    Ring,
    Brake,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum InvalidationCause {
    Blocked {
        row: RouteBlock,
        cell: Option<[i32; 3]>,
    },
    Banned {
        flight: bool,
        on: BanOn,
        row: RouteBlock,
        cell: Option<[i32; 3]>,
    },
    Unattributed {
        row: Option<RouteBlock>,
    },
    Dissolved {
        cluster: Option<u64>,
    },
    Labelled {
        cluster: u64,
    },
    Forced(ForcedKind),
}

fn format_cause_cell(cell: Option<[i32; 3]>) -> String {
    cell.map_or_else(String::new, |c| {
        format!(" at cell ({}, {}, {})", c[0], c[1], c[2])
    })
}

fn format_invalidation_cause(c: &InvalidationCause) -> String {
    match *c {
        InvalidationCause::Blocked { row, cell } => format!(
            "segment blocked{} on {}",
            format_cause_cell(cell),
            row.describe()
        ),
        InvalidationCause::Banned {
            flight,
            on,
            row,
            cell,
        } => {
            let kind = if flight { "ban" } else { "ring" };
            let stops = format!(
                "the validation stops{} on {}",
                format_cause_cell(cell),
                row.describe()
            );
            match (on, row) {
                (BanOn::Goal, RouteBlock::BannedGoal) => format!("{kind} on the goal"),
                (BanOn::Goal, _) => format!("{kind} on the goal ({stops})"),
                (BanOn::Node(n), _) => format!("{kind} on node {n} (not passable: {stops})"),
                (BanOn::Via(k), RouteBlock::BannedVia(_)) => {
                    format!("{kind} on final-approach waypoint {k}")
                }
                (BanOn::Via(k), _) => format!("{kind} on final-approach waypoint {k} ({stops})"),
            }
        }
        InvalidationCause::Unattributed { row } => format!(
            "unattributed (stale as validated; re-walked: clear with the bans ignored, {})",
            match row {
                Some(r) => format!(
                    "no banned tuple named, the validation stops on {}",
                    r.describe()
                ),
                None => "and clear with them live".to_string(),
            }
        ),
        InvalidationCause::Dissolved { cluster: Some(id) } => {
            format!("target cluster {id} dissolved or re-minted")
        }
        InvalidationCause::Dissolved { cluster: None } => {
            "target cluster none (the route had no target)".to_string()
        }
        InvalidationCause::Labelled { cluster } => {
            format!("target cluster {cluster} labelled unobservable residue")
        }
        InvalidationCause::Forced(ForcedKind::Stall) => "forced by a stall".to_string(),
        InvalidationCause::Forced(ForcedKind::Ban) => {
            "forced by a ban at the emission guard".to_string()
        }
        InvalidationCause::Forced(ForcedKind::Ring) => "forced by a ring".to_string(),
        InvalidationCause::Forced(ForcedKind::Brake) => {
            "forced by a brake before a turn".to_string()
        }
    }
}

fn format_cause_suffix(causes: &[InvalidationCause]) -> String {
    let cause = if causes.is_empty() {
        "unattributed".to_string()
    } else {
        causes
            .iter()
            .map(format_invalidation_cause)
            .collect::<Vec<_>>()
            .join(" + ")
    };
    format!("; cause: {cause}")
}

/// Text before the cause suffix must not change: log parsers match it.
fn format_route_invalidated_line(
    cluster: u64,
    hops: usize,
    approach: [f32; 3],
    causes: &[InvalidationCause],
) -> String {
    format!(
        "[AETHER] GLOBAL: route invalidated — re-routed to cluster {} ({} hops, approach \
         ({:.2}, {:.2}, {:.2})){}",
        cluster,
        hops,
        approach[0],
        approach[1],
        approach[2],
        format_cause_suffix(causes)
    )
}

/// LOCAL commitment: re-emitted every cycle until a release rule fires; exists only in LOCAL.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Commit {
    target: [f32; 3],
    since: Timestamp,
    /// Best distance to the target and the stamp of the last progress.
    /// `None` while the stall clock is paused: before liftoff or while pivoting.
    progress: Option<(f32, Timestamp)>,
    refused: bool,
    pivot_paused: Timestamp,
    last_sample: Timestamp,
}

impl Commit {
    fn new(target: [f32; 3], now: Timestamp, dist: f32, pause: StallPause) -> Self {
        Commit {
            target,
            since: now,
            progress: None,
            refused: false,
            pivot_paused: 0,
            last_sample: now,
        }
        .sample(dist, now, pause)
    }

    fn sample(mut self, dist: f32, now: Timestamp, pause: StallPause) -> Self {
        let interval = now.saturating_sub(self.last_sample);
        self.last_sample = now;
        let (paused, accrued) = bounded_stall_pause(self.pivot_paused, interval, pause);
        self.pivot_paused = accrued;
        self.progress = stall_progress_update(self.progress, dist, paused, now);
        self
    }
}

/// Sub-G_min LOCAL emission: not a commitment, but a refusal of it is still ring-suppressed.
#[derive(Debug, Clone, Copy, PartialEq)]
struct UncommittedEmission {
    target: [f32; 3],
    since: Timestamp,
    refused: bool,
}

/// Gates the LOCAL stall clock: the planner has no arming signal, so it waits for liftoff.
/// Latched once in the flight band and LIFTOFF_XY_M from the first xy; never un-latches.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Liftoff {
    Unseen,
    Pending { first_xy: [f32; 2] },
    Lifted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReleaseReason {
    Refused,
    Arrived,
    Infeasible,
    GainCollapse,
    Stalled,
}

impl ReleaseReason {
    fn suppresses(self) -> bool {
        matches!(
            self,
            ReleaseReason::Refused | ReleaseReason::Infeasible | ReleaseReason::Stalled
        )
    }

    fn label(self) -> &'static str {
        match self {
            ReleaseReason::Refused => "pilot refused",
            ReleaseReason::Arrived => "arrived",
            ReleaseReason::Infeasible => "corridor infeasible",
            ReleaseReason::GainCollapse => "gain collapsed",
            ReleaseReason::Stalled => "stalled",
        }
    }
}

struct CycleInputs<'a> {
    drone_pos: [f32; 3],
    /// Vehicle yaw in ENU radians; `None` when there is no reading.
    yaw: Option<f32>,
    now: Timestamp,
    candidates: &'a [[f32; 3]],
    gains: &'a [u32],
    committed_gain: Option<u32>,
}

struct CycleOutcome {
    /// The emitted (x, y, z, yaw).
    target: [f32; 4],
    best_gain: u32,
    best_effective: f32,
    local_idx: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Local,
    Global,
    /// Reversible terminal hover; returns to LOCAL on a live unretired cluster or gain >= G_min.
    Done,
}

impl Mode {
    /// Mode code shared by both FFI channels; a new mode must also extend the C++ label chains.
    fn ffi_code(self) -> u8 {
        match self {
            Mode::Local => 0,
            Mode::Global => 1,
            Mode::Done => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct CycleDiag {
    cycle_time_ms: f32,
    gain_raw: u32,
    gain_effective: f32,
}

impl CycleDiag {
    fn finish(started: std::time::Instant, gain_raw: u32, gain_effective: f32) -> Self {
        Self {
            cycle_time_ms: started.elapsed().as_secs_f32() * 1000.0,
            gain_raw,
            gain_effective,
        }
    }
}

struct PlannerConfig {
    num_candidates: usize,
    sample_radius: f32,
    /// Max ray march length in voxels; 40 at 0.2 m reaches `sample_radius` (8 m).
    max_ray_length: u32,
    /// Minimum gain (UNKNOWN voxels) for a high-gain cycle; one resets the low-gain streak.
    gain_threshold: u32,
    /// Consecutive low-gain LOCAL cycles before trying the switch to GLOBAL.
    hysteresis_k: u32,
    /// Distance in metres within which a waypoint counts as reached.
    arrival_radius: f32,
    node_spacing: f32,
    edge_max_length: f32,
    /// Gain reduction for a candidate in a peer-claimed pheromone cell: `raw * (1 - penalty)`.
    swarm_penalty: f32,
    pheromone_decay_sec: f32,
    /// World memory behind `VoxelGrid::recenter`; no ROS parameter, disabled only in tests.
    world_memory: bool,
    /// World ENU z slab (m) in which the raycaster counts UNKNOWN voxels; `None` = 3D gain.
    gain_band: Option<(f32, f32)>,
    /// Operator flight band (floor, ceiling) in ENU metres; `None` when the band is disabled.
    flight_band: Option<(f32, f32)>,
    gain_band_margin_z: f32,
    // Minimum cluster size in cells (inclusive).
    cluster_min: usize,
    /// Split a cluster when a member lies farther than this (metres) from its xy mean.
    cluster_split_xy: f32,
    max_cluster_visits: u8,
    corridor_clearance_cells: u32,
    corridor_start_exempt_cells: f64,
    heading_gate_floor_deg: f64,
    pilot_max_accel_mps2: f32,
    #[cfg(test)]
    gridpath_off: bool,
    #[cfg(test)]
    vis_off: bool,
}

impl PlannerConfig {
    fn corridor_policy(&self) -> CorridorPolicy {
        CorridorPolicy::dilated(
            self.corridor_clearance_cells,
            self.corridor_start_exempt_cells,
        )
    }

    /// GLOBAL routing: `corridor_policy` plus remembered cells outside the window.
    fn routing_policy(&self) -> CorridorPolicy {
        self.corridor_policy().remembered()
    }

    fn rank_policy(&self) -> RankPolicy {
        RankPolicy {
            corridor: self.routing_policy(),
            arrival_radius: self.arrival_radius,
            flight_band: self.flight_band,
            #[cfg(test)]
            parent_goal_rule: false,
            #[cfg(test)]
            gridpath_off: self.gridpath_off,
            #[cfg(test)]
            vis_off: self.vis_off,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct RankPolicy {
    corridor: CorridorPolicy,
    arrival_radius: f32,
    flight_band: Option<(f32, f32)>,
    #[cfg(test)]
    parent_goal_rule: bool,
    #[cfg(test)]
    gridpath_off: bool,
    #[cfg(test)]
    vis_off: bool,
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
            corridor_clearance_cells: 2,
            corridor_start_exempt_cells: 2.0,
            heading_gate_floor_deg: 60.0,
            pilot_max_accel_mps2: 2.0,
            #[cfg(test)]
            gridpath_off: false,
            #[cfg(test)]
            vis_off: false,
        }
    }
}

/// Planner state persisted across FFI calls.
struct PlannerState {
    grid: VoxelGrid,
    graph: TopologicalGraph,
    config: PlannerConfig,
    rng: Pcg32,
    mode: Mode,
    low_gain_streak: u32,
    /// A* waypoints, front = next; `None` outside GLOBAL, empty = final hop to `global_goal`.
    global_path: Option<VecDeque<NodeId>>,
    global_cluster: Option<u64>,
    global_goal: Option<[f32; 3]>,
    global_via: VecDeque<[f32; 3]>,
    global_via_held: Option<([f32; 3], ViaHold)>,
    grid_deferred: Vec<u64>,
    global_target: Option<TargetRef>,
    frontiers: FrontierSet,
    reselect: Reselect,
    global_hold: Option<(NodeId, u32)>,
    /// Clusters excluded from ranking: `None` = for life, `Some(t)` = until cloud stamp t.
    route_skip: HashMap<u64, Option<Timestamp>>,
    rank_skips: HashMap<u64, u32>,
    skip_retired: HashSet<u64>,
    routing_retired: HashMap<u64, (Option<&'static str>, u8)>,
    anchor_cache: HashMap<u64, NodeId>,
    done_logged_counts: Option<(usize, usize)>,
    drone_id: DroneId,
    pheromones: PheromoneMap,
    peer_graph_nodes: PeerGraphNodes,
    /// `None` when the Zenoh session failed to start; the planner then runs without peers.
    swarm: Option<SwarmState>,
    last_candidates: Vec<[f32; 3]>,
    last_gains: Vec<u32>,
    last_target_idx: Option<usize>,
    // Last cycle's drone position and target; in GLOBAL the target is the next waypoint.
    last_drone_pos: [f32; 3],
    last_target: [f32; 4],
    last_cycle: CycleDiag,
    // The live LOCAL commitment; `Some` only while the mode is LOCAL.
    commit: Option<Commit>,
    uncommitted: Option<UncommittedEmission>,
    suppression: VecDeque<([f32; 3], Timestamp)>,
    local_stall_abandons: u32,
    liftoff: Liftoff,
    global_stall: Option<GlobalStall>,
    global_margin_wait: Option<MarginWait>,
    force_reroute: ForcedReroute,
    #[cfg(test)]
    invalidation_lines: Vec<String>,
    #[cfg(test)]
    ranked_path: Option<Vec<NodeId>>,
    #[cfg(test)]
    route_start_lines: Vec<String>,
    #[cfg(test)]
    brake_lines: Vec<String>,
    global_episode: Option<GlobalEpisode>,
    // Last distinct emitted GLOBAL targets, each with its drone pose; most recent last.
    global_emitted: VecDeque<([f32; 3], [f32; 3])>,
    global_bans: Vec<GlobalBan>,
    ban_blocked: HashMap<u64, (Timestamp, u32)>,
    ring_blocked: HashSet<u64>,
    last_now: Timestamp,
    /// This cycle's vehicle yaw in ENU radians; `None` = no reading, no turn term.
    last_yaw: Option<f32>,
    prev_pose: Option<([f32; 3], Timestamp)>,
    velocity: Option<[f32; 3]>,
    stop_point: Option<StopPoint>,
    global_brake: Option<Brake>,
    global_dwell: Option<Dwell>,
    brake_tuples: VecDeque<[f32; 3]>,
    admitted_head: Option<[f32; 3]>,
    replacements: HashMap<NodeId, Vec<NodeId>>,
    bridge_memo: BridgeMemo,
    #[cfg(test)]
    replacement_lines: Vec<String>,
    #[cfg(test)]
    graph_lines: Vec<String>,
    #[cfg(test)]
    bridge_searches: u32,
    #[cfg(test)]
    adoption_lines: Vec<String>,
    #[cfg(test)]
    route_selections: u32,
    #[cfg(test)]
    stall_lines: Vec<String>,
    #[cfg(test)]
    selection_lines: Vec<String>,
    #[cfg(test)]
    dwell_lines: Vec<String>,
    #[cfg(test)]
    retirement_lines: Vec<String>,
    #[cfg(test)]
    revive_lines: Vec<String>,
    #[cfg(test)]
    ledger_lines: Vec<String>,
    #[cfg(test)]
    view_off: bool,
    residue: ResidueBook,
    #[cfg(test)]
    unobs_lines: Vec<String>,
    #[cfg(test)]
    unobs_log_lines: Vec<String>,
    #[cfg(test)]
    unobs_slice_units: Option<u64>,
    #[cfg(test)]
    unobs_reprove_budget: Option<u64>,
    #[cfg(test)]
    gridpath_lines: Vec<String>,
    #[cfg(test)]
    via_hold_lines: Vec<String>,
    #[cfg(test)]
    reselect_lines: Vec<String>,
}

static PLANNER_STATE: Mutex<Option<PlannerState>> = Mutex::new(None);

#[derive(Debug, Clone, Copy, PartialEq)]
struct BandFields {
    gain_band: Option<(f32, f32)>,
    flight_band: Option<(f32, f32)>,
    gain_band_margin_z: f32,
}

/// Band validation warnings, returned as data and logged at init; all thresholds are strict.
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

/// Mode 0: band off; 1: absolute ENU z band, gain = flight band ± margin; 2: reserved.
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

/// Band heights are ENU metres; returns -1 and changes nothing on invalid input.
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

    let mut grid = production_window();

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

    // Uses the flight band, never the gain band: the margin only widens gain counting.
    let graph = TopologicalGraph::new(
        config.node_spacing,
        config.edge_max_length,
        config.flight_band,
    );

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
        global_via: VecDeque::new(),
        global_via_held: None,
        grid_deferred: Vec::new(),
        global_target: None,
        frontiers,
        reselect: Reselect::default(),
        global_hold: None,
        route_skip: HashMap::new(),
        rank_skips: HashMap::new(),
        skip_retired: HashSet::new(),
        routing_retired: HashMap::new(),
        anchor_cache: HashMap::new(),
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
        last_cycle: CycleDiag::default(),
        commit: None,
        uncommitted: None,
        suppression: VecDeque::new(),
        local_stall_abandons: 0,
        liftoff: Liftoff::Unseen,
        global_stall: None,
        global_margin_wait: None,
        force_reroute: ForcedReroute::default(),
        #[cfg(test)]
        invalidation_lines: Vec::new(),
        #[cfg(test)]
        ranked_path: None,
        #[cfg(test)]
        route_start_lines: Vec::new(),
        #[cfg(test)]
        brake_lines: Vec::new(),
        global_episode: None,
        global_emitted: VecDeque::new(),
        global_bans: Vec::new(),
        ban_blocked: HashMap::new(),
        ring_blocked: HashSet::new(),
        last_now: 0,
        last_yaw: None,
        prev_pose: None,
        velocity: None,
        stop_point: None,
        global_brake: None,
        global_dwell: None,
        brake_tuples: VecDeque::new(),
        admitted_head: None,
        replacements: HashMap::new(),
        bridge_memo: BridgeMemo::default(),
        #[cfg(test)]
        replacement_lines: Vec::new(),
        #[cfg(test)]
        graph_lines: Vec::new(),
        #[cfg(test)]
        bridge_searches: 0,
        #[cfg(test)]
        adoption_lines: Vec::new(),
        #[cfg(test)]
        route_selections: 0,
        #[cfg(test)]
        stall_lines: Vec::new(),
        #[cfg(test)]
        selection_lines: Vec::new(),
        #[cfg(test)]
        dwell_lines: Vec::new(),
        #[cfg(test)]
        retirement_lines: Vec::new(),
        #[cfg(test)]
        revive_lines: Vec::new(),
        #[cfg(test)]
        ledger_lines: Vec::new(),
        #[cfg(test)]
        view_off: false,
        residue: ResidueBook::default(),
        #[cfg(test)]
        unobs_lines: Vec::new(),
        #[cfg(test)]
        unobs_log_lines: Vec::new(),
        #[cfg(test)]
        unobs_slice_units: None,
        #[cfg(test)]
        unobs_reprove_budget: None,
        #[cfg(test)]
        gridpath_lines: Vec::new(),
        #[cfg(test)]
        via_hold_lines: Vec::new(),
        #[cfg(test)]
        reselect_lines: Vec::new(),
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

pub fn set_corridor(clearance_cells: u32, start_exempt_cells: f64) -> i32 {
    if clearance_cells > CORRIDOR_CLEARANCE_MAX_CELLS {
        eprintln!(
            "[AETHER] set_corridor refused: corridor_clearance_cells={clearance_cells} exceeds \
             {CORRIDOR_CLEARANCE_MAX_CELLS} cells"
        );
        return -1;
    }
    if !start_exempt_cells.is_finite() || start_exempt_cells < 0.0 {
        eprintln!(
            "[AETHER] set_corridor refused: corridor_start_exempt_cells={start_exempt_cells} \
             must be finite and >= 0"
        );
        return -1;
    }
    let mut guard = PLANNER_STATE.lock().unwrap();
    let Some(state) = guard.as_mut() else {
        eprintln!("[AETHER] set_corridor refused: planner not initialized");
        return -1;
    };
    state.config.corridor_clearance_cells = clearance_cells;
    state.config.corridor_start_exempt_cells = start_exempt_cells;
    eprintln!(
        "[AETHER] CORRIDOR clearance R={} cells ({:.2} m) start-exempt K={:.1} cells \
         (target-anchored; F4 + GLOBAL final hop + anchor + ranking; shared with the pilot \
         via the launch; GLOBAL legs + route edges dilated)",
        clearance_cells,
        clearance_cells as f32 * state.grid.resolution(),
        start_exempt_cells
    );
    0
}

pub fn set_heading_gate(floor_deg: f64) -> i32 {
    if !floor_deg.is_finite() || !(0.0..=HEADING_GATE_MAX_DEG).contains(&floor_deg) {
        eprintln!(
            "[AETHER] set_heading_gate refused: heading_gate_floor_deg={floor_deg} must be \
             finite and within [0, {HEADING_GATE_MAX_DEG}]"
        );
        return -1;
    }
    let mut guard = PLANNER_STATE.lock().unwrap();
    let Some(state) = guard.as_mut() else {
        eprintln!("[AETHER] set_heading_gate refused: planner not initialized");
        return -1;
    };
    state.config.heading_gate_floor_deg = floor_deg;
    if floor_deg > 0.0 {
        eprintln!(
            "[AETHER] STALL heading gate: floor={floor_deg:.1} deg — the LOCAL stall clock \
             pauses while |bearing(pos→committed target) − yaw| >= floor (shared with the \
             pilot via the launch) for at most {cap:.1} s of pivot per commitment; the GLOBAL \
             no-progress tracker pauses the same way for at most {cap:.1} s of pivot per \
             emission",
            cap = PIVOT_PAUSE_CAP_NS as f64 * 1e-9
        );
    } else {
        eprintln!(
            "[AETHER] STALL heading gate: OFF (floor 0) — the LOCAL stall clock and the GLOBAL \
             no-progress tracker always run"
        );
    }
    0
}

pub fn set_pilot_max_accel(max_accel_mps2: f64) -> i32 {
    if !max_accel_mps2.is_finite() || max_accel_mps2 <= 0.0 || max_accel_mps2 > f64::from(f32::MAX)
    {
        eprintln!(
            "[AETHER] set_pilot_max_accel refused: pilot_max_accel={max_accel_mps2} must be \
             finite and > 0"
        );
        return -1;
    }
    let mut guard = PLANNER_STATE.lock().unwrap();
    let Some(state) = guard.as_mut() else {
        eprintln!("[AETHER] set_pilot_max_accel refused: planner not initialized");
        return -1;
    };
    state.config.pilot_max_accel_mps2 = max_accel_mps2 as f32;
    eprintln!(
        "[AETHER] TURNSTOP stop model: stop = pose + v_hat * (v * ({TURNSTOP_LATENCY_S:.2} s \
         planning lag + {TURNSTOP_TRAIL_S:.2} s PX4 trail) + v^2 / (2 * {max_accel_mps2:.2} m/s^2)) \
         — a = the pilot's max_accel, shared via the launch; a new GLOBAL head refused from it, or \
         >= {BRAKE_TURN_DEG:.0} deg off the motion above {BRAKE_TURN_MPS:.1} m/s, brakes first"
    );
    0
}

/// Returns 1 if it matched a live commitment or recent emission, 0 if not, -1 on bad input.
pub fn report_target_refused_class(x: f32, y: f32, z: f32, refusal_class: u32) -> i32 {
    if !(x.is_finite() && y.is_finite() && z.is_finite()) {
        return -1;
    }
    let class = match refusal_class {
        crate::AETHER_REFUSAL_TRANSIENT => RefusalClass::Transient,
        crate::AETHER_REFUSAL_FINAL => RefusalClass::Final,
        _ => return -1,
    };
    let mut guard = PLANNER_STATE.lock().unwrap();
    let Some(state) = guard.as_mut() else {
        return -1;
    };
    if state.note_refusal_class([x, y, z], class) {
        1
    } else {
        0
    }
}

fn production_window() -> VoxelGrid {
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
    grid
}

pub fn shutdown() {
    let mut state = PLANNER_STATE.lock().unwrap();
    *state = None;
    eprintln!("[AETHER] Planner shut down");
}

fn recenter_on_view_margin(grid: &mut VoxelGrid, pose: [f32; 3]) -> bool {
    let near_edge = grid.needs_recenter_xy_z(
        pose[0],
        pose[1],
        pose[2],
        RECENTER_MARGIN_XY,
        RECENTER_MARGIN_Z,
    );
    if near_edge {
        grid.recenter(pose[0], pose[1], pose[2]);
    }
    near_edge
}

pub fn compute_target(
    odom: &[f32],
    cloud: &[f32],
    timestamp_nanos: Timestamp,
    target_out: &mut [f32],
) -> i32 {
    let cycle_started = std::time::Instant::now();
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

    // Runs even without a swarm session so stale pheromones still expire.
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

    let recentered = recenter_on_view_margin(&mut state.grid, [x, y, z]);
    if recentered {
        eprintln!("[AETHER] Grid recentered on ({:.2}, {:.2}, {:.2})", x, y, z);
        // The z-window moves only at recenter, so band coverage is re-checked here, not per cycle.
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
    state.residue.note_dirty(dirty);

    // Must run after insert_cloud so the drone voxel is already marked FREE.
    state.graph_cycle([x, y, z], dirty, recentered, timestamp_nanos);

    // Clamped to the flight band, not the gain band: targets must be flyable.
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
        state.last_cycle = CycleDiag::finish(cycle_started, 0, 0.0);
        return -1;
    }

    // A live commitment is appended last so its fresh gain is raycast every cycle.
    let (batch, committed_appended) = state.cycle_batch(candidates);

    let gains = match cuda_bridge::compute_gains(
        &state.grid,
        &batch,
        state.config.max_ray_length,
        state.config.gain_band,
    ) {
        Ok(g) => g,
        Err(err) => {
            eprintln!("[AETHER] ERROR: CUDA raycast failed with code {}", err);
            state.last_cycle = CycleDiag::finish(cycle_started, 0, 0.0);
            return -1;
        }
    };

    let yaw = yaw_from_odom_quat([odom[3], odom[4], odom[5], odom[6]]);
    let chosen = state.finish_cycle(
        [x, y, z],
        yaw,
        timestamp_nanos,
        batch,
        gains,
        committed_appended,
        cycle_started,
    );

    target_out[0] = chosen[0];
    target_out[1] = chosen[1];
    target_out[2] = chosen[2];
    target_out[3] = chosen[3];

    0
}

/// Vehicle yaw (ENU, rad) from an (x, y, z, w) quaternion; None if non-finite or degenerate.
fn yaw_from_odom_quat(q: [f32; 4]) -> Option<f32> {
    let [qx, qy, qz, qw] = q.map(f64::from);
    if !(qx.is_finite() && qy.is_finite() && qz.is_finite() && qw.is_finite()) {
        return None;
    }
    if qx * qx + qy * qy + qz * qz + qw * qw < 1e-6 {
        return None;
    }
    let siny_cosp = 2.0 * (qw * qz + qx * qy);
    let cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz);
    Some(siny_cosp.atan2(cosy_cosp) as f32)
}

/// True while the vehicle still pivots toward `target`; the stall clock pauses meanwhile.
pub(crate) fn pivot_exempt(
    pos: [f32; 3],
    target: [f32; 3],
    yaw: Option<f32>,
    floor_deg: f64,
) -> bool {
    if floor_deg <= 0.0 || !floor_deg.is_finite() {
        return false;
    }
    travel_heading_error(pos, target, yaw).is_some_and(|dpsi| dpsi >= floor_deg.to_radians())
}

/// Absolute xy heading error to `target` in rad, [0, pi]; None when there is no bearing.
fn travel_heading_error(pos: [f32; 3], target: [f32; 3], yaw: Option<f32>) -> Option<f64> {
    let yaw = yaw?;
    let dx = f64::from(target[0]) - f64::from(pos[0]);
    let dy = f64::from(target[1]) - f64::from(pos[1]);
    if !(dx.is_finite() && dy.is_finite() && yaw.is_finite()) {
        return None;
    }
    if below_heading_min_xy(pos, target) {
        return None;
    }
    Some(principal_turn(dy.atan2(dx) - f64::from(yaw)))
}

fn below_heading_min_xy(a: [f32; 3], b: [f32; 3]) -> bool {
    let dx = f64::from(b[0]) - f64::from(a[0]);
    let dy = f64::from(b[1]) - f64::from(a[1]);
    dx.is_finite() && dy.is_finite() && dx.hypot(dy) < f64::from(HEADING_MIN_XY_M)
}

fn principal_turn(d: f64) -> f64 {
    let tau = std::f64::consts::TAU;
    let d = d.rem_euclid(tau);
    if d > std::f64::consts::PI {
        tau - d
    } else {
        d
    }
}

fn liftoff_update(prev: Liftoff, pos: [f32; 3], flight_band: Option<(f32, f32)>) -> Liftoff {
    match prev {
        Liftoff::Lifted => Liftoff::Lifted,
        Liftoff::Unseen => {
            if pos[0].is_finite() && pos[1].is_finite() {
                Liftoff::Pending {
                    first_xy: [pos[0], pos[1]],
                }
            } else {
                Liftoff::Unseen
            }
        }
        Liftoff::Pending { first_xy } => {
            let in_band = flight_band.is_none_or(|(floor, _)| pos[2] >= floor);
            let moved = (pos[0] - first_xy[0]).hypot(pos[1] - first_xy[1]) >= LIFTOFF_XY_M;
            if in_band && moved {
                Liftoff::Lifted
            } else {
                prev
            }
        }
    }
}

fn stall_progress_update(
    progress: Option<(f32, Timestamp)>,
    dist: f32,
    paused: bool,
    now: Timestamp,
) -> Option<(f32, Timestamp)> {
    if paused {
        return None;
    }
    match progress {
        Some((best, since)) if now >= since && dist > best - STALL_PROGRESS_M => {
            Some((best, since))
        }
        _ => Some((dist, now)),
    }
}

fn stall_expired(progress: Option<(f32, Timestamp)>, now: Timestamp) -> bool {
    progress.is_some_and(|(_, since)| now.saturating_sub(since) >= STALL_WINDOW_NS)
}

fn below_g_min(effective: f32, g_min: u32) -> bool {
    effective < g_min as f32
}

fn ring_suppresses(ring: &VecDeque<([f32; 3], Timestamp)>, p: [f32; 3]) -> bool {
    ring.iter().any(|(q, _)| dist3(*q, p) <= RING_RADIUS_M)
}

fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[allow(clippy::too_many_arguments)]
fn select_first_feasible_unsuppressed(
    candidates: &[[f32; 3]],
    raw_gains: &[u32],
    ring: &VecDeque<([f32; 3], Timestamp)>,
    pheromones: &PheromoneMap,
    self_drone_id: DroneId,
    swarm_penalty: f32,
    resolution: f32,
    grid: &VoxelGrid,
    drone_pos: [f32; 3],
    policy: CorridorPolicy,
) -> Option<(usize, u32)> {
    if ring.is_empty() {
        return select_first_feasible_candidate(
            candidates,
            raw_gains,
            pheromones,
            self_drone_id,
            swarm_penalty,
            resolution,
            grid,
            drone_pos,
            policy,
        );
    }
    if candidates.is_empty() || raw_gains.len() != candidates.len() {
        return None;
    }
    let kept: Vec<usize> = (0..candidates.len())
        .filter(|&i| !ring_suppresses(ring, candidates[i]))
        .collect();
    let sub_c: Vec<[f32; 3]> = kept.iter().map(|&i| candidates[i]).collect();
    let sub_g: Vec<u32> = kept.iter().map(|&i| raw_gains[i]).collect();
    select_first_feasible_candidate(
        &sub_c,
        &sub_g,
        pheromones,
        self_drone_id,
        swarm_penalty,
        resolution,
        grid,
        drone_pos,
        policy,
    )
    .map(|(j, raw)| (kept[j], raw))
}

#[allow(clippy::too_many_arguments)]
fn margin_preferred_winner(
    candidates: &[[f32; 3]],
    raw_gains: &[u32],
    ring: &VecDeque<([f32; 3], Timestamp)>,
    pheromones: &PheromoneMap,
    self_drone_id: DroneId,
    swarm_penalty: f32,
    resolution: f32,
    grid: &VoxelGrid,
    drone_pos: [f32; 3],
    margin: CorridorPolicy,
    g_min: u32,
    r_best: usize,
) -> usize {
    if r_best >= candidates.len() || raw_gains.len() != candidates.len() {
        return r_best;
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
    if below_g_min(effective[r_best], g_min) {
        return r_best;
    }
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by(|&a, &b| effective[b].total_cmp(&effective[a]).then(a.cmp(&b)));
    let from = order
        .iter()
        .position(|&i| i == r_best)
        .expect("r_best is a candidate");
    order[from..]
        .iter()
        .copied()
        .take_while(|&i| !below_g_min(effective[i], g_min))
        .find(|&i| {
            !ring_suppresses(ring, candidates[i])
                && grid.corridor_clear(drone_pos, candidates[i], margin)
        })
        .unwrap_or(r_best)
}

fn format_plan_line(
    mode: Mode,
    pos: [f32; 3],
    chosen: [f32; 4],
    best_gain: u32,
    streak: u32,
    n_candidates: usize,
    committed_age_s: Option<f64>,
) -> String {
    let committed = match committed_age_s {
        Some(age) => format!(" committed={age:.2}"),
        None => " committed=none".to_string(),
    };
    format!(
        "[AETHER] Plan[{:?}]: pos=({:.2}, {:.2}, {:.2}) → target=({:.2}, {:.2}, {:.2}) \
         yaw={:.2} gain={} streak={} (of {} candidates){}",
        mode,
        pos[0],
        pos[1],
        pos[2],
        chosen[0],
        chosen[1],
        chosen[2],
        chosen[3],
        best_gain,
        streak,
        n_candidates,
        committed
    )
}

fn format_commit_release_line(
    reason: ReleaseReason,
    c: &Commit,
    now: Timestamp,
    dist: f32,
    abandons: u32,
) -> String {
    let suppressed = if reason.suppresses() {
        format!(" — ring-suppressed {} s", RING_TTL_NS / 1_000_000_000)
    } else {
        String::new()
    };
    let stalled = if reason == ReleaseReason::Stalled {
        format!(
            " (stall abandon {abandons}/{STALL_ABANDON_CAP}); pivot pause {:.2} s (cap {:.1} s{})",
            c.pivot_paused as f64 * 1e-9,
            PIVOT_PAUSE_CAP_NS as f64 * 1e-9,
            if c.pivot_paused > PIVOT_PAUSE_CAP_NS {
                ": lapsed"
            } else {
                ""
            }
        )
    } else {
        String::new()
    };
    format!(
        "[AETHER] LOCAL: commit released ({}) target=({:.2}, {:.2}, {:.2}) after {:.2} s at {:.2} \
         m{}{}",
        reason.label(),
        c.target[0],
        c.target[1],
        c.target[2],
        now.saturating_sub(c.since) as f64 * 1e-9,
        dist,
        suppressed,
        stalled
    )
}

fn format_margin_preference_line(
    target: [f32; 3],
    gain: u32,
    best: [f32; 3],
    best_gain: u32,
    cell: [i32; 3],
) -> String {
    format!(
        "[AETHER] LOCAL: R+1 preference — committing to ({:.2}, {:.2}, {:.2}) gain={} over the \
         R-feasible best ({:.2}, {:.2}, {:.2}) gain={} (its leg clears the pilot's rule but not \
         the R+1 margin: cell ({}, {}, {}))",
        target[0],
        target[1],
        target[2],
        gain,
        best[0],
        best[1],
        best[2],
        best_gain,
        cell[0],
        cell[1],
        cell[2]
    )
}

fn format_margin_wait_line(
    node: NodeId,
    at: [f32; 3],
    next: [f32; 3],
    cell: [i32; 3],
    bound: Timestamp,
) -> String {
    format!(
        "[AETHER] GLOBAL: margin wait on node {} at ({:.2}, {:.2}, {:.2}) — the drone's leg to \
         the next waypoint ({:.2}, {:.2}, {:.2}) clears the pilot's rule but not the R+1 \
         margin (cell ({}, {}, {})); the node stays the emission (not counted) until that leg \
         clears R+1, at most {:.1} s",
        node,
        at[0],
        at[1],
        at[2],
        next[0],
        next[1],
        next[2],
        cell[0],
        cell[1],
        cell[2],
        bound as f64 * 1e-9
    )
}

fn format_approach_fallback_line(
    cluster: u64,
    marginal: bool,
    goal: [f32; 3],
    from_approach_m: f32,
) -> String {
    let why = if marginal {
        "clears only the pilot's rule (R), not the R+1 margin — routing to the R+1-clear fallback"
    } else {
        "unflyable under the corridor rule — routing to the shell-clear fallback"
    };
    format!(
        "[AETHER] GLOBAL: cluster {} approach {} ({:.2}, {:.2}, {:.2}), {:.2} m from the approach",
        cluster, why, goal[0], goal[1], goal[2], from_approach_m
    )
}

fn format_route_start_preferred_line(from: NodeId, nearer: NodeId) -> String {
    format!(
        "[AETHER] GLOBAL: route start node {from} preferred over the nearer node {nearer} — the \
         drone's leg to it clears the R+1 margin, to node {nearer} only the pilot's rule (R)"
    )
}

fn format_route_start_by_cost_line(entry: &RouteEntry, start: &RouteEntry) -> String {
    let tier = if entry.margin {
        "the R+1 margin"
    } else {
        "only the pilot's rule (R) — no candidate clears the R+1 margin"
    };
    format!(
        "[AETHER] GLOBAL: route start by total cost — node {} at {:.2} m ({:.2} m of flight, \
         turns {:.0} deg) over the ranking's start node {} at {:.2} m ({:.2} m of flight, turns \
         {:.0} deg, {} hops); the drone's leg to it clears {tier}",
        entry.node,
        entry.cost(),
        entry.route_m,
        entry.turns.to_degrees(),
        start.node,
        start.cost(),
        start.route_m,
        start.turns.to_degrees(),
        start.path.len(),
    )
}

fn format_margin_wait_lapsed_line(
    node: NodeId,
    w: &MarginWait,
    waited: Timestamp,
    next: [f32; 3],
) -> String {
    format!(
        "[AETHER] GLOBAL: margin wait on node {} lapsed after {} cycles ({:.2} s{}) — popped \
         over a leg clear at the pilot's rule (R) only to the next waypoint ({:.2}, {:.2}, {:.2})",
        node,
        w.cycles,
        waited as f64 * 1e-9,
        if w.lapsed {
            "; S3-6's no-progress window: the drone stopped closing on the node"
        } else {
            ""
        },
        next[0],
        next[1],
        next[2]
    )
}

fn format_margin_wait_ended_line(node: NodeId, w: &MarginWait, waited: Timestamp) -> String {
    format!(
        "[AETHER] GLOBAL: margin wait on node {} ended after {} cycles ({:.2} s) — popped over a \
         leg clear at the R+1 margin",
        node,
        w.cycles,
        waited as f64 * 1e-9
    )
}

fn format_hold_into_wait_line(node: NodeId, cycles: u32, resumed: Option<Timestamp>) -> String {
    let tail = match resumed {
        Some(used) => format!(
            "the margin wait for R+1 resumes ({:.2} s of {:.1} s used)",
            used as f64 * 1e-9,
            MARGIN_WAIT_NS as f64 * 1e-9
        ),
        None => "a margin wait for R+1 follows".to_string(),
    };
    format!(
        "[AETHER] GLOBAL: hold on node {node} released after {cycles} cycles — the leg to the next \
         waypoint clears the pilot's rule; {tail}"
    )
}

fn format_hold_line(
    node: NodeId,
    at: [f32; 3],
    next: [f32; 3],
    cell: [i32; 3],
    wait: Option<(MarginWait, Timestamp)>,
) -> String {
    let kept = match wait {
        Some((w, _)) if w.lapsed => "; the margin wait on this node already lapsed (S3-6's \
                                     no-progress window) — the hold's next stall is S3-6's"
            .to_string(),
        Some((w, now)) => format!(
            "; the margin wait on this node keeps its clock ({:.2} s of {:.1} s used)",
            now.saturating_sub(w.since) as f64 * 1e-9,
            MARGIN_WAIT_NS as f64 * 1e-9
        ),
        None => String::new(),
    };
    format!(
        "[AETHER] GLOBAL: holding node {} at ({:.2}, {:.2}, {:.2}) — the drone's leg to the next \
         waypoint ({:.2}, {:.2}, {:.2}) is corridor-blocked at cell ({}, {}, {}); the node stays \
         the emission (not counted) until that leg clears{}",
        node, at[0], at[1], at[2], next[0], next[1], next[2], cell[0], cell[1], cell[2], kept
    )
}

fn format_uncommitted_release_line(u: &UncommittedEmission, now: Timestamp, dist: f32) -> String {
    format!(
        "[AETHER] LOCAL: uncommitted emission released ({}) target=({:.2}, {:.2}, {:.2}) after \
         {:.2} s at {:.2} m — ring-suppressed {} s",
        ReleaseReason::Refused.label(),
        u.target[0],
        u.target[1],
        u.target[2],
        now.saturating_sub(u.since) as f64 * 1e-9,
        dist,
        RING_TTL_NS / 1_000_000_000
    )
}

fn format_gain_exit_line(
    best_gain: u32,
    threshold: u32,
    ep: GlobalEpisode,
    k_exit: u32,
    displacement: f32,
    min_displacement: f32,
    cluster: Option<u64>,
) -> String {
    let a = ep.armed_at;
    format!(
        "[AETHER] GLOBAL → LOCAL: gain recovered — best feasible gain {} ≥ {} on {} \
         consecutive GLOBAL cycles (≥ {}), {:.2} m from where this GLOBAL episode armed at \
         ({:.2}, {:.2}, {:.2}) (≥ {:.2} m); route to cluster {} dropped, no visit recorded",
        best_gain,
        threshold,
        ep.gain_cycles,
        k_exit,
        displacement,
        a[0],
        a[1],
        a[2],
        min_displacement,
        cluster.map_or_else(|| "none".to_string(), |id| id.to_string())
    )
}

fn flown_sever_out_of_view(
    grid: &VoxelGrid,
    a: [f32; 3],
    b: [f32; 3],
    window: CorridorPolicy,
) -> bool {
    debug_assert_eq!(window.reach, CorridorReach::Window);
    grid.corridor_clear_evidenced(a, b, window) && grid.corridor_clear_evidenced(b, a, window)
}

fn format_flown_sever_line(a: NodeId, b: NodeId, out_of_view: bool) -> String {
    format!(
        "[AETHER] graph edge severed: {}-{} (flown edge: evidenced OCCUPIED on {} consecutive \
         grids){}",
        a,
        b,
        crate::graph::EDGE_SEVER_GRIDS,
        if out_of_view {
            " — out of view: blocked only through world memory beyond the window"
        } else {
            ""
        }
    )
}

fn format_chain_line(chain: &crate::graph::ChainBridge, graph: &TopologicalGraph) -> String {
    let at = |id: NodeId| {
        graph.position(id).map_or_else(
            || "(?)".to_string(),
            |p| format!("({:.2}, {:.2}, {:.2})", p.x, p.y, p.z),
        )
    };
    let head = |gap: &crate::graph::ChainGap, kind: &str| {
        format!(
            "[AETHER] graph chain {kind}: node {} at {} was minted out of sight of the flown \
             path's attachment node {} at {}",
            gap.node,
            at(gap.node),
            gap.attached,
            at(gap.attached)
        )
    };
    match chain {
        crate::graph::ChainBridge::Bridged {
            gap,
            nodes,
            margin,
            metres,
        } => format!(
            "{} — joined to it through {} planner-placed node{} {} ({metres:.2} m, {})",
            head(gap, "bridged"),
            nodes.len(),
            if nodes.len() == 1 { "" } else { "s" },
            nodes
                .iter()
                .map(|&w| format!("{w} at {}", at(w)))
                .collect::<Vec<_>>()
                .join(" → "),
            if *margin {
                "legs clear R+1"
            } else {
                "legs clear R only"
            }
        ),
        crate::graph::ChainBridge::Broken { gap } => format!(
            "{} — no bridge on this grid (observed FREE, corridor-clear, in band, within {:.0} m, \
             at most {} legs, each clear both ways through observed FREE): the flown chain is \
             split here",
            head(gap, "broken"),
            crate::gridpath::GRIDPATH_REACH_M,
            crate::gridpath::GRIDPATH_MAX_WAYPOINTS
        ),
    }
}

fn format_sever_bridge_line(s: &crate::graph::SeverBridge, graph: &TopologicalGraph) -> String {
    let Some((nodes, via)) = &s.bridge else {
        return format!(
            "[AETHER] graph edge unbridged: {}-{} (severed flown edge) — no bridge on this grid \
             (observed FREE, corridor-clear, in band, within {:.0} m, at most {} legs, each clear \
             both ways through observed FREE): the graph splits here unless another path joins \
             its ends",
            s.a,
            s.b,
            crate::gridpath::GRIDPATH_REACH_M,
            crate::gridpath::GRIDPATH_MAX_WAYPOINTS
        );
    };
    let at = |id: NodeId| {
        graph.position(id).map_or_else(
            || "(?)".to_string(),
            |p| format!("({:.2}, {:.2}, {:.2})", p.x, p.y, p.z),
        )
    };
    format!(
        "[AETHER] graph edge bridged: {}-{} (severed flown edge) — joined through {} \
         planner-placed node{} {} ({:.2} m, {})",
        s.a,
        s.b,
        nodes.len(),
        if nodes.len() == 1 { "" } else { "s" },
        nodes
            .iter()
            .map(|&w| format!("{w} at {}", at(w)))
            .collect::<Vec<_>>()
            .join(" → "),
        via.metres,
        if via.margin {
            "legs clear R+1"
        } else {
            "legs clear R only"
        }
    )
}

fn format_split_join_line(
    j: &crate::graph::SplitJoin,
    graph: &TopologicalGraph,
    at: &str,
) -> String {
    let pos = |id: NodeId| {
        graph.position(id).map_or_else(
            || "(?)".to_string(),
            |p| format!("({:.2}, {:.2}, {:.2})", p.x, p.y, p.z),
        )
    };
    format!(
        "[AETHER] graph split joined: node {} at {} to node {} at {} through {} planner-placed \
         node{}{} ({:.2} m, {}) — at {at}",
        j.a,
        pos(j.a),
        j.m,
        pos(j.m),
        j.nodes.len(),
        if j.nodes.len() == 1 { "" } else { "s" },
        j.nodes
            .iter()
            .map(|&w| format!(" {w} at {}", pos(w)))
            .collect::<Vec<_>>()
            .join(" →"),
        j.via.metres,
        if j.via.margin {
            "legs clear R+1"
        } else {
            "legs clear R only"
        }
    )
}

/// Sent every cycle so peers refresh one pheromone cell; a failed publish is non-fatal.
fn publish_own_intent(
    swarm: Option<&SwarmState>,
    drone_id: DroneId,
    chosen: [f32; 4],
    timestamp_nanos: Timestamp,
) {
    let Some(swarm) = swarm else {
        return;
    };
    let intent = IntentMessage {
        drone_id,
        x: chosen[0],
        y: chosen[1],
        z: chosen[2],
        timestamp: timestamp_nanos,
    };
    if let Err(e) = swarm.publish(&intent) {
        eprintln!("[AETHER] WARN: intent publish failed: {}", e);
    }
}

/// Returns `None` for non-finite input: the cast would saturate and store garbage.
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
    policy: CorridorPolicy,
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
        // The pilot's corridor rule, so a candidate the pilot would refuse is never selected.
        if grid.corridor_clear(drone_pos, candidates[i], policy) {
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

#[allow(clippy::too_many_arguments)]
fn global_route_blocked(
    path: &VecDeque<NodeId>,
    drone_pos: [f32; 3],
    via: &[[f32; 3]],
    goal: Option<[f32; 3]>,
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    policy: CorridorPolicy,
    bans: &BanView,
) -> bool {
    global_route_first_block(path, drone_pos, via, goal, graph, grid, policy, bans).is_some()
}

#[allow(clippy::too_many_arguments)]
fn global_route_first_block(
    path: &VecDeque<NodeId>,
    drone_pos: [f32; 3],
    via: &[[f32; 3]],
    goal: Option<[f32; 3]>,
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    policy: CorridorPolicy,
    bans: &BanView,
) -> Option<RouteBlock> {
    if goal.is_some_and(|g| bans.banned(g)) {
        return Some(RouteBlock::BannedGoal);
    }
    if let Some(k) = via.iter().position(|&w| bans.banned(w)) {
        return Some(RouteBlock::BannedVia(k + 1));
    }
    let mut prev_pos = drone_pos;
    let mut prev_node: Option<NodeId> = None;
    let mut passed_through = false;
    for &id in path.iter() {
        let Some(p) = graph.position(id) else {
            return Some(RouteBlock::MissingNode(id));
        };
        let next = [p.x, p.y, p.z];
        if bans.node_banned(graph, id) {
            passed_through = true;
            continue;
        }
        let blocked = match prev_node {
            Some(a) if !passed_through => {
                (!graph.edge_admissible(a, id)).then_some(RouteBlock::Edge { from: a, to: id })
            }
            _ => (!grid.corridor_clear(prev_pos, next, policy)).then_some(RouteBlock::Leg {
                from: prev_node,
                to: id,
                a: prev_pos,
                b: next,
                passed: passed_through,
            }),
        };
        if blocked.is_some() {
            return blocked;
        }
        prev_pos = next;
        prev_node = Some(id);
        passed_through = false;
    }
    if let (Some(goal), false) = (goal, via.is_empty()) {
        let n = via.len() + 1;
        let mut a = prev_pos;
        for (k, &b) in via.iter().chain(std::iter::once(&goal)).enumerate() {
            if !grid.corridor_clear(a, b, policy) {
                return Some(RouteBlock::ApproachLeg {
                    to: k + 1,
                    of: n,
                    a,
                    b,
                });
            }
            a = b;
        }
    } else if let Some(goal) = goal {
        if !grid.corridor_clear(prev_pos, goal, policy) {
            return Some(RouteBlock::FinalHop {
                from: prev_node,
                a: prev_pos,
                goal,
                passed: passed_through,
            });
        }
    } else if passed_through {
        return Some(RouteBlock::TrailingBanned);
    }
    None
}

fn pass_through_clear(
    path: &[NodeId],
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    policy: CorridorPolicy,
    bans: &BanView,
) -> bool {
    let pos = |id: NodeId| graph.position(id).map(|p| [p.x, p.y, p.z]);
    let mut prev: Option<[f32; 3]> = None;
    let mut passed_through = false;
    for &id in path {
        if bans.node_banned(graph, id) {
            passed_through = true;
            continue;
        }
        let Some(here) = pos(id) else {
            return false;
        };
        if passed_through {
            match prev {
                Some(from) if grid.corridor_clear(from, here, policy) => {}
                _ => return false,
            }
        }
        prev = Some(here);
        passed_through = false;
    }
    !passed_through
}

fn ban_route_path(
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    policy: CorridorPolicy,
    bans: &BanView,
    from: NodeId,
    to: NodeId,
) -> Option<Vec<NodeId>> {
    if bans.is_empty() {
        return graph.route_path(from, to);
    }
    let avoid = |n: NodeId| bans.node_banned(graph, n);
    let margin = graph.margin_policy(policy);
    let preferred = graph.preferred_path(from, to);
    if preferred
        .as_ref()
        .is_some_and(|p| pass_through_clear(p, graph, grid, margin, bans))
    {
        return preferred;
    }
    if let Some(p) = graph.preferred_path_avoiding(from, to, avoid) {
        return Some(p);
    }
    if let Some(p) = preferred.or_else(|| graph.shortest_path(from, to)) {
        if pass_through_clear(&p, graph, grid, policy, bans) {
            return Some(p);
        }
    }
    graph.admissible_path_avoiding(from, to, avoid)
}

fn start_under(
    drone_pos: [f32; 3],
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    rank: RankPolicy,
    view: &BanView,
) -> Option<(NodeId, HashSet<NodeId>)> {
    let from = route_start_where(drone_pos, graph, grid, rank.corridor, |id| {
        !view.node_banned(graph, id)
    })?;
    Some((from, reachable_from(graph, from)))
}

fn scorable_under(
    target: GoalTarget<'_>,
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    rank: RankPolicy,
    view: &BanView,
    start: Option<&(NodeId, HashSet<NodeId>)>,
) -> bool {
    let Some((from, reach)) = start else {
        return false;
    };
    choose_goal(target, graph, grid, rank, reach, view).is_some_and(|c| {
        routed_choice(&c, |anchor| {
            ban_route_path(graph, grid, rank.corridor, view, *from, anchor)
        })
        .is_some()
    })
}

fn route_start(
    drone_pos: [f32; 3],
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    policy: CorridorPolicy,
) -> Option<NodeId> {
    route_start_where(drone_pos, graph, grid, policy, |_| true)
}

fn route_start_where(
    drone_pos: [f32; 3],
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    policy: CorridorPolicy,
    eligible: impl Fn(NodeId) -> bool,
) -> Option<NodeId> {
    let examined = route_start_examined(drone_pos, graph, eligible);
    let k = examined
        .iter()
        .position(|&(_, _, pos)| grid.corridor_clear(drone_pos, pos, policy))?;
    let (_, nearest, nearest_pos) = examined[k];
    let margin = graph.margin_policy(policy);
    if grid.corridor_clear(drone_pos, nearest_pos, margin) {
        return Some(nearest);
    }
    // Nodes before `nearest` fail the base rule, so the margin rule too.
    let component = reachable_from(graph, nearest);
    examined[k + 1..]
        .iter()
        .find(|&&(_, id, pos)| {
            component.contains(&id) && grid.corridor_clear(drone_pos, pos, margin)
        })
        .map(|&(_, id, _)| id)
        .or(Some(nearest))
}

fn route_start_nearest_where(
    drone_pos: [f32; 3],
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    policy: CorridorPolicy,
    eligible: impl Fn(NodeId) -> bool,
) -> Option<NodeId> {
    route_start_examined(drone_pos, graph, eligible)
        .into_iter()
        .find(|&(_, _, pos)| grid.corridor_clear(drone_pos, pos, policy))
        .map(|(_, id, _)| id)
}

fn route_start_examined(
    drone_pos: [f32; 3],
    graph: &TopologicalGraph,
    eligible: impl Fn(NodeId) -> bool,
) -> Vec<(f32, NodeId, [f32; 3])> {
    let mut nodes: Vec<(f32, NodeId, [f32; 3])> = graph
        .node_ids()
        .filter(|&id| eligible(id) && !graph.stranded_replacement(id))
        .filter_map(|id| {
            let p = graph.position(id)?;
            let pos = [p.x, p.y, p.z];
            Some((dist3(drone_pos, pos), id, pos))
        })
        .collect();
    nodes.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    nodes.truncate(ANCHOR_NODE_CAP);
    nodes
}

fn path_metres(graph: &TopologicalGraph, path: &[NodeId]) -> f32 {
    let mut cost = 0.0_f32;
    for pair in path.windows(2) {
        let a = graph.position(pair[0]).expect("path node exists");
        let b = graph.position(pair[1]).expect("path node exists");
        let (dx, dy, dz) = (b.x - a.x, b.y - a.y, b.z - a.z);
        cost += (dx * dx + dy * dy + dz * dz).sqrt();
    }
    cost
}

/// Total heading change (rad) the pilot pivots through; legs too short in xy add no turn.
fn route_turns(drone_pos: [f32; 3], yaw: Option<f32>, via: &[[f32; 3]]) -> f32 {
    let mut heading: Option<f64> = yaw.filter(|y| y.is_finite()).map(f64::from);
    let mut prev = drone_pos;
    let mut total = 0.0_f64;
    for &v in via {
        let dx = f64::from(v[0]) - f64::from(prev[0]);
        let dy = f64::from(v[1]) - f64::from(prev[1]);
        prev = v;
        if !(dx.is_finite() && dy.is_finite()) || dx.hypot(dy) < f64::from(HEADING_MIN_XY_M) {
            continue;
        }
        let bearing = dy.atan2(dx);
        if let Some(h) = heading {
            total += principal_turn(bearing - h);
        }
        heading = Some(bearing);
    }
    total as f32
}

#[derive(Debug, Clone, PartialEq)]
struct RouteEntry {
    node: NodeId,
    path: Vec<NodeId>,
    /// Flight metres: drone to entry, the path's edges, then anchor to goal.
    route_m: f32,
    turns: f32,
    margin: bool,
    preferred: bool,
}

impl RouteEntry {
    fn cost(&self) -> f32 {
        self.route_m + RSTART_TURN_M_PER_RAD * self.turns
    }
}

#[allow(clippy::too_many_arguments)]
fn route_entry_via(
    drone_pos: [f32; 3],
    yaw: Option<f32>,
    ranked: &[NodeId],
    goal: [f32; 3],
    final_approach: Option<Via>,
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    policy: CorridorPolicy,
    bans: &BanView,
    min_saving: f32,
) -> Option<(RouteEntry, RouteEntry)> {
    let (&start, &anchor) = (ranked.first()?, ranked.last()?);
    let a = graph.position(anchor)?;
    let hop = route_metres(0.0, [a.x, a.y, a.z], goal, final_approach.as_ref());
    let approach_pts: &[[f32; 3]] = match &final_approach {
        Some(v) => v.points(),
        None => &[],
    };
    let margin = graph.margin_policy(policy);
    let entry = |path: Vec<NodeId>| -> Option<RouteEntry> {
        let via: Vec<[f32; 3]> = path
            .iter()
            .map(|&id| graph.position(id).map(|p| [p.x, p.y, p.z]))
            .chain(approach_pts.iter().map(|&p| Some(p)))
            .chain(std::iter::once(Some(goal)))
            .collect::<Option<_>>()?;
        Some(RouteEntry {
            node: *path.first()?,
            route_m: dist3(drone_pos, via[0]) + path_metres(graph, &path) + hop,
            turns: route_turns(drone_pos, yaw, &via),
            margin: grid.corridor_clear(drone_pos, via[0], margin),
            preferred: path.windows(2).all(|w| graph.edge_preferred(w[0], w[1]))
                && pass_through_clear(&path, graph, grid, margin, bans),
            path,
        })
    };
    let ranked_entry = entry(ranked.to_vec())?;
    let mut candidates = vec![ranked_entry.clone()];
    for (_, id, pos) in route_start_examined(drone_pos, graph, |n| !bans.node_banned(graph, n)) {
        // A moved start's leg is no graph edge, so it must cross only observed-free space.
        if id == start || !grid.corridor_clear_observed(drone_pos, pos, policy) {
            continue;
        }
        if let Some(path) = ban_route_path(graph, grid, policy, bans, id, anchor) {
            candidates.extend(entry(path).filter(|e| e.preferred || !ranked_entry.preferred));
        }
    }
    let tier = candidates.iter().any(|c| c.margin);
    let mut best: Option<&RouteEntry> = None;
    for c in candidates.iter().filter(|c| c.margin || !tier) {
        if best.is_none_or(|b| c.cost() < b.cost()) {
            best = Some(c);
        }
    }
    let best = best?;
    let keep = (ranked_entry.margin || !tier) && ranked_entry.cost() - best.cost() <= min_saving;
    let chosen = if keep { &ranked_entry } else { best }.clone();
    Some((chosen, ranked_entry))
}

/// `Unroutable` (clusters left, no route) must never read as `NoClusters` (exploration done).
#[derive(Debug, PartialEq)]
enum RouteOutcome {
    Route {
        path: VecDeque<NodeId>,
        cluster: u64,
        approach: [f32; 3],
        via: Option<Via>,
    },
    NoClusters,
    Unroutable,
}

/// (node, its position, the vertex its leg is refused to, that leg's first blocking cell).
type HeldLeg = (NodeId, [f32; 3], [f32; 3], [i32; 3]);

fn passed_after_head(path: &VecDeque<NodeId>, graph: &TopologicalGraph, bans: &BanView) -> usize {
    path.iter()
        .skip(1)
        .take_while(|&&id| bans.node_banned(graph, id))
        .count()
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct AnchorChoice {
    anchor: NodeId,
    /// `None` = shell-blocked: no examined reachable node has a clear hop to any goal.
    goal: Option<[f32; 3]>,
    kind: GoalKind,
    r_tier: Option<(NodeId, [f32; 3], GoalKind)>,
    via: Option<Via>,
}

impl AnchorChoice {
    fn kind_of(&self, goal: [f32; 3]) -> Option<GoalKind> {
        if self.goal == Some(goal) {
            Some(self.kind)
        } else {
            self.r_tier.filter(|r| r.1 == goal).map(|r| r.2)
        }
    }
}

fn reachable_from(graph: &TopologicalGraph, from: NodeId) -> HashSet<NodeId> {
    graph.reachable_from(from)
}

fn anchorable_only_beyond_inadmissible(
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    rank: RankPolicy,
    from: Option<NodeId>,
    target: GoalTarget<'_>,
    bans: &BanView,
) -> bool {
    let Some(from) = from else {
        return false;
    };
    let admissible = reachable_from(graph, from);
    let mut beyond: HashSet<NodeId> = HashSet::new();
    let mut seen: HashSet<NodeId> = HashSet::from([from]);
    let mut queue: VecDeque<NodeId> = VecDeque::from([from]);
    while let Some(id) = queue.pop_front() {
        for edge in graph.edges(id) {
            if seen.insert(edge.to) {
                if !admissible.contains(&edge.to) {
                    beyond.insert(edge.to);
                }
                queue.push_back(edge.to);
            }
        }
    }
    !beyond.is_empty()
        && choose_goal(target, graph, grid, rank, &beyond, bans).is_some_and(|c| c.goal.is_some())
}

fn anchorable_only_out_of_view(
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    rank: RankPolicy,
    from: Option<NodeId>,
    target: GoalTarget<'_>,
    bans: &BanView,
) -> bool {
    let Some(from) = from else {
        return false;
    };
    if target.vis.is_none() {
        return false;
    }
    let reach = reachable_from(graph, from);
    let blind = GoalTarget {
        vis: None,
        ..target
    };
    choose_goal(blind, graph, grid, rank, &reach, bans).is_some_and(|c| c.goal.is_some())
}

fn fallback_cells(approach: [f32; 3], grid: &VoxelGrid, rank: RankPolicy) -> Vec<[f32; 3]> {
    let res = grid.resolution();
    let center = [
        (approach[0] / res).floor() as i32,
        (approach[1] / res).floor() as i32,
        (approach[2] / res).floor() as i32,
    ];
    let reach = (rank.arrival_radius / res).ceil() as i32;
    let mut candidates: Vec<(f32, [i32; 3])> = Vec::new();
    for dx in -reach..=reach {
        for dy in -reach..=reach {
            for dz in -reach..=reach {
                let gv = [center[0] + dx, center[1] + dy, center[2] + dz];
                let state = match rank.corridor.reach {
                    CorridorReach::Window => grid.get_voxel_world(gv),
                    CorridorReach::Remembered => grid.remembered_state(gv),
                };
                if gv == center || state != Some(FREE) {
                    continue;
                }
                let c = [
                    (gv[0] as f32 + 0.5) * res,
                    (gv[1] as f32 + 0.5) * res,
                    (gv[2] as f32 + 0.5) * res,
                ];
                if let Some((lo, hi)) = rank.flight_band {
                    if !(lo..=hi).contains(&c[2]) {
                        continue;
                    }
                }
                let (ex, ey, ez) = (c[0] - approach[0], c[1] - approach[1], c[2] - approach[2]);
                let dist = (ex * ex + ey * ey + ez * ez).sqrt();
                if dist >= rank.arrival_radius {
                    continue;
                }
                if grid.occupied_within(gv, rank.corridor.clearance_cells, rank.corridor.reach) {
                    continue;
                }
                candidates.push((dist, gv));
            }
        }
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    candidates
        .into_iter()
        .map(|(_, gv)| {
            [
                (gv[0] as f32 + 0.5) * res,
                (gv[1] as f32 + 0.5) * res,
                (gv[2] as f32 + 0.5) * res,
            ]
        })
        .collect()
}

fn choose_goal(
    target: GoalTarget<'_>,
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    rank: RankPolicy,
    reachable: &HashSet<NodeId>,
    bans: &BanView,
) -> Option<AnchorChoice> {
    choose_goal_cached(
        target,
        graph,
        grid,
        rank,
        reachable,
        bans,
        &mut crate::gridpath::Cache::default(),
    )
    .map(|(choice, _)| choice)
}

/// Cached [`choose_goal`]; `true` = the budget deferred a grid-path pass, so no answer.
fn choose_goal_cached(
    target: GoalTarget<'_>,
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    rank: RankPolicy,
    reachable: &HashSet<NodeId>,
    bans: &BanView,
    cache: &mut crate::gridpath::Cache,
) -> Option<(AnchorChoice, bool)> {
    let nodes = goal_nodes(target.approach, graph, reachable, |id| {
        !bans.node_banned(graph, id)
    });
    if nodes.is_empty() {
        return None;
    }
    let (pick, r_pick, first, via, deferred) =
        goal_rule(target, &nodes, graph, grid, rank, bans, true, cache, |_| {
            true
        });
    cache.end_cluster();
    let choice = match pick {
        Some((anchor, goal, kind)) => AnchorChoice {
            anchor,
            goal: Some(goal),
            kind,
            r_tier: r_pick.filter(|&(a, g, _)| (a, g) != (anchor, goal)),
            via,
        },
        None => AnchorChoice {
            anchor: first,
            goal: None,
            kind: GoalKind::Approach,
            r_tier: None,
            via: None,
        },
    };
    Some((choice, deferred))
}

fn goal_nodes(
    approach: [f32; 3],
    graph: &TopologicalGraph,
    reachable: &HashSet<NodeId>,
    eligible: impl Fn(NodeId) -> bool,
) -> Vec<(NodeId, [f32; 3])> {
    let mut v: Vec<(f32, NodeId, [f32; 3])> = reachable
        .iter()
        .filter(|&&id| eligible(id))
        .filter_map(|&id| {
            let p = graph.position(id)?;
            let (dx, dy, dz) = (p.x - approach[0], p.y - approach[1], p.z - approach[2]);
            Some(((dx * dx + dy * dy + dz * dz).sqrt(), id, [p.x, p.y, p.z]))
        })
        .collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    v.into_iter().map(|(_, id, p)| (id, p)).collect()
}

#[allow(clippy::too_many_arguments)]
fn goal_rule(
    target: GoalTarget<'_>,
    nodes: &[(NodeId, [f32; 3])],
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    rank: RankPolicy,
    bans: &BanView,
    grid_on: bool,
    cache: &mut crate::gridpath::Cache,
    anchor_ok: impl Fn(NodeId) -> bool,
) -> GoalRuled {
    let approach = target.approach;
    #[cfg(test)]
    let los_reach = if rank.parent_goal_rule {
        CorridorReach::Window
    } else {
        rank.corridor.reach
    };
    #[cfg(not(test))]
    let los_reach = rank.corridor.reach;
    let mut preferred: Vec<(NodeId, [f32; 3])> = Vec::with_capacity(ANCHOR_NODE_CAP);
    let mut others: Vec<(NodeId, [f32; 3])> = Vec::with_capacity(ANCHOR_NODE_CAP);
    for &(id, pos) in nodes {
        if preferred.len() == ANCHOR_NODE_CAP {
            break;
        }
        if grid.line_of_sight_reach(pos, approach, los_reach) {
            preferred.push((id, pos));
        } else if others.len() < ANCHOR_NODE_CAP {
            others.push((id, pos));
        }
    }
    let order: Vec<(NodeId, [f32; 3])> = preferred
        .into_iter()
        .chain(others)
        .take(ANCHOR_NODE_CAP)
        .collect();
    let first = order.first().map_or(nodes[0].0, |n| n.0);
    let pass_a: Vec<(NodeId, [f32; 3])> = nodes
        .iter()
        .take(ANCHOR_NODE_CAP)
        .copied()
        .filter(|&(id, _)| anchor_ok(id))
        .collect();
    let pass_b: Vec<(NodeId, [f32; 3])> =
        order.into_iter().filter(|&(id, _)| anchor_ok(id)).collect();
    let view_nodes = |p: [f32; 3]| -> ViewNodes {
        let mut v: Vec<(f32, NodeId, [f32; 3])> =
            nodes.iter().map(|&(id, q)| (dist3(p, q), id, q)).collect();
        let by_dist = |a: &(f32, NodeId, [f32; 3]), b: &(f32, NodeId, [f32; 3])| {
            a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
        };
        if v.len() > VIEW_LOS_NODES {
            v.select_nth_unstable_by(VIEW_LOS_NODES - 1, by_dist);
            v.truncate(VIEW_LOS_NODES);
        }
        v.sort_by(by_dist);
        v.into_iter()
            .filter(|&(_, _, q)| grid.line_of_sight_reach(q, p, los_reach))
            .map(|(_, id, q)| (id, q))
            .take(ANCHOR_NODE_CAP)
            .filter(|&(id, _)| anchor_ok(id))
            .collect()
    };
    let nearest_node = |p: [f32; 3]| nearest_node_dist(nodes, approach, p);
    let margin = graph.margin_policy(rank.corridor);
    let anchors: Vec<(NodeId, [f32; 3])> = if grid_on {
        nodes
            .iter()
            .copied()
            .filter(|&(id, _)| anchor_ok(id))
            .collect()
    } else {
        Vec::new()
    };
    let (pick, r_pick, via, deferred) = goal_search(
        target,
        &pass_a,
        &pass_b,
        view_nodes,
        nearest_node,
        grid_on.then_some(anchors.as_slice()),
        grid,
        rank,
        bans,
        margin,
        cache,
    );
    (pick, r_pick, first, via, deferred)
}

/// (choice, parent's pick, pass B's first node, grid-path approach, deferred by budget).
type GoalRuled = (GoalPick, GoalPick, NodeId, Option<Via>, bool);

fn banned_anchor_goal(
    target: GoalTarget<'_>,
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    rank: RankPolicy,
    reachable: &HashSet<NodeId>,
    candidates: &HashSet<NodeId>,
    bans: &BanView,
) -> Option<(NodeId, [f32; 3])> {
    let nodes = goal_nodes(target.approach, graph, reachable, |_| true);
    if nodes.is_empty() || candidates.is_empty() {
        return None;
    }
    let keep_outs = BanView {
        block_cells: Vec::new(),
        ..bans.clone()
    };
    let target = match target.view {
        Some((centroid, _)) => {
            let positions = crate::viewpoint::candidate_positions(
                centroid,
                grid,
                rank.corridor.clearance_cells,
                rank.corridor.reach,
                rank.flight_band,
            );
            let examined = positions.iter().any(|&v| {
                candidates.iter().any(|&b| {
                    graph.position(b).is_some_and(|q| {
                        let key = (dist3(v, [q.x, q.y, q.z]), b);
                        nodes
                            .iter()
                            .filter(|&&(id, n)| (dist3(v, n), id) < key)
                            .take(VIEW_LOS_NODES)
                            .count()
                            < VIEW_LOS_NODES
                    })
                })
            });
            if examined {
                target
            } else {
                target.without_viewpoints()
            }
        }
        None => target,
    };
    let mut cache = crate::gridpath::Cache::default();
    goal_rule(
        target,
        &nodes,
        graph,
        grid,
        rank,
        &keep_outs,
        false,
        &mut cache,
        |id| candidates.contains(&id),
    )
    .0
    .map(|(b, g, _)| (b, g))
}

/// `nodes` must be sorted by distance to `pivot`; the triangle inequality ends the scan.
fn nearest_node_dist(nodes: &[(NodeId, [f32; 3])], pivot: [f32; 3], p: [f32; 3]) -> f32 {
    let r = dist3(p, pivot);
    let mut best = f32::INFINITY;
    for &(_, q) in nodes {
        if dist3(q, pivot) - r > best + 1e-3 {
            break;
        }
        best = best.min(dist3(p, q));
    }
    best
}

struct AnchorTable {
    from: Option<NodeId>,
    choices: HashMap<u64, AnchorChoice>,
    deferred: Vec<u64>,
}

#[allow(clippy::too_many_arguments)]
fn build_anchor_table(
    drone_pos: [f32; 3],
    frontiers: &FrontierSet,
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    max_cluster_visits: u8,
    route_skip: &HashSet<u64>,
    skip_retired: &HashSet<u64>,
    rank: RankPolicy,
    bans: &BanView,
    first: &[u64],
    unjudged: &HashSet<u64>,
) -> AnchorTable {
    let from = if bans.is_empty() {
        route_start(drone_pos, graph, grid, rank.corridor)
    } else {
        route_start_where(drone_pos, graph, grid, rank.corridor, |id| {
            !bans.node_banned(graph, id)
        })
    };
    let mut choices = HashMap::new();
    let mut deferred = Vec::new();
    if let Some(from) = from {
        let reachable = reachable_from(graph, from);
        let mut cache = crate::gridpath::Cache::budgeted(crate::gridpath::GRIDPATH_RANK_BUDGET);
        let clusters = frontiers.clusters();
        let order = first
            .iter()
            .filter_map(|id| clusters.iter().find(|c| c.id == *id))
            .chain(clusters.iter().filter(|c| !first.contains(&c.id)));
        for cluster in order {
            if cluster.visits >= max_cluster_visits
                || skip_retired.contains(&cluster.id)
                || route_skip.contains(&cluster.id)
            {
                continue;
            }
            if unjudged.contains(&cluster.id) {
                continue;
            }
            match choose_goal_cached(
                GoalTarget::of(cluster),
                graph,
                grid,
                rank,
                &reachable,
                bans,
                &mut cache,
            ) {
                Some((_, true)) => deferred.push(cluster.id),
                Some((choice, false)) => {
                    choices.insert(cluster.id, choice);
                }
                None => {}
            }
        }
    }
    AnchorTable {
        from,
        choices,
        deferred,
    }
}

type RoutedChoice = (Vec<NodeId>, NodeId, [f32; 3], Option<Via>);

fn routed_choice(
    choice: &AnchorChoice,
    mut path_to: impl FnMut(NodeId) -> Option<Vec<NodeId>>,
) -> Option<RoutedChoice> {
    let goal = choice.goal?;
    path_to(choice.anchor)
        .map(|p| (p, choice.anchor, goal, choice.via))
        .or_else(|| {
            choice
                .r_tier
                .and_then(|(anchor, g, _)| path_to(anchor).map(|p| (p, anchor, g, None)))
        })
}

/// Routes to the unretired cluster with the most cells per route metre (ties: smaller id).
#[allow(clippy::too_many_arguments)]
fn rank_clusters(
    table: &AnchorTable,
    frontiers: &FrontierSet,
    graph: &TopologicalGraph,
    grid: &VoxelGrid,
    policy: CorridorPolicy,
    bans: &BanView,
    max_cluster_visits: u8,
    route_skip: &HashSet<u64>,
    skip_retired: &HashSet<u64>,
    shell_blocked: &mut Vec<u64>,
    scored: &mut Vec<u64>,
    unrouted: &mut Vec<(u64, AnchorChoice)>,
) -> RouteOutcome {
    let mut any_unretired = false;
    type Best = (f32, VecDeque<NodeId>, u64, [f32; 3], Option<Via>);
    let mut best: Option<Best> = None;
    let mut paths: HashMap<NodeId, Option<Vec<NodeId>>> = HashMap::new();
    for cluster in frontiers.clusters() {
        if cluster.visits >= max_cluster_visits || skip_retired.contains(&cluster.id) {
            continue;
        }
        any_unretired = true;
        if route_skip.contains(&cluster.id) {
            continue;
        }
        let Some(from) = table.from else {
            continue;
        };
        let Some(choice) = table.choices.get(&cluster.id) else {
            continue;
        };
        if choice.goal.is_none() {
            shell_blocked.push(cluster.id);
            continue;
        }
        let routed = routed_choice(choice, |anchor| {
            paths
                .entry(anchor)
                .or_insert_with(|| ban_route_path(graph, grid, policy, bans, from, anchor))
                .clone()
        });
        let Some((path, anchor, goal, via)) = routed else {
            // Only bans can leave a goal unreached: the anchor comes from the reachable set.
            unrouted.push((cluster.id, *choice));
            continue;
        };
        scored.push(cluster.id);
        let anchor_pos = graph.position(anchor).expect("anchor exists");
        let cost = route_metres(
            path_metres(graph, &path),
            [anchor_pos.x, anchor_pos.y, anchor_pos.z],
            goal,
            via.as_ref(),
        );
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
            best = Some((score, VecDeque::from(path), cluster.id, goal, via));
        }
    }
    if !any_unretired {
        return RouteOutcome::NoClusters;
    }
    match best {
        Some((_, path, cluster, approach, via)) => RouteOutcome::Route {
            path,
            cluster,
            approach,
            via,
        },
        None => RouteOutcome::Unroutable,
    }
}

fn route_metres(path_m: f32, anchor: [f32; 3], goal: [f32; 3], via: Option<&Via>) -> f32 {
    path_m + via.map_or_else(|| dist3(anchor, goal), |v| v.metres)
}

/// Counts (live, retired) clusters; retired is a subset of live.
fn live_retired_counts(
    frontiers: &FrontierSet,
    max_visits: u8,
    skip_retired: &HashSet<u64>,
) -> (usize, usize) {
    let clusters = frontiers.clusters();
    let live = clusters.len();
    // Must match the retirement test in `rank_clusters`.
    let retired = clusters
        .iter()
        .filter(|c| c.visits >= max_visits || skip_retired.contains(&c.id))
        .count();
    (live, retired)
}

fn retired_ids(frontiers: &FrontierSet, max_visits: u8, skip_retired: &HashSet<u64>) -> Vec<u64> {
    frontiers
        .clusters()
        .iter()
        .filter(|c| c.visits >= max_visits || skip_retired.contains(&c.id))
        .map(|c| c.id)
        .collect()
}

fn done_retired_note(retired: usize) -> &'static str {
    if retired > 0 {
        " — retired clusters remain — NOT completion evidence"
    } else {
        ""
    }
}

/// Min ns between re-proofs of a weakened residue label; bounds cost and DONE flapping.
const RESIDUE_RECHECK_NS: Timestamp = 2_000_000_000;

/// Min ns before re-searching a cluster whose search spent its ray budget.
const RESIDUE_RETRY_NS: Timestamp = 10_000_000_000;

/// Residue work per planning cycle, in `residue::Meter` units (about 1 ns each).
const RESIDUE_SLICE_UNITS: u64 = 20_000_000;

#[derive(Debug, Clone, PartialEq)]
enum LiveVerdict {
    Observable(Witness),
    Doubt { why: DoubtReason, at: Timestamp },
}

#[derive(Debug, Clone, PartialEq)]
struct ResidueRecord {
    cells: Vec<GVox>,
    proof: ResidueProof,
    proved_at: Timestamp,
    pending: bool,
    scan: Option<WeakScan>,
    queued: Option<DirtyBox>,
}

impl ResidueRecord {
    fn new(cells: Vec<GVox>, proof: ResidueProof, proved_at: Timestamp) -> Self {
        ResidueRecord {
            cells,
            proof,
            proved_at,
            pending: false,
            scan: None,
            queued: None,
        }
    }

    fn unscanned(&self) -> bool {
        self.scan.is_some() || self.queued.is_some()
    }

    fn queue_dirt(&mut self, d: DirtyBox) {
        let b = &self.proof.bounds;
        let lo = [0, 1, 2].map(|k| b.lo[k].max(d.0[k]));
        let hi = [0, 1, 2].map(|k| b.hi[k].min(d.1[k]));
        if (0..3).all(|k| lo[k] <= hi[k]) {
            self.queued = Some(dirty_union(self.queued, (lo, hi)));
        }
    }

    /// Returns false if the meter ran out before the scans finished.
    fn scan_step(&mut self, grid: &VoxelGrid, policy: &ResiduePolicy, meter: &mut Meter) -> bool {
        while !self.pending {
            if self.scan.is_none() {
                match self.queued.take() {
                    Some(d) => self.scan = WeakScan::new(&self.proof, d),
                    None => return true,
                }
                continue;
            }
            let scan = self.scan.as_mut().expect("a scan");
            match scan.step(&self.proof, grid, policy, meter) {
                Some(true) => {
                    self.pending = true;
                    self.scan = None;
                    self.queued = None;
                }
                Some(false) => self.scan = None,
                None => return false,
            }
        }
        true
    }
}

#[derive(Debug, Clone)]
struct ResidueJob {
    cells: Vec<GVox>,
    job: ProofJob,
    started_at: Timestamp,
    dirty_since: Option<DirtyBox>,
    outcome: Option<(ResidueVerdict, u64)>,
    done_wait: bool,
}

impl ResidueJob {
    fn new(cells: Vec<GVox>, job: ProofJob, started_at: Timestamp) -> Self {
        ResidueJob {
            cells,
            job,
            started_at,
            dirty_since: None,
            outcome: None,
            done_wait: false,
        }
    }

    fn running(&self) -> bool {
        self.outcome.is_none()
    }
}

/// One DONE-entry episode; it waits only for the jobs fixed at its first call.
#[derive(Debug, Clone, PartialEq)]
struct DoneEntry {
    since: Timestamp,
    last: Timestamp,
    deferred: u32,
    forced: Vec<u64>,
    logged: Option<(Vec<u64>, Vec<u64>)>,
}

fn dirty_union(a: Option<DirtyBox>, (lo, hi): DirtyBox) -> DirtyBox {
    match a {
        None => (lo, hi),
        Some((a, b)) => (
            [0, 1, 2].map(|k| a[k].min(lo[k])),
            [0, 1, 2].map(|k| b[k].max(hi[k])),
        ),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Work {
    DoneEntry,
    Scans,
    Reproofs,
    Firsts,
}

fn step_jobs<'a>(
    grid: &VoxelGrid,
    jobs: impl Iterator<Item = &'a mut ResidueJob>,
    meter: &mut Meter,
    done: bool,
) {
    for job in jobs {
        if job.running() && (job.done_wait || !done) {
            job.outcome = job.job.step(grid, meter);
        }
    }
}

fn residue_work(
    grid: &VoxelGrid,
    book: &mut ResidueBook,
    policy: &ResiduePolicy,
    kind: Work,
    meter: &mut Meter,
) {
    match kind {
        Work::DoneEntry => {
            step_jobs(grid, book.reproofs.values_mut(), meter, true);
            step_jobs(grid, book.firsts.iter_mut().map(|(_, j)| j), meter, true);
        }
        Work::Scans => {
            for rec in book.records.values_mut() {
                if !rec.scan_step(grid, policy, meter) {
                    return;
                }
            }
        }
        Work::Reproofs => step_jobs(grid, book.reproofs.values_mut(), meter, false),
        Work::Firsts => step_jobs(grid, book.firsts.iter_mut().map(|(_, j)| j), meter, false),
    }
}

fn residue_busy(book: &ResidueBook, kind: Work) -> bool {
    match kind {
        Work::DoneEntry => book
            .reproofs
            .values()
            .chain(book.firsts.iter().map(|(_, j)| j))
            .any(|j| j.done_wait && j.running()),
        Work::Scans => book.records.values().any(|r| !r.pending && r.unscanned()),
        Work::Reproofs => book.reproofs.values().any(ResidueJob::running),
        Work::Firsts => book.firsts.iter().any(|(_, j)| j.running()),
    }
}

#[derive(Debug, Default)]
struct ResidueBook {
    verdicts: HashMap<u64, LiveVerdict>,
    /// Ordered for deterministic iteration.
    records: BTreeMap<u64, ResidueRecord>,
    dirty: Option<DirtyBox>,
    deferred: Vec<u64>,
    firsts: VecDeque<(u64, ResidueJob)>,
    reproofs: BTreeMap<u64, ResidueJob>,
    meter: Option<(Timestamp, Meter)>,
    done_entry: Option<DoneEntry>,
    /// Diagnostics only; no decision reads it.
    trail: UnobsTrail,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrailVerdict {
    Observable {
        pose: GVox,
        f: GVox,
        u: GVox,
        front: bool,
    },
    Doubt(DoubtReason),
    Deferred,
    Residue,
}

impl TrailVerdict {
    fn of(v: &LiveVerdict, needs_front: &dyn Fn(&Witness) -> bool) -> Self {
        match v {
            LiveVerdict::Observable(w) => TrailVerdict::Observable {
                pose: w.pose,
                f: w.target.f,
                u: w.target.u,
                front: needs_front(w),
            },
            LiveVerdict::Doubt { why, .. } => TrailVerdict::Doubt(*why),
        }
    }

    fn released(v: &LiveVerdict) -> Self {
        Self::of(v, &|_| false)
    }

    fn live(
        book_verdicts: &HashMap<u64, LiveVerdict>,
        deferred: &HashSet<u64>,
        id: u64,
        needs_front: &dyn Fn(&Witness) -> bool,
    ) -> Option<Self> {
        if deferred.contains(&id) {
            return Some(TrailVerdict::Deferred);
        }
        book_verdicts
            .get(&id)
            .map(|v| TrailVerdict::of(v, needs_front))
    }
}

/// Verdict log: one line per live cluster each time its verdict changes.
#[derive(Debug, Default)]
struct UnobsTrail {
    logged: HashMap<u64, TrailVerdict>,
    #[cfg(test)]
    last_line: HashMap<u64, String>,
}

impl UnobsTrail {
    fn note(&mut self, id: u64, v: TrailVerdict, _line: &str) {
        self.logged.insert(id, v);
        #[cfg(test)]
        self.last_line.insert(id, _line.to_string());
    }

    fn last(&self, id: u64) -> Option<TrailVerdict> {
        self.logged.get(&id).copied()
    }

    fn change(&mut self, id: u64, v: TrailVerdict, res: f32) -> Option<String> {
        if self.logged.get(&id) == Some(&v) {
            return None;
        }
        let line = format_unobs_trail_line(id, v, res);
        self.note(id, v, &line);
        Some(line)
    }

    fn observe(
        &mut self,
        verdicts: &HashMap<u64, LiveVerdict>,
        deferred: &[u64],
        live: &[FrontierCluster],
        residue: &[FrontierCluster],
        res: f32,
        needs_front: &dyn Fn(&Witness) -> bool,
    ) -> Vec<String> {
        let deferred: HashSet<u64> = deferred.iter().copied().collect();
        let mut lines = Vec::new();
        for c in live {
            let Some(v) = TrailVerdict::live(verdicts, &deferred, c.id, needs_front) else {
                continue;
            };
            lines.extend(self.change(c.id, v, res));
        }
        let keep: HashSet<u64> = live.iter().chain(residue).map(|c| c.id).collect();
        self.logged.retain(|id, _| keep.contains(id));
        #[cfg(test)]
        self.last_line.retain(|id, _| keep.contains(id));
        lines
    }

    #[cfg(test)]
    fn check_current(
        &self,
        verdicts: &HashMap<u64, LiveVerdict>,
        deferred: &[u64],
        live: &[FrontierCluster],
        residue: &[FrontierCluster],
        res: f32,
        needs_front: &dyn Fn(&Witness) -> bool,
    ) {
        for c in residue {
            if let Some(line) = self.last_line.get(&c.id) {
                assert_eq!(
                    parse_unobs_verdict_line(line, res),
                    Some((c.id, TrailVerdict::Residue)),
                    "UNOBS-LOG: residue cluster {}'s last line: {line}",
                    c.id
                );
            }
        }
        let deferred: HashSet<u64> = deferred.iter().copied().collect();
        for c in live {
            let held = TrailVerdict::live(verdicts, &deferred, c.id, needs_front);
            assert!(
                held.is_some(),
                "UNOBS-LOG: live cluster {} unjudged and not deferred",
                c.id
            );
            let line = self.last_line.get(&c.id).unwrap_or_else(|| {
                panic!(
                    "UNOBS-LOG: live cluster {} ({held:?}) has no UNOBS line",
                    c.id
                )
            });
            assert_eq!(
                parse_unobs_verdict_line(line, res),
                Some((c.id, held.expect("judged"))),
                "UNOBS-LOG: the last line on cluster {} is not its verdict: {line}",
                c.id
            );
        }
    }
}

fn format_unobs_witness(pose: GVox, f: GVox, u: GVox, res: f32) -> String {
    let p = pose.map(|v| (v as f32 + 0.5) * res);
    format!(
        "a pose at ({:.2}, {:.2}, {:.2}) images its UNKNOWN face ({}, {}, {})->({}, {}, {})",
        p[0], p[1], p[2], f[0], f[1], f[2], u[0], u[1], u[2]
    )
}

/// The voxel in front of the face between `f` and `u`, on f's side.
fn front_voxel(f: GVox, u: GVox) -> GVox {
    [0, 1, 2].map(|k| 2 * f[k] - u[k])
}

fn format_unobs_front(f: GVox, u: GVox, front: bool) -> String {
    if !front {
        return String::new();
    }
    let w = front_voxel(f, u);
    format!(
        " through its OCCUPIED front voxel ({}, {}, {})",
        w[0], w[1], w[2]
    )
}

fn format_unobs_trail_line(id: u64, v: TrailVerdict, res: f32) -> String {
    match v {
        TrailVerdict::Observable { pose, f, u, front } => format!(
            "[AETHER] UNOBS: cluster {id} observable — {}{} — stays a cluster",
            format_unobs_witness(pose, f, u, res),
            format_unobs_front(f, u, front)
        ),
        TrailVerdict::Doubt(why) => format!(
            "[AETHER] UNOBS: cluster {id} in doubt — {} — stays a cluster (U3: any doubt keeps it one)",
            why.as_str()
        ),
        TrailVerdict::Deferred => format!(
            "[AETHER] UNOBS: cluster {id} deferred — its first proof is in progress, sliced over \
             planning cycles — stays a cluster, unjudged: never ranked until its verdict lands"
        ),
        TrailVerdict::Residue => format!("[AETHER] UNOBS: cluster {id} is unobservable residue"),
    }
}

fn format_unobs_done_deferred_line(reproofs: &[u64], firsts: &[u64]) -> String {
    let ids = |v: &[u64]| {
        v.iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut parts = Vec::new();
    if !reproofs.is_empty() {
        parts.push(format!(
            "the re-proof of residue cluster(s) {} (held)",
            ids(reproofs)
        ));
    }
    if !firsts.is_empty() {
        parts.push(format!(
            "the first proof of cluster(s) {} (live)",
            ids(firsts)
        ));
    }
    format!(
        "[AETHER] UNOBS: DONE deferred — {} in progress — the DONE entry waits for their verdicts",
        parts.join("; ")
    )
}

fn format_unobs_done_deferral_end_line(
    cycles: u32,
    span: Timestamp,
    forced: &[u64],
    entered: bool,
) -> String {
    let forced = if forced.is_empty() {
        "none".to_string()
    } else {
        forced
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "[AETHER] UNOBS: DONE deferral over after {cycles} cycle(s), {:.2} s — re-proofs forced: \
         {forced} — {}",
        span as f64 * 1e-9,
        if entered {
            "DONE entered"
        } else {
            "the entry left (a ranking read a live unretired cluster, or none ran)"
        }
    )
}

fn format_unobs_done_retired_line(retired: &[(u64, Option<TrailVerdict>)], res: f32) -> String {
    let ids: Vec<String> = retired.iter().map(|r| r.0.to_string()).collect();
    let last: Vec<String> = retired
        .iter()
        .map(|&(id, v)| {
            let what = match v {
                Some(TrailVerdict::Observable { pose, f, u, front }) => format!(
                    "observable ({}{})",
                    format_unobs_witness(pose, f, u, res),
                    format_unobs_front(f, u, front)
                ),
                Some(TrailVerdict::Doubt(why)) => format!("in doubt ({})", why.as_str()),
                Some(TrailVerdict::Deferred) => "deferred".to_string(),
                Some(TrailVerdict::Residue) => "residue".to_string(),
                None => "unjudged".to_string(),
            };
            format!("{id} {what}")
        })
        .collect();
    format!(
        "[AETHER] UNOBS: DONE leaves {} retired cluster(s), ids {} — the last verdict of each: {} — \
         each one's trail is its UNOBS lines",
        retired.len(),
        ids.join(", "),
        last.join("; ")
    )
}

#[cfg(test)]
fn parse_unobs_verdict_line(line: &str, res: f32) -> Option<(u64, TrailVerdict)> {
    let id_after = |prefix: &str| -> Option<(u64, &str)> {
        let rest = line.strip_prefix(prefix)?;
        let (id, tail) = rest.split_once(' ')?;
        Some((id.parse().ok()?, tail))
    };
    let witness = |s: &str| -> Option<TrailVerdict> {
        let s = s.strip_prefix("a pose at (")?;
        let (p, s) = s.split_once(") images its UNKNOWN face (")?;
        let (f, s) = s.split_once(")->(")?;
        let (u, rest) = s.split_once(')')?;
        let nums = |t: &str| -> Option<Vec<f32>> {
            t.split(", ").map(|x| x.parse::<f32>().ok()).collect()
        };
        let cell = |t: &str| -> Option<GVox> {
            let v: Vec<i32> = t
                .split(", ")
                .map(|x| x.parse().ok())
                .collect::<Option<_>>()?;
            v.try_into().ok()
        };
        let p = nums(p)?;
        let pose: GVox = [0, 1, 2].map(|k| (p[k] / res).floor() as i32);
        let (f, u) = (cell(f)?, cell(u)?);
        let front = match rest.strip_prefix(" through its OCCUPIED front voxel (") {
            Some(t) => {
                let (w, _) = t.split_once(')')?;
                if cell(w)? != front_voxel(f, u) {
                    return None;
                }
                true
            }
            None => false,
        };
        Some(TrailVerdict::Observable { pose, f, u, front })
    };
    let reason = |s: &str| -> Option<DoubtReason> {
        [
            DoubtReason::NoBand,
            DoubtReason::MemberOutOfWindow,
            DoubtReason::HorizonTarget,
            DoubtReason::NoTarget,
            DoubtReason::Unreadable,
            DoubtReason::Budget,
            DoubtReason::MemberChanged,
        ]
        .into_iter()
        .find(|r| r.as_str() == s)
    };
    if let Some((id, tail)) = id_after("[AETHER] UNOBS: cluster ") {
        if tail.starts_with("is unobservable residue") {
            return Some((id, TrailVerdict::Residue));
        }
        if let Some(t) = tail.strip_prefix("observable — ") {
            return Some((id, witness(t)?));
        }
        if let Some(t) = tail.strip_prefix("in doubt — ") {
            let (why, _) = t.split_once(" — stays a cluster")?;
            return Some((id, TrailVerdict::Doubt(reason(why)?)));
        }
        if tail.starts_with("deferred — ") {
            return Some((id, TrailVerdict::Deferred));
        }
        return None;
    }
    if let Some((id, tail)) = id_after("[AETHER] UNOBS: residue cluster ") {
        let t = tail.strip_prefix("released — its search box changed: ")?;
        if let Some(t) = t.strip_prefix("no longer provable (") {
            let (why, _) = t.split_once(") — back in the live set")?;
            return Some((id, TrailVerdict::Doubt(reason(why)?)));
        }
        return Some((id, witness(t)?));
    }
    None
}

impl ResidueBook {
    fn note_dirty(&mut self, dirty: Option<DirtyBox>) {
        let Some(d) = dirty else {
            return;
        };
        self.dirty = Some(dirty_union(self.dirty, d));
        for job in self
            .reproofs
            .values_mut()
            .chain(self.firsts.iter_mut().map(|(_, j)| j))
        {
            job.dirty_since = Some(dirty_union(job.dirty_since, d));
        }
    }

    fn is_unjudged(&self, id: u64) -> bool {
        !self.verdicts.contains_key(&id) && self.firsts.iter().any(|(j, _)| *j == id)
    }

    fn unjudged(&self) -> Vec<u64> {
        self.firsts
            .iter()
            .map(|(id, _)| *id)
            .filter(|id| !self.verdicts.contains_key(id))
            .collect()
    }

    fn unjudged_unretired(
        &self,
        frontiers: &FrontierSet,
        max_visits: u8,
        skip_retired: &HashSet<u64>,
    ) -> usize {
        frontiers
            .clusters()
            .iter()
            .filter(|c| c.visits < max_visits && !skip_retired.contains(&c.id))
            .filter(|c| self.is_unjudged(c.id))
            .count()
    }

    fn idle(&self) -> bool {
        self.reproofs.is_empty()
            && self.firsts.is_empty()
            && self.records.values().all(|r| !r.unscanned())
    }

    fn done_waiting(&self) -> (Vec<u64>, Vec<u64>) {
        (
            self.reproofs
                .iter()
                .filter(|(_, j)| j.done_wait && j.running())
                .map(|(id, _)| *id)
                .collect(),
            self.firsts
                .iter()
                .filter(|(_, j)| j.done_wait && j.running())
                .map(|(id, _)| *id)
                .collect(),
        )
    }
}

const SKIN_V_LABEL_TEXT: &str =
    "; U3-V: after an unseen dwell at its region a pose counts only if it also passes the VIS bar";

fn format_skin_v_clause(p: &ResidueProof) -> String {
    match p.bar {
        Some(b) => format!(
            "{SKIN_V_LABEL_TEXT} — best {} of {} sampled members seen, {} poses pass",
            b.best, b.sampled, b.passing
        ),
        None => String::new(),
    }
}

fn format_skin_v_claim(p: &ResidueProof) -> String {
    match p.bar {
        Some(b) => format!(
            " that passes the VIS bar (>= {} of {} sampled members seen)",
            crate::viewpoint::bar_need(b.sampled as usize),
            b.sampled
        ),
        None => String::new(),
    }
}

fn format_residue_label_line(
    c: &FrontierCluster,
    p: &ResidueProof,
    inherited: Option<u64>,
) -> String {
    let (lo, hi) = c.aabb;
    let (how, claim) = match inherited {
        Some(from) => (
            format!(
                " (inherited from residue cluster {from}: its cells and faces a subset, its search \
                 box no weaker)"
            ),
            String::new(),
        ),
        None => (
            format!(
                " ({} poses, {} rays{})",
                p.poses,
                p.rays,
                format_skin_v_clause(p)
            ),
            format_skin_v_claim(p),
        ),
    };
    format!(
        "[AETHER] UNOBS: cluster {} is unobservable residue — {} cells, centroid ({:.2}, {:.2}, \
         {:.2}), box ({:.2}, {:.2}, {:.2})..({:.2}, {:.2}, {:.2}): no flyable pose (in band, \
         shell-clear, reachable){} within {:.1} m images any of its {} UNKNOWN faces at >= {:.0} \
         deg{} — removed from the live set: never retired, never routed to",
        c.id,
        c.cells.len(),
        c.centroid[0],
        c.centroid[1],
        c.centroid[2],
        lo[0],
        lo[1],
        lo[2],
        hi[0],
        hi[1],
        hi[2],
        claim,
        p.range_m,
        p.targets.len(),
        crate::residue::MIN_INCIDENCE_DEG,
        how
    )
}

/// Logged when a re-proof keeps a label under a different rule than its stored proof.
fn format_residue_hold_line(id: u64, p: &ResidueProof) -> String {
    let (rule, why) = match p.bar {
        Some(_) => ("U3-V", "an unseen dwell marked its region"),
        None => (
            "U3's letter",
            "its region no longer marked by an unseen dwell",
        ),
    };
    format!(
        "[AETHER] UNOBS: residue cluster {id} held under {rule} — {why}: its re-proof found no \
         flyable pose (in band, shell-clear, reachable){} within {:.1} m imaging any of its {} \
         UNKNOWN faces at >= {:.0} deg ({} poses, {} rays{}) — stays residue",
        format_skin_v_claim(p),
        p.range_m,
        p.targets.len(),
        crate::residue::MIN_INCIDENCE_DEG,
        p.poses,
        p.rays,
        format_skin_v_clause(p)
    )
}

fn format_residue_release_line(id: u64, why: &LiveVerdict, res: f32) -> String {
    let reason = match why {
        LiveVerdict::Observable(w) => {
            let p = w.pose.map(|v| (v as f32 + 0.5) * res);
            format!(
                "a pose at ({:.2}, {:.2}, {:.2}) images its UNKNOWN face ({}, {}, {})->({}, {}, {})",
                p[0], p[1], p[2], w.target.f[0], w.target.f[1], w.target.f[2], w.target.u[0],
                w.target.u[1], w.target.u[2]
            )
        }
        LiveVerdict::Doubt { why, .. } => format!("no longer provable ({})", why.as_str()),
    };
    format!(
        "[AETHER] UNOBS: residue cluster {id} released — its search box changed: {reason} — back in \
         the live set"
    )
}

fn format_residue_dissolved_line(id: u64, cells: usize) -> String {
    format!(
        "[AETHER] UNOBS: residue cluster {id} dissolved — one of its {cells} cells changed state \
         under observation; its successors are judged afresh"
    )
}

fn format_residue_done_line(clusters: &[FrontierCluster]) -> String {
    let cells: usize = clusters.iter().map(|c| c.cells.len()).sum();
    let ids: Vec<String> = clusters.iter().map(|c| c.id.to_string()).collect();
    format!(
        "[AETHER] UNOBS: DONE with {} unobservable residue cluster(s), {} cells (ids {}) — reported, \
         not clusters (U3): never retired, not completion counter-evidence",
        clusters.len(),
        cells,
        ids.join(", ")
    )
}

/// Explicit comparisons, not f32::clamp, so an inverted or NaN band never panics.
fn clamp_z_to_flight_band(z: f32, flight_band: Option<(f32, f32)>) -> f32 {
    match flight_band {
        None => z,
        Some((lo, hi)) => {
            if z < lo {
                lo
            } else if z > hi {
                hi
            } else {
                z
            }
        }
    }
}

/// Bit comparison so a NaN z passes through without a warning.
fn band_guarded_global_z(raw_z: f32, flight_band: Option<(f32, f32)>, channel: &str) -> f32 {
    let z = clamp_z_to_flight_band(raw_z, flight_band);
    if let Some((lo, hi)) = flight_band {
        if z.to_bits() != raw_z.to_bits() {
            eprintln!(
                "[AETHER] WARN: GLOBAL emission z clamped ({}): raw z={:.2} → {:.2}, \
                 flight band [{:.1},{:.1}] — an out-of-band GLOBAL source exists \
                 upstream (D-R5-7 class); never routine",
                channel, raw_z, z, lo, hi
            );
        }
    }
    z
}

impl PlannerState {
    fn graph_cycle(
        &mut self,
        pos: [f32; 3],
        dirty: Option<crate::voxel_grid::DirtyBox>,
        recentered: bool,
        timestamp_nanos: Timestamp,
    ) {
        self.bridge_memo_observe(dirty, recentered);
        // Edge creation reads the window; admissibility reads the remembered map beyond it.
        let policy = self.config.corridor_policy();
        let waited_before = self.graph.wait_cycles();
        let minted = self.graph.track_pose(pos, &self.grid, policy);
        match (waited_before, self.graph.wait_cycles()) {
            (0, 1) => self.graph_line(format!(
                "[AETHER] graph attachment waiting: node {} is not visible from the flown path \
                 at ({:.2}, {:.2}, {:.2}) and no crumb is mintable — retried every cycle",
                self.graph.attached_node().map_or(-1, i64::from),
                pos[0],
                pos[1],
                pos[2]
            )),
            (n, 0) if n > 0 => self.graph_line(format!(
                "[AETHER] graph attachment resumed after {n} waiting cycles (attached to node {})",
                self.graph.attached_node().map_or(-1, i64::from)
            )),
            _ => {}
        }
        for m in &minted {
            let Some(p) = self.graph.position(m.id) else {
                continue;
            };
            if let (true, Some(to)) = (m.crumb, m.joined_to) {
                self.graph_line(format!(
                    "[AETHER] graph crumb minted: node {} at ({:.2}, {:.2}, {:.2}) joined to \
                     node {} (flown path at ({:.2}, {:.2}, {:.2}))",
                    m.id, p.x, p.y, p.z, to, pos[0], pos[1], pos[2]
                ));
            }
            maybe_publish_new_graph_node(
                self.swarm.as_ref(),
                self.drone_id,
                Some(m.id),
                [p.x, p.y, p.z],
                timestamp_nanos,
            );
        }
        if let Some(chain) =
            self.graph
                .bridge_chain_gap(&self.grid, policy, self.config.routing_policy())
        {
            let line = format_chain_line(&chain, &self.graph);
            self.graph_line(line);
        }
        if let (false, Some(seed)) = (minted.is_empty(), self.graph.attached_node()) {
            if let Some(j) =
                self.graph
                    .join_across_split(seed, &self.grid, policy, self.config.routing_policy())
            {
                let line = format_split_join_line(&j, &self.graph, "a mint");
                self.graph_line(line);
            }
        }
        let demoted_before = self.graph.demoted_segments();
        let changes =
            self.graph
                .observe_edges(&self.grid, self.config.routing_policy(), dirty, recentered);
        for (from, to) in demoted_before {
            if !self.graph.is_demoted(from, to) {
                self.graph_line(format!(
                    "[AETHER] graph segment re-preferred: {from}→{to} (the corridor rule clears it \
                     from node {from} again)"
                ));
            }
        }
        for change in changes {
            let line = match (change.severed, change.chain) {
                (true, true) => {
                    let out_of_view =
                        match (self.graph.position(change.a), self.graph.position(change.b)) {
                            (Some(p), Some(q)) => flown_sever_out_of_view(
                                &self.grid,
                                [p.x, p.y, p.z],
                                [q.x, q.y, q.z],
                                self.config.corridor_policy(),
                            ),
                            _ => false,
                        };
                    format_flown_sever_line(change.a, change.b, out_of_view)
                }
                (true, false) => format!(
                    "[AETHER] graph edge blocked: {}-{} (unflown edge: the corridor rule \
                     blocks it on this grid)",
                    change.a, change.b
                ),
                (false, true) => format!(
                    "[AETHER] graph edge re-admitted: {}-{} (flown edge: evidenced-clear)",
                    change.a, change.b
                ),
                (false, false) => format!(
                    "[AETHER] graph edge re-admitted: {}-{} (unflown edge: the corridor rule \
                     clears it)",
                    change.a, change.b
                ),
            };
            self.graph_line(line);
            if change.severed && change.chain {
                if let Some(s) = self.graph.bridge_severed_edge(
                    change.a,
                    change.b,
                    &self.grid,
                    policy,
                    self.config.routing_policy(),
                ) {
                    let line = format_sever_bridge_line(&s, &self.graph);
                    self.graph_line(line);
                }
            }
        }
    }

    fn graph_line(&mut self, line: String) {
        eprintln!("{line}");
        #[cfg(test)]
        self.graph_lines.push(line);
    }

    /// None when a cluster was revived (DONE deferred), else the ids still unroutable.
    fn revive_routing_retired(
        &mut self,
        from: Option<NodeId>,
        rank: RankPolicy,
        bans: &BanView,
    ) -> Option<Vec<u64>> {
        let start = from.map(|f| (f, reachable_from(&self.graph, f)));
        let mut revived = false;
        let mut cut = Vec::new();
        for c in self.frontiers.clusters() {
            let Some(&(Some(reason), n)) = self.routing_retired.get(&c.id) else {
                continue;
            };
            if c.visits >= self.config.max_cluster_visits || !self.skip_retired.contains(&c.id) {
                continue;
            }
            let routable = !self.route_skip.contains_key(&c.id)
                && !self.residue.is_unjudged(c.id)
                && scorable_under(
                    GoalTarget::of(c),
                    &self.graph,
                    &self.grid,
                    rank,
                    bans,
                    start.as_ref(),
                );
            if !routable {
                cut.push(c.id);
                continue;
            }
            if n >= REVIVE_CAP {
                continue;
            }
            self.skip_retired.remove(&c.id);
            self.rank_skips.remove(&c.id);
            self.ban_blocked.remove(&c.id);
            self.ring_blocked.remove(&c.id);
            self.routing_retired.insert(c.id, (None, n + 1));
            revived = true;
            let line = format!(
                "[AETHER] cluster revived: {} at ({:.2}, {:.2}, {:.2}) — retired {reason}, \
                 routable again from node {} before DONE (revival {} of {REVIVE_CAP})",
                c.id,
                c.approach[0],
                c.approach[1],
                c.approach[2],
                from.map_or(-1, i64::from),
                n + 1
            );
            eprintln!("{line}");
            #[cfg(test)]
            self.revive_lines.push(line);
        }
        (!revived).then_some(cut)
    }

    fn route_skipped_ids(&self) -> HashSet<u64> {
        self.route_skip.keys().copied().collect()
    }

    fn expire_route_skips(&mut self, now: Timestamp) {
        self.route_skip
            .retain(|_, expiry| expiry.is_none_or(|t| t > now));
    }

    fn reset_global_stall(&mut self) {
        self.global_stall = None;
    }

    fn clear_final_approach(&mut self) {
        self.global_via.clear();
        self.global_via_held = None;
    }

    fn margin_wait_on_head(&self) -> bool {
        let head = self.global_path.as_ref().and_then(|p| p.front().copied());
        self.global_margin_wait
            .is_some_and(|w| !w.lapsed && Some(w.node) == head)
    }

    /// Yaw toward the next emitted vertex while the drone holds on the route head; else None.
    fn held_head_yaw(
        &self,
        path: &VecDeque<NodeId>,
        at: [f32; 3],
        drone_pos: [f32; 3],
    ) -> Option<f32> {
        let head = *path.front()?;
        let held = self.global_hold.is_some_and(|(n, _)| n == head)
            || self.global_margin_wait.is_some_and(|w| w.node == head);
        if !held || !below_heading_min_xy(drone_pos, at) {
            return None;
        }
        let next = self.next_emitted_vertex(path, &self.ban_view())?;
        let (dx, dy) = (next[0] - drone_pos[0], next[1] - drone_pos[1]);
        if !(dx.is_finite() && dy.is_finite()) {
            return None;
        }
        if below_heading_min_xy(drone_pos, next) {
            return Some(self.last_target[3]);
        }
        Some(dy.atan2(dx))
    }

    fn held_via_yaw(&self, w: [f32; 3], drone_pos: [f32; 3]) -> Option<f32> {
        if !self.global_via_held.is_some_and(|(h, _)| h == w) || !below_heading_min_xy(drone_pos, w)
        {
            return None;
        }
        let next = self.global_via.get(1).copied().or(self.global_goal)?;
        let (dx, dy) = (next[0] - drone_pos[0], next[1] - drone_pos[1]);
        if !(dx.is_finite() && dy.is_finite()) {
            return None;
        }
        if below_heading_min_xy(drone_pos, next) {
            return Some(self.last_target[3]);
        }
        Some(dy.atan2(dx))
    }

    fn next_emitted_vertex(&self, path: &VecDeque<NodeId>, bans: &BanView) -> Option<[f32; 3]> {
        match path.get(1 + passed_after_head(path, &self.graph, bans)) {
            Some(&id) => self.graph.position(id).map(|p| [p.x, p.y, p.z]),
            None => self.final_approach_head(),
        }
    }

    fn final_approach_head(&self) -> Option<[f32; 3]> {
        self.global_via.front().copied().or(self.global_goal)
    }

    fn gain_exit(&mut self, drone_pos: [f32; 3], best_gain: u32) -> bool {
        let dwell = self.global_dwell.is_some();
        let Some(ep) = self.global_episode else {
            return false;
        };
        let ep = ep.sample(best_gain, self.config.gain_threshold, dwell);
        self.global_episode = Some(ep);
        let k_exit = self
            .config
            .hysteresis_k
            .saturating_mul(GAIN_EXIT_K_MULTIPLE)
            .max(1);
        let min_displacement = self.config.node_spacing * GAIN_EXIT_DISPLACEMENT_OF_SPACING;
        if !ep.exit_due(drone_pos, k_exit, min_displacement, dwell) {
            return false;
        }
        let arriving = match (self.global_goal, self.global_cluster) {
            (Some(goal), Some(cluster)) => {
                dist3(drone_pos, goal) < self.config.arrival_radius
                    && self.frontiers.is_alive(cluster)
            }
            _ => false,
        };
        if arriving {
            return false;
        }
        eprintln!(
            "{}",
            format_gain_exit_line(
                best_gain,
                self.config.gain_threshold,
                ep,
                k_exit,
                dist3(drone_pos, ep.armed_at),
                min_displacement,
                self.global_cluster,
            )
        );
        if let Some(id) = self.global_cluster {
            self.reselect.clear(id);
            self.clear_region_stalls(id);
        }
        self.global_path = None;
        self.global_cluster = None;
        self.global_goal = None;
        self.clear_final_approach();
        self.mode = Mode::Local;
        self.low_gain_streak = 0;
        self.reset_global_stall();
        true
    }

    fn target_ref(&self, id: u64) -> Option<TargetRef> {
        self.frontiers
            .clusters()
            .iter()
            .find(|c| c.id == id)
            .map(TargetRef::of)
    }

    /// Retarget the kept route to the dead target's successor cluster; returns whether it did.
    fn adopt_successor(&mut self, drone_pos: [f32; 3], bans: &BanView) -> bool {
        let (Some(old_id), Some(path)) = (self.global_cluster, self.global_path.as_ref()) else {
            return false;
        };
        let Some(old) = self.global_target.filter(|t| t.id == old_id) else {
            return false;
        };
        let rank = self.config.rank_policy();
        #[cfg(test)]
        let rank = RankPolicy {
            parent_goal_rule: self.view_off,
            ..rank
        };
        let margin = self.graph.margin_policy(rank.corridor);
        let origin = match path.back() {
            Some(&last) => {
                if bans.node_banned(&self.graph, last) {
                    return false;
                }
                match self.graph.position(last) {
                    Some(p) => [p.x, p.y, p.z],
                    None => return false,
                }
            }
            None => drone_pos,
        };
        let max_visits = self.config.max_cluster_visits;
        let candidates = successor_candidates(&old, self.frontiers.clusters(), |c| {
            c.visits < max_visits
                && !self.skip_retired.contains(&c.id)
                && !self.route_skip.contains_key(&c.id)
                && !self.residue.is_unjudged(c.id)
        });
        let pick = candidates.into_iter().find_map(|s| {
            let target = self
                .frontiers
                .clusters()
                .iter()
                .find(|c| c.id == s.id)
                .map_or(GoalTarget::approach_only(s.approach), GoalTarget::of);
            let (goal, kind, via) =
                origin_goal_for(origin, target, &self.grid, rank, bans, margin, true)?;
            let pts: Vec<[f32; 3]> = via.map_or_else(Vec::new, |v| v.points().to_vec());
            let via_line = via.map(|v| format_gridpath_line(s.id, None, None, goal, kind, &v));
            (!global_route_blocked(
                path,
                drone_pos,
                &pts,
                Some(goal),
                &self.graph,
                &self.grid,
                rank.corridor,
                bans,
            ))
            .then_some((s, goal, kind, pts, via_line))
        });
        let Some((s, goal, kind, pts, via_line)) = pick else {
            return false;
        };
        let hops = path.len();
        let anchor = path.back().copied();
        let count = self.reselect.carry(old.id, s.id);
        let line = format_successor_adopted_line(old.id, &s, hops, goal, kind, count);
        eprintln!("{line}");
        #[cfg(test)]
        self.adoption_lines.push(line);
        if let Some(line) = via_line {
            eprintln!("{line}");
            #[cfg(test)]
            self.gridpath_lines.push(line);
        }
        self.global_cluster = Some(s.id);
        self.global_goal = Some(goal);
        self.clear_final_approach();
        self.global_via = pts.into_iter().collect();
        self.global_target = self.target_ref(s.id);
        if let Some(a) = anchor {
            self.anchor_cache.insert(s.id, a);
        }
        true
    }

    /// Skip the stalled route's cluster, demote a refused held segment and force a re-rank.
    fn stall_global_route(&mut self, tr: GlobalStall, drone_pos: [f32; 3], now: Timestamp) {
        self.global_stall = None;
        self.force_reroute.stall = true;
        let Some(id) = self.global_cluster else {
            return;
        };
        // The target may have re-minted this cycle, so its successor candidates are skipped too.
        let mut skipped = vec![id];
        if !self.frontiers.is_alive(id) {
            if let Some(old) = self.global_target.filter(|t| t.id == id) {
                skipped.extend(
                    successor_candidates(&old, self.frontiers.clusters(), |_| true)
                        .iter()
                        .map(|s| s.id),
                );
            }
        }
        for &k in &skipped {
            if self.route_skip.get(&k) != Some(&None) {
                self.route_skip
                    .insert(k, Some(now.saturating_add(ROUTE_SKIP_TTL_NS)));
            }
        }
        let successors = match &skipped[1..] {
            [] => String::new(),
            s => format!(
                "; target re-minted this cycle — successor{} {} skipped with it",
                if s.len() == 1 { "" } else { "s" },
                s.iter().map(u64::to_string).collect::<Vec<_>>().join(", ")
            ),
        };
        let held_segment = match (self.global_hold, self.global_path.as_ref()) {
            (Some((n, _)), Some(path)) if path.front() == Some(&n) => {
                path.get(1).copied().map(|m| (n, m))
            }
            _ => None,
        };
        let demoted = held_segment.filter(|&(n, m)| {
            let policy = self.config.routing_policy();
            self.graph.demote_if_refused(n, m, &self.grid, policy)
        });
        let held = match (self.global_hold, demoted) {
            (Some((n, k)), Some((_, m))) => {
                format!("; node {n} held {k} cycles; segment {n}→{m} demoted")
            }
            (Some((n, k)), None) => format!("; node {n} held {k} cycles"),
            (None, _) => String::new(),
        };
        let e = tr.emission;
        let line = format!(
            "[AETHER] GLOBAL: route stalled — skipping cluster {} for {} s (no {:.2} m progress \
             toward the emission ({:.2}, {:.2}, {:.2}) in {:.1} s, {:.2} m away{}{}) — re-ranking",
            id,
            ROUTE_SKIP_TTL_NS / 1_000_000_000,
            STALL_PROGRESS_M,
            e[0],
            e[1],
            e[2],
            STALL_WINDOW_NS as f64 * 1e-9,
            dist3(drone_pos, e),
            held,
            successors
        );
        eprintln!("{line}");
        #[cfg(test)]
        self.stall_lines.push(line);
        self.record_region_stall(id);
    }

    /// Record the stall on the cluster's region; at RESELECT_CAP stalls the region is skipped.
    fn record_region_stall(&mut self, id: u64) {
        if self.frontiers.is_residue(id) {
            return;
        }
        let Some(p) = self.last_seen_approach(id) else {
            return;
        };
        let n = self.frontiers.record_stall(p);
        if n == 0 {
            return;
        }
        let mut lines = vec![format_ledger_stall_line(id, p, n)];
        if u32::from(n) >= RESELECT_CAP {
            let ids: Vec<u64> = self
                .frontiers
                .clusters()
                .iter()
                .filter(|c| dist3(c.approach, p) <= LEDGER_MATCH_M)
                .map(|c| c.id)
                .collect();
            for &k in &ids {
                self.route_skip.insert(k, None);
            }
            lines.push(format_ledger_stall_backstop_line(p, n, &ids));
        }
        self.ledger_print(lines);
    }

    fn record_region_unseen(&mut self, id: u64) {
        if self.frontiers.is_residue(id) {
            return;
        }
        let Some(p) = self.last_seen_approach(id) else {
            return;
        };
        if self.frontiers.record_unseen(p) {
            self.ledger_print(vec![format_skin_mark_line(id, p)]);
        }
    }

    fn last_seen_approach(&self, id: u64) -> Option<[f32; 3]> {
        self.frontiers
            .clusters()
            .iter()
            .find(|c| c.id == id)
            .map(|c| c.approach)
            .or_else(|| {
                self.global_target
                    .filter(|t| t.id == id)
                    .map(|t| t.approach)
            })
    }

    fn clear_region_stalls(&mut self, id: u64) {
        if let Some(p) = self.last_seen_approach(id) {
            let cap = u8::try_from(RESELECT_CAP).unwrap_or(u8::MAX);
            self.frontiers.clear_stalls(p, cap);
        }
    }

    fn inherit_region_stall_skips(&mut self) {
        let cap = u8::try_from(RESELECT_CAP).unwrap_or(u8::MAX);
        if !self
            .frontiers
            .stall_ledger()
            .iter()
            .any(|e| e.stalls >= cap)
        {
            return;
        }
        for c in self.frontiers.clusters() {
            if self.frontiers.region_stalls(c.approach) >= cap {
                self.route_skip.insert(c.id, None);
                if u32::from(self.frontiers.region_stall_ranks(c.approach)) >= SKIP_RETIRE_RANKS {
                    self.skip_retired.insert(c.id);
                }
            }
        }
    }

    fn count_stall_region_ranks(&mut self, skipped: &[[f32; 3]]) -> bool {
        if skipped.is_empty() {
            return false;
        }
        let cap = u8::try_from(RESELECT_CAP).unwrap_or(u8::MAX);
        let max = self.config.max_cluster_visits;
        let mut any = false;
        for e in self.frontiers.rank_stall_regions(skipped, cap) {
            if u32::from(e.ranks) != SKIP_RETIRE_RANKS {
                continue;
            }
            let ids: Vec<u64> = self
                .frontiers
                .clusters()
                .iter()
                .filter(|c| {
                    dist3(c.approach, e.anchor) <= LEDGER_MATCH_M
                        && c.visits < max
                        && !self.skip_retired.contains(&c.id)
                })
                .map(|c| c.id)
                .collect();
            for &k in &ids {
                self.skip_retired.insert(k);
                self.rank_skips.remove(&k);
                self.ban_blocked.remove(&k);
                self.ring_blocked.remove(&k);
            }
            let line = format_ledger_stall_retired_line(e.anchor, e.ranks, e.stalls, &ids);
            self.ledger_print(vec![line]);
            any = true;
        }
        any
    }

    fn select_route(&mut self, drone_pos: [f32; 3]) -> RouteOutcome {
        self.select_route_exempting(drone_pos, None, None, None)
    }

    /// Like `select_route`, but a re-selection of an exempt cluster is not counted.
    fn select_route_exempting(
        &mut self,
        drone_pos: [f32; 3],
        exempt: Option<u64>,
        exit_exempt: Option<u64>,
        brake_exempt: Option<u64>,
    ) -> RouteOutcome {
        #[cfg(test)]
        {
            self.route_selections += 1;
        }
        let leave = exempt
            .map(|x| (x, LeaveArm::Bans))
            .or_else(|| brake_exempt.map(|x| (x, LeaveArm::Brake)));
        let mut reselected = false;
        // Runs first: a residue cluster is never ranked, counted or retired.
        self.refresh_residue(drone_pos);
        // Residue ids are kept: their counts must survive a label release.
        let frontiers = &self.frontiers;
        let kept = |id: u64| frontiers.is_alive(id) || frontiers.is_residue(id);
        self.route_skip.retain(|id, _| kept(*id));
        self.reselect.retain_alive(kept);
        self.rank_skips.retain(|id, _| kept(*id));
        self.skip_retired.retain(|id| kept(*id));
        self.routing_retired.retain(|id, _| kept(*id));
        self.anchor_cache.retain(|id, _| kept(*id));
        self.ban_blocked.retain(|id, _| kept(*id));
        self.ring_blocked.retain(|id| kept(*id));
        let rank = self.config.rank_policy();
        #[cfg(test)]
        let rank = RankPolicy {
            parent_goal_rule: self.view_off,
            ..rank
        };
        let bans = self.ban_view();
        let now = self.last_now;
        let mut table = build_anchor_table(
            drone_pos,
            &self.frontiers,
            &self.graph,
            &self.grid,
            self.config.max_cluster_visits,
            &self.route_skipped_ids(),
            &self.skip_retired,
            rank,
            &bans,
            &self.grid_deferred,
            &self.residue.unjudged().into_iter().collect(),
        );
        for (id, choice) in &table.choices {
            self.anchor_cache.insert(*id, choice.anchor);
        }
        if table.deferred != self.grid_deferred && !table.deferred.is_empty() {
            let line = format_grid_deferred_line(&table.deferred);
            eprintln!("{line}");
            #[cfg(test)]
            self.via_hold_lines.push(line);
        }
        self.grid_deferred = table.deferred.clone();
        if table.from.is_none() && !self.graph.is_empty() {
            eprintln!(
                "[AETHER] route start: none flyable — none of the {} nearest graph nodes has a \
                 corridor-clear leg from the drone at ({:.2}, {:.2}, {:.2}); ranking reads \
                 Unroutable, no cluster skip counted",
                ANCHOR_NODE_CAP.min(self.graph.len()),
                drone_pos[0],
                drone_pos[1],
                drone_pos[2]
            );
        }
        // Skips are counted once per call; the re-ranks below do not re-count.
        let mut accounted = table.from.is_none();
        let mut bridged = false;
        loop {
            let mut shell_blocked: Vec<u64> = Vec::new();
            let mut scored: Vec<u64> = Vec::new();
            let mut unrouted: Vec<(u64, AnchorChoice)> = Vec::new();
            let outcome = rank_clusters(
                &table,
                &self.frontiers,
                &self.graph,
                &self.grid,
                rank.corridor,
                &bans,
                self.config.max_cluster_visits,
                &self.route_skipped_ids(),
                &self.skip_retired,
                &mut shell_blocked,
                &mut scored,
                &mut unrouted,
            );
            if !accounted && !bridged {
                bridged = true;
                if self.bridge_for_ranking(&mut table, &unrouted, &shell_blocked) {
                    continue;
                }
            }
            if !accounted {
                accounted = true;
                let mut retired_now: Vec<(u64, [f32; 3], u32, &'static str)> = Vec::new();
                let mut region_skipped: Vec<[f32; 3]> = Vec::new();
                let no_bans = BanView::default();
                let final_bans = self.ban_view_final();
                let rings_live = final_bans.tuples.len() < bans.tuples.len();
                let mut unbanned: Option<Option<(NodeId, HashSet<NodeId>)>> = None;
                let mut final_only: Option<Option<(NodeId, HashSet<NodeId>)>> = None;
                for cluster in self.frontiers.clusters() {
                    if cluster.visits >= self.config.max_cluster_visits
                        || self.skip_retired.contains(&cluster.id)
                    {
                        continue;
                    }
                    if matches!(self.route_skip.get(&cluster.id), Some(Some(_))) {
                        continue;
                    }
                    if scored.contains(&cluster.id) {
                        self.rank_skips.remove(&cluster.id);
                        self.ban_blocked.remove(&cluster.id);
                        self.ring_blocked.remove(&cluster.id);
                        continue;
                    }
                    if table.deferred.contains(&cluster.id) {
                        continue;
                    }
                    if self.residue.is_unjudged(cluster.id) {
                        continue;
                    }
                    // Unscored only due to bans is not a skip; a ring-only block counts nothing.
                    if !bans.is_empty() && !self.route_skip.contains_key(&cluster.id) {
                        let start = unbanned.get_or_insert_with(|| {
                            start_under(drone_pos, &self.graph, &self.grid, rank, &no_bans)
                        });
                        let ban_caused = scorable_under(
                            GoalTarget::of(cluster),
                            &self.graph,
                            &self.grid,
                            rank,
                            &no_bans,
                            start.as_ref(),
                        );
                        let ring_caused = ban_caused && rings_live && {
                            let start = final_only.get_or_insert_with(|| {
                                start_under(drone_pos, &self.graph, &self.grid, rank, &final_bans)
                            });
                            scorable_under(
                                GoalTarget::of(cluster),
                                &self.graph,
                                &self.grid,
                                rank,
                                &final_bans,
                                start.as_ref(),
                            )
                        };
                        if ring_caused {
                            self.ban_blocked.remove(&cluster.id);
                            if self.ring_blocked.insert(cluster.id) {
                                eprintln!(
                                    "[AETHER] GLOBAL: cluster {} ring-blocked at ({:.2}, {:.2}, \
                                     {:.2}) — unscored only because of 10 s emission rings \
                                     (transient refusals, never a ban); neutral: not counted \
                                     toward retirement",
                                    cluster.id,
                                    cluster.approach[0],
                                    cluster.approach[1],
                                    cluster.approach[2]
                                );
                            }
                            continue;
                        }
                        if ban_caused {
                            self.ring_blocked.remove(&cluster.id);
                            let run = self.ban_blocked.entry(cluster.id).or_insert((now, 0));
                            run.1 = run.1.saturating_add(1);
                            if run.1 == 1 {
                                eprintln!(
                                    "[AETHER] GLOBAL: cluster {} ban-blocked at ({:.2}, {:.2}, \
                                     {:.2}) — anchorable only through banned GLOBAL tuples; not \
                                     counted toward retirement (retires after {} ban-blocked \
                                     ranks spanning {} s)",
                                    cluster.id,
                                    cluster.approach[0],
                                    cluster.approach[1],
                                    cluster.approach[2],
                                    SKIP_RETIRE_RANKS,
                                    BAN_BLOCKED_RETIRE_NS / 1_000_000_000
                                );
                            }
                            if run.1 >= SKIP_RETIRE_RANKS
                                && now.saturating_sub(run.0) >= BAN_BLOCKED_RETIRE_NS
                            {
                                retired_now.push((
                                    cluster.id,
                                    cluster.approach,
                                    run.1,
                                    "ban-blocked",
                                ));
                            }
                            continue;
                        }
                    }
                    self.ban_blocked.remove(&cluster.id);
                    self.ring_blocked.remove(&cluster.id);
                    let reason = if self.route_skip.contains_key(&cluster.id) {
                        "backstop-skipped"
                    } else if shell_blocked.contains(&cluster.id) {
                        "shell-blocked"
                    } else {
                        "unroutable"
                    };
                    // Counted per region, not id: a pocket re-minting ids would never retire.
                    if reason == "backstop-skipped"
                        && u32::from(self.frontiers.region_stalls(cluster.approach)) >= RESELECT_CAP
                    {
                        region_skipped.push(cluster.approach);
                        continue;
                    }
                    let n = self.rank_skips.entry(cluster.id).or_insert(0);
                    *n += 1;
                    if *n >= SKIP_RETIRE_RANKS {
                        retired_now.push((cluster.id, cluster.approach, *n, reason));
                    }
                }
                let regions_retired = self.count_stall_region_ranks(&region_skipped);
                if regions_retired && retired_now.is_empty() {
                    continue;
                }
                if !retired_now.is_empty() {
                    let split = table.from.is_some_and(|f| self.graph.split_from(f));
                    for (id, approach, n, reason) in retired_now {
                        let target = self
                            .frontiers
                            .clusters()
                            .iter()
                            .find(|c| c.id == id)
                            .map_or(GoalTarget::approach_only(approach), GoalTarget::of);
                        let reason = if reason != "backstop-skipped"
                            && reason != "ban-blocked"
                            && anchorable_only_beyond_inadmissible(
                                &self.graph,
                                &self.grid,
                                rank,
                                table.from,
                                target,
                                &bans,
                            ) {
                            "inadmissible-edge"
                        } else if reason == "shell-blocked"
                            && anchorable_only_out_of_view(
                                &self.graph,
                                &self.grid,
                                rank,
                                table.from,
                                target,
                                &bans,
                            )
                        {
                            "out-of-view"
                        } else {
                            reason
                        };
                        let line = format!(
                            "[AETHER] cluster retired: {} {} consecutive ranks at ({:.2}, \
                             {:.2}, {:.2}) — cluster {} leaves GLOBAL ranking (bounded fate; a \
                             DONE with retired > 0 is NOT completion evidence)",
                            reason, n, approach[0], approach[1], approach[2], id
                        );
                        eprintln!("{line}");
                        #[cfg(test)]
                        self.retirement_lines.push(line);
                        self.skip_retired.insert(id);
                        self.rank_skips.remove(&id);
                        self.ban_blocked.remove(&id);
                        self.ring_blocked.remove(&id);
                        let routing = matches!(reason, "inadmissible-edge" | "unroutable")
                            || (split && matches!(reason, "shell-blocked" | "out-of-view"));
                        if routing || self.routing_retired.contains_key(&id) {
                            self.routing_retired.entry(id).or_default().0 =
                                routing.then_some(reason);
                        }
                    }
                    continue;
                }
            }
            let RouteOutcome::Route {
                cluster,
                approach,
                via,
                ..
            } = &outcome
            else {
                if matches!(outcome, RouteOutcome::NoClusters) {
                    if let Some(from) = table.from {
                        while let Some(j) = self.graph.join_across_split(
                            from,
                            &self.grid,
                            self.config.corridor_policy(),
                            self.config.routing_policy(),
                        ) {
                            let line = format_split_join_line(&j, &self.graph, "the DONE gate");
                            self.graph_line(line);
                        }
                    }
                    let Some(cut) = self.revive_routing_retired(table.from, rank, &bans) else {
                        return RouteOutcome::Unroutable;
                    };
                    if self.reprove_pending_now(drone_pos) {
                        return RouteOutcome::Unroutable;
                    }
                    if !cut.is_empty() {
                        let ids: Vec<String> = cut.iter().map(u64::to_string).collect();
                        let split = table.from.is_some_and(|f| self.graph.split_from(f));
                        let line = format!(
                            "[AETHER] DONE with {} cluster(s) retired for routing and still \
                             unroutable{}: {}",
                            cut.len(),
                            if split {
                                " — the graph split was not repaired"
                            } else {
                                ""
                            },
                            ids.join(", ")
                        );
                        eprintln!("{line}");
                        #[cfg(test)]
                        self.revive_lines.push(line);
                    }
                }
                if !matches!(outcome, RouteOutcome::NoClusters) {
                    self.end_done_entry(false);
                }
                if matches!(outcome, RouteOutcome::Unroutable) && !reselected {
                    self.refund_leave(leave, None);
                }
                return outcome;
            };
            self.end_done_entry(false);
            let id = *cluster;
            let braked = brake_exempt == Some(id);
            let gref = exempt == Some(id);
            let exit = exit_exempt == Some(id);
            if leave.is_some_and(|(x, _)| x == id) {
                reselected = true;
            }
            let uncounted = if gref {
                self.reselect
                    .select_exempt(id)
                    .map(|u| (ReselectArm::Gref, u))
                    .or_else(|| {
                        exit.then(|| self.reselect.select_exit_exempt(id))
                            .flatten()
                            .map(|u| (ReselectArm::Exit, u))
                    })
            } else if exit {
                self.reselect
                    .select_exit_exempt(id)
                    .map(|u| (ReselectArm::Exit, u))
            } else if braked {
                self.reselect
                    .select_brake_exempt(id)
                    .map(|u| (ReselectArm::Brake, u))
            } else {
                None
            };
            let count = match uncounted {
                Some((arm, u)) => {
                    let n = self.reselect.count(id);
                    let line = match arm {
                        ReselectArm::Gref => format_reselect_uncounted_line(id, n, u),
                        ReselectArm::Exit => format_exit_reselect_uncounted_line(id, n, u),
                        ReselectArm::Brake => format_brake_reselect_uncounted_line(id, n, u),
                    };
                    eprintln!("{line}");
                    #[cfg(test)]
                    self.reselect_lines.push(line);
                    n
                }
                None => {
                    let n = self.reselect.select(id);
                    let mut lines = Vec::new();
                    if gref {
                        lines.push(format_reselect_spent_line(id, n));
                    }
                    if exit {
                        lines.push(format_exit_reselect_spent_line(id, n));
                    } else if braked && !gref {
                        lines.push(format_brake_reselect_spent_line(id, n));
                    }
                    for line in lines {
                        eprintln!("{line}");
                        #[cfg(test)]
                        self.reselect_lines.push(line);
                    }
                    n
                }
            };
            if count >= RESELECT_CAP {
                let line = format!(
                    "[AETHER] WARN: backstop — cluster {} re-selected {}x without \
                     arrival (any order); skipping it for the id's lifetime and re-ranking",
                    id, count
                );
                eprintln!("{line}");
                #[cfg(test)]
                self.reselect_lines.push(line);
                self.route_skip.insert(id, None);
                self.reselect.clear(id);
                continue;
            }
            if !reselected {
                self.refund_leave(leave, Some(id));
            }
            if let Some(c) = self.frontiers.clusters().iter().find(|c| c.id == id) {
                let line = goal_selection_line(
                    c,
                    *approach,
                    table.choices.get(&id),
                    &self.grid,
                    rank.corridor.reach,
                    self.config.arrival_radius,
                    self.vis_on(),
                );
                if let Some(line) = line {
                    eprintln!("{line}");
                    #[cfg(test)]
                    self.selection_lines.push(line);
                }
                if let (Some(v), RouteOutcome::Route { path, .. }) = (via, &outcome) {
                    let anchor = path.back().copied();
                    let from = anchor
                        .and_then(|a| self.graph.position(a))
                        .map(|p| [p.x, p.y, p.z]);
                    let kind = table
                        .choices
                        .get(&id)
                        .and_then(|ch| ch.kind_of(*approach))
                        .unwrap_or(GoalKind::Approach);
                    let line = format_gridpath_line(id, anchor, from, *approach, kind, v);
                    eprintln!("{line}");
                    #[cfg(test)]
                    self.gridpath_lines.push(line);
                }
            }
            let mut outcome = outcome;
            if let RouteOutcome::Route {
                path,
                approach,
                via,
                ..
            } = &mut outcome
            {
                let ranked: Vec<NodeId> = path.iter().copied().collect();
                #[cfg(test)]
                {
                    self.ranked_path = Some(ranked.clone());
                }
                if let Some((entry, start)) = route_entry_via(
                    drone_pos,
                    self.last_yaw,
                    &ranked,
                    *approach,
                    *via,
                    &self.graph,
                    &self.grid,
                    rank.corridor,
                    &bans,
                    self.config.arrival_radius,
                ) {
                    if entry.node != start.node {
                        let line = format_route_start_by_cost_line(&entry, &start);
                        eprintln!("{line}");
                        #[cfg(test)]
                        self.route_start_lines.push(line);
                        *path = entry.path.into_iter().collect();
                    }
                }
            }
            if let (Some(from), RouteOutcome::Route { path, .. }) = (table.from, &outcome) {
                let nearest = route_start_nearest_where(
                    drone_pos,
                    &self.graph,
                    &self.grid,
                    rank.corridor,
                    |n| !bans.node_banned(&self.graph, n),
                );
                if let Some(n) = nearest.filter(|&n| n != from && path.front() == Some(&from)) {
                    let line = format_route_start_preferred_line(from, n);
                    eprintln!("{line}");
                    #[cfg(test)]
                    self.route_start_lines.push(line);
                }
            }
            return outcome;
        }
    }

    /// Refunds the left exempt cluster's last counted selection if it is still rankable.
    fn refund_leave(&mut self, leave: Option<(u64, LeaveArm)>, to: Option<u64>) {
        let Some((x, arm)) = leave else {
            return;
        };
        let rankable = self
            .frontiers
            .clusters()
            .iter()
            .any(|c| c.id == x && c.visits < self.config.max_cluster_visits)
            && !self.skip_retired.contains(&x)
            && !self.route_skip.contains_key(&x);
        if !rankable {
            return;
        }
        let Some((count, used)) = self.reselect.refund_leave(x, arm) else {
            return;
        };
        let line = format_leave_refund_line(x, arm, to, count, used);
        eprintln!("{line}");
        #[cfg(test)]
        self.reselect_lines.push(line);
    }

    /// Pops reached nodes whose leg to the next vertex clears, else holds; returns the held node.
    fn advance_global_path(&mut self, drone_pos: [f32; 3]) -> Option<NodeId> {
        // Must match route validation's policy so the pop re-vet agrees with it.
        let policy = self.config.routing_policy();
        let margin = self.graph.margin_policy(policy);
        let now = self.last_now;
        let bans = self.ban_view();
        let mut passed: Vec<NodeId> = Vec::new();
        if let Some(path) = self.global_path.as_mut() {
            while let Some(&head) = path.front() {
                if !bans.node_banned(&self.graph, head) {
                    break;
                }
                path.pop_front();
                passed.push(head);
            }
        }
        for n in passed {
            eprintln!(
                "[AETHER] GLOBAL: banned node {n} passed through — the drone's leg to the next \
                 waypoint clears; the node is never emitted"
            );
        }
        let head = self.global_path.as_ref().and_then(|p| p.front().copied());
        if self
            .global_margin_wait
            .is_some_and(|w| Some(w.node) != head)
        {
            self.global_margin_wait = None;
        }
        let mut held: Option<HeldLeg> = None;
        let mut brake: Option<(BrakeHead, [f32; 3], BrakeWhy)> = None;
        if let Some(path) = self.global_path.as_mut() {
            while let Some(&head) = path.front() {
                let Some(hp) = self.graph.position(head) else {
                    path.pop_front();
                    continue;
                };
                let at = [hp.x, hp.y, hp.z];
                if dist3(at, drone_pos) >= self.config.arrival_radius {
                    break;
                }
                let skip = passed_after_head(path, &self.graph, &bans);
                let next = match path.get(1 + skip) {
                    Some(&id) => match self.graph.position(id) {
                        Some(p) => Some([p.x, p.y, p.z]),
                        None => {
                            path.remove(1 + skip);
                            continue;
                        }
                    },
                    None => self.global_via.front().copied().or(self.global_goal),
                };
                let block = next.and_then(|n| self.grid.corridor_first_block(drone_pos, n, policy));
                if let Some(cell) = block {
                    held = Some((head, at, next.unwrap_or(at), cell));
                    break;
                }
                // A leg clear at R only, not R+1, waits on the head until it clears or lapses.
                let mut pop_line: Option<String> = None;
                if let Some(nx) = next {
                    if !self.grid.corridor_clear(drone_pos, nx, margin) {
                        let resumed = self.global_margin_wait.filter(|w| w.node == head);
                        let wait = resumed.unwrap_or(MarginWait {
                            node: head,
                            since: now,
                            cycles: 0,
                            lapsed: false,
                        });
                        let waited = now.saturating_sub(wait.since);
                        if !wait.lapsed && waited < MARGIN_WAIT_NS {
                            if let Some((n, k)) = self.global_hold.filter(|&(n, _)| n == head) {
                                eprintln!(
                                    "{}",
                                    format_hold_into_wait_line(n, k, resumed.map(|_| waited))
                                );
                                self.global_hold = None;
                            }
                            if resumed.is_none() {
                                let cell = self
                                    .grid
                                    .corridor_first_block(drone_pos, nx, margin)
                                    .unwrap_or(CORRIDOR_NON_FINITE_BLOCK);
                                eprintln!(
                                    "{}",
                                    format_margin_wait_line(head, at, nx, cell, MARGIN_WAIT_NS)
                                );
                            }
                            self.global_margin_wait = Some(MarginWait {
                                cycles: wait.cycles.saturating_add(1),
                                ..wait
                            });
                            break;
                        }
                        pop_line = Some(format_margin_wait_lapsed_line(head, &wait, waited, nx));
                    } else if let Some(w) = self.global_margin_wait.filter(|w| w.node == head) {
                        pop_line = Some(format_margin_wait_ended_line(
                            head,
                            &w,
                            now.saturating_sub(w.since),
                        ));
                    }
                }
                // Brake first: next leg refused from the stop point, or a sharp turn at speed.
                if let Some(n) = next {
                    if let Some(why) = head_brake_why(
                        &self.grid,
                        self.stop_point,
                        self.velocity,
                        drone_pos,
                        n,
                        policy,
                    ) {
                        let head = match path.get(1 + skip) {
                            Some(&id) => BrakeHead::Node(id),
                            None if !self.global_via.is_empty() => BrakeHead::Waypoint(1),
                            None => BrakeHead::Goal,
                        };
                        brake = Some((head, n, why));
                        break;
                    }
                    self.admitted_head = Some(n);
                }
                if let Some(line) = pop_line {
                    eprintln!("{line}");
                }
                self.global_margin_wait = None;
                path.pop_front();
                for _ in 0..skip {
                    if let Some(n) = path.pop_front() {
                        eprintln!(
                            "[AETHER] GLOBAL: banned node {n} passed through — the drone's leg \
                             to the next waypoint clears; the node is never emitted"
                        );
                    }
                }
                if let Some((n, cycles)) = self.global_hold.filter(|&(n, _)| n == head) {
                    eprintln!(
                        "[AETHER] GLOBAL: hold on node {} released after {} cycles — popped over \
                         a corridor-clear leg to the next waypoint",
                        n, cycles
                    );
                    self.global_hold = None;
                }
            }
        }
        if let Some((head, at, why)) = brake {
            self.start_brake(drone_pos, head, at, BrakeSource::Pop, why);
            return None;
        }
        if held.is_none() && self.global_path.as_ref().is_some_and(VecDeque::is_empty) {
            self.advance_global_via(drone_pos, policy);
        }
        match held {
            Some((node, at, next, cell)) => {
                if self.global_margin_wait.is_some_and(|w| w.node != node) {
                    self.global_margin_wait = None;
                }
                match self.global_hold {
                    Some((n, cycles)) if n == node => {
                        self.global_hold = Some((n, cycles.saturating_add(1)));
                    }
                    _ => {
                        let wait = self.global_margin_wait.map(|w| (w, now));
                        eprintln!("{}", format_hold_line(node, at, next, cell, wait));
                        self.global_hold = Some((node, 1));
                    }
                }
                Some(node)
            }
            None => {
                self.global_hold = None;
                None
            }
        }
    }

    /// Final-approach phase: a reached waypoint is held, never braked, so the approach is kept.
    fn advance_global_via(&mut self, drone_pos: [f32; 3], policy: CorridorPolicy) {
        while let Some(&w) = self.global_via.front() {
            if dist3(w, drone_pos) >= self.config.arrival_radius {
                break;
            }
            let Some(next) = self.global_via.get(1).copied().or(self.global_goal) else {
                self.global_via.pop_front();
                continue;
            };
            if let Some(cell) = self.grid.corridor_first_block(drone_pos, next, policy) {
                self.hold_via(w, ViaHold::Leg, || format_via_hold_line(w, next, cell));
                break;
            }
            if let Some(why) = head_brake_why(
                &self.grid,
                self.stop_point,
                self.velocity,
                drone_pos,
                next,
                policy,
            ) {
                let speed = self.velocity.map_or(0.0, |v| dist3(v, [0.0; 3]));
                self.hold_via(w, ViaHold::Speed, || {
                    format_via_speed_hold_line(w, next, speed, why)
                });
                break;
            }
            self.admitted_head = Some(next);
            if self.global_via_held.is_some_and(|(h, _)| h == w) {
                let line = format_via_release_line(w);
                eprintln!("{line}");
                #[cfg(test)]
                self.via_hold_lines.push(line);
                self.global_via_held = None;
            }
            self.global_via.pop_front();
        }
    }

    fn hold_via(&mut self, w: [f32; 3], kind: ViaHold, line: impl FnOnce() -> String) {
        if self.global_via_held != Some((w, kind)) {
            let line = line();
            eprintln!("{line}");
            #[cfg(test)]
            self.via_hold_lines.push(line);
            self.global_via_held = Some((w, kind));
        }
    }

    fn cycle_batch(&self, mut sampled: Vec<[f32; 3]>) -> (Vec<[f32; 3]>, bool) {
        match self.commit {
            Some(c) if self.mode == Mode::Local => {
                sampled.push(c.target);
                (sampled, true)
            }
            _ => (sampled, false),
        }
    }

    fn note_refusal(&mut self, refused: [f32; 3]) -> bool {
        if self.mode != Mode::Local {
            return false;
        }
        let tolerance = REFUSAL_MATCH_VOXELS * self.grid.resolution();
        match self.commit.as_mut() {
            Some(c) if dist3(c.target, refused) <= tolerance => {
                c.refused = true;
                true
            }
            _ => false,
        }
    }

    fn note_uncommitted_refusal(&mut self, refused: [f32; 3]) -> bool {
        if self.mode != Mode::Local {
            return false;
        }
        let tolerance = REFUSAL_MATCH_VOXELS * self.grid.resolution();
        match self.uncommitted.as_mut() {
            Some(u) if dist3(u.target, refused) <= tolerance => {
                u.refused = true;
                true
            }
            _ => false,
        }
    }

    fn note_refusal_class(&mut self, refused: [f32; 3], class: RefusalClass) -> bool {
        let local = self.note_refusal(refused) || self.note_uncommitted_refusal(refused);
        let global = self.note_global_refusal(refused, class, local);
        local || global
    }

    fn ban_view(&self) -> BanView {
        self.ban_view_where(|_| true)
    }

    fn ban_view_final(&self) -> BanView {
        self.ban_view_where(|b| b.until.is_none())
    }

    fn ban_view_where(&self, keep: impl Fn(&GlobalBan) -> bool) -> BanView {
        let live = || self.global_bans.iter().filter(|b| keep(b));
        BanView {
            tuples: live().map(|b| b.tuple).collect(),
            block_cells: live().filter_map(|b| b.block).collect(),
            keep_out_cells: self.config.corridor_clearance_cells as i32 + 1,
            res: self.grid.resolution(),
            flight_band: self.config.flight_band,
        }
    }

    fn record_global_emission(&mut self, tuple: [f32; 3], drone_pos: [f32; 3]) {
        if let Some(i) = self
            .global_emitted
            .iter()
            .position(|&(t, _)| same_tuple(t, tuple))
        {
            self.global_emitted.remove(i);
        }
        self.global_emitted.push_back((tuple, drone_pos));
        while self.global_emitted.len() > GLOBAL_EMISSION_HISTORY {
            self.global_emitted.pop_front();
        }
    }

    fn route_emits(&self, tuple: [f32; 3]) -> bool {
        let band = self.config.flight_band;
        let emits =
            |p: [f32; 3]| same_tuple([p[0], p[1], clamp_z_to_flight_band(p[2], band)], tuple);
        self.global_goal.is_some_and(emits)
            || self.global_via.iter().any(|&w| emits(w))
            || self.global_path.as_ref().is_some_and(|path| {
                path.iter().any(|&id| {
                    self.graph
                        .position(id)
                        .is_some_and(|q| emits([q.x, q.y, q.z]))
                })
            })
    }

    /// Defence in depth: a banned tuple is refused and a re-route forced; else it is recorded.
    fn emit_global(&mut self, e: [f32; 4], drone_pos: [f32; 3]) -> Option<[f32; 4]> {
        let t = [e[0], e[1], e[2]];
        if let Some(b) = self.global_bans.iter().find(|b| same_tuple(b.tuple, t)) {
            eprintln!(
                "[AETHER] {} — re-routing: ENU=({:.2}, {:.2}, {:.2}) would have been emitted; \
                 nothing emitted in GLOBAL this cycle",
                if b.until.is_none() {
                    "GLOBAL emission banned"
                } else {
                    "GLOBAL emission suppressed"
                },
                t[0],
                t[1],
                t[2]
            );
            if b.until.is_none() {
                self.force_reroute.ban = true;
            } else {
                self.force_reroute.ring = true;
            }
            return None;
        }
        self.record_global_emission(t, drone_pos);
        Some(e)
    }

    fn start_brake(
        &mut self,
        drone_pos: [f32; 3],
        head: BrakeHead,
        at: [f32; 3],
        source: BrakeSource,
        why: BrakeWhy,
    ) {
        self.global_path = None;
        self.global_goal = None;
        self.clear_final_approach();
        self.global_hold = None;
        let stall = match source {
            BrakeSource::RouteStart => None,
            BrakeSource::Pop | BrakeSource::NewHead => self.global_stall,
        };
        self.reset_global_stall();
        self.global_brake = Some(Brake {
            since: self.last_now,
            cycles: 0,
            last: None,
            stall,
        });
        let speed = self.velocity.map_or(0.0, |v| dist3(v, [0.0; 3]));
        let turn = motion_turn(self.velocity, drone_pos, at).map(|(_, deg)| deg);
        let line = format_brake_line(
            speed,
            head,
            at,
            source,
            turn,
            why,
            self.brake_point(drone_pos),
        );
        eprintln!("{line}");
        #[cfg(test)]
        self.brake_lines.push(line);
    }

    fn brake_point(&self, drone_pos: [f32; 3]) -> [f32; 3] {
        brake_target(drone_pos, self.config.flight_band)
    }

    /// Never re-emits the last brake target or a banned tuple: the pilot may have latched it.
    fn emit_brake(&mut self, drone_pos: [f32; 3]) -> [f32; 4] {
        let last = self.global_brake.and_then(|b| b.last);
        let target = self.brake_point(drone_pos);
        let east = [target[0] + 0.01, target[1], target[2]];
        let t = [target, east]
            .into_iter()
            .find(|&p| last != Some(p) && !self.global_bans.iter().any(|b| same_tuple(b.tuple, p)))
            .unwrap_or(east);
        let yaw = self
            .velocity
            .filter(|v| v[0].is_finite() && v[1].is_finite() && v[0].hypot(v[1]) > 0.0)
            .map_or(self.last_target[3], |v| v[1].atan2(v[0]));
        self.record_global_emission(t, drone_pos);
        self.brake_tuples.push_back(t);
        while self.brake_tuples.len() > GLOBAL_EMISSION_HISTORY {
            self.brake_tuples.pop_front();
        }
        if let Some(b) = self.global_brake.as_mut() {
            b.cycles = b.cycles.saturating_add(1);
            b.last = Some(t);
        }
        [t[0], t[1], t[2], yaw]
    }

    fn brake_step(&mut self, drone_pos: [f32; 3]) -> bool {
        let Some(b) = self.global_brake else {
            return false;
        };
        let waited = self.last_now.saturating_sub(b.since);
        let why = match self.velocity.map(|v| dist3(v, [0.0; 3])) {
            Some(v) if v <= BRAKE_RELEASE_MPS => BrakeRelease::Slowed(v),
            _ if waited < BRAKE_MAX_NS => return true,
            Some(v) => BrakeRelease::Bound(v),
            None => BrakeRelease::NoVelocity,
        };
        self.global_brake = None;
        let line = format_brake_release_line(b.cycles, waited, why);
        eprintln!("{line}");
        #[cfg(test)]
        self.brake_lines.push(line);
        let cluster = self.global_cluster;
        self.reroute(
            drone_pos,
            &[InvalidationCause::Forced(ForcedKind::Brake)],
            None,
            None,
            cluster,
            false,
        );
        if self.mode == Mode::Global && self.global_brake.is_none() {
            if let Some(tr) = b.stall {
                self.global_stall = Some(tr.resumed(self.last_now));
            }
        }
        self.global_brake.is_some()
    }

    fn view_on(&self) -> bool {
        #[cfg(test)]
        return !self.view_off;
        #[cfg(not(test))]
        true
    }

    fn start_dwell(
        &mut self,
        drone_pos: [f32; 3],
        cluster: u64,
        goal: [f32; 3],
        at_selection: bool,
    ) {
        self.global_path = None;
        self.global_cluster = Some(cluster);
        self.global_goal = Some(goal);
        self.clear_final_approach();
        self.global_target = self.target_ref(cluster);
        self.global_hold = None;
        self.global_margin_wait = None;
        self.global_brake = None;
        self.reset_global_stall();
        let face_yaw = self.centroid_yaw(goal, cluster);
        let faces = self.vehicle_faces(face_yaw);
        let sees = self.dwell_sees(drone_pos, cluster);
        self.global_dwell = Some(Dwell {
            cluster,
            goal,
            since: self.last_now,
            cycles: 0,
            at_selection,
            hover_logged: false,
            facing_since: (faces && sees).then_some(self.last_now),
            face_yaw,
            yaw_cycles: u32::from(faces),
            seen_cycles: u32::from(sees),
        });
        let centroid = self.global_target.map(|t| t.centroid);
        let line = format_dwell_start_line(
            cluster,
            goal,
            centroid,
            at_selection.then(|| dist3(drone_pos, goal)),
        );
        eprintln!("{line}");
        #[cfg(test)]
        self.dwell_lines.push(line);
    }

    /// Runs one dwell cycle; returns false once the dwell has ended and the mode is LOCAL.
    fn dwell_step(&mut self, drone_pos: [f32; 3]) -> bool {
        let Some(mut d) = self.global_dwell else {
            return false;
        };
        let waited = self.last_now.saturating_sub(d.since);
        if self.frontiers.is_residue(d.cluster) {
            self.end_dwell(d, waited, DwellEnd::Labelled);
            return false;
        }
        if !self.frontiers.is_alive(d.cluster) {
            let max = self.config.max_cluster_visits;
            let successor = self
                .global_target
                .filter(|t| t.id == d.cluster)
                .and_then(|old| {
                    successor_candidates(&old, self.frontiers.clusters(), |c| {
                        c.visits < max
                            && !self.skip_retired.contains(&c.id)
                            && !self.route_skip.contains_key(&c.id)
                            && !self.residue.is_unjudged(c.id)
                    })
                    .first()
                    .copied()
                });
            match successor {
                Some(s) => {
                    let count = self.reselect.carry(d.cluster, s.id);
                    let line = format_dwell_successor_line(d.cluster, &s, waited, count);
                    eprintln!("{line}");
                    #[cfg(test)]
                    self.dwell_lines.push(line);
                    d.cluster = s.id;
                    self.global_cluster = Some(s.id);
                    self.global_target = self.target_ref(s.id);
                }
                None => {
                    self.end_dwell(d, waited, DwellEnd::Dissolved);
                    return false;
                }
            }
        }
        if d.facing_since.is_none() {
            let faces = self.vehicle_faces(d.face_yaw);
            let sees = self.dwell_sees(drone_pos, d.cluster);
            d.yaw_cycles = d.yaw_cycles.saturating_add(u32::from(faces));
            d.seen_cycles = d.seen_cycles.saturating_add(u32::from(sees));
            if faces && sees {
                d.facing_since = Some(self.last_now);
            }
        }
        let faced = d
            .facing_since
            .map_or(0, |f| self.last_now.saturating_sub(f));
        if faced >= ARRIVAL_DWELL_NS || waited >= ARRIVAL_DWELL_NS + DWELL_TURN_BOUND_NS {
            let end = if d.facing_since.is_none() && self.vis_on() {
                DwellEnd::Unseen
            } else {
                DwellEnd::Visit
            };
            self.end_dwell(d, waited, end);
            return false;
        }
        d.cycles = d.cycles.saturating_add(1);
        self.global_dwell = Some(d);
        true
    }

    /// True without a yaw or a bearing, so the clock never waits on a reading that cannot come.
    fn vehicle_faces(&self, face_yaw: Option<f32>) -> bool {
        match (self.last_yaw, face_yaw) {
            (Some(v), Some(y)) => {
                principal_turn(f64::from(v) - f64::from(y)).to_degrees() <= DWELL_FACING_DEG
            }
            _ => true,
        }
    }

    fn vis_on(&self) -> bool {
        #[cfg(test)]
        return !self.config.vis_off;
        #[cfg(not(test))]
        true
    }

    fn dwell_sees(&self, drone_pos: [f32; 3], cluster: u64) -> bool {
        if !self.vis_on() {
            return true;
        }
        let Some(c) = self.frontiers.clusters().iter().find(|c| c.id == cluster) else {
            return false;
        };
        let res = self.grid.resolution();
        let cell = drone_pos.map(|v| (v / res).floor() as i32);
        let half = DWELL_FACING_DEG.to_radians() as f32;
        crate::viewpoint::sees_any(
            &self.grid,
            cell,
            &c.cells,
            self.config.routing_policy().reach,
            self.last_yaw.map(|y| (y, half)),
        )
    }

    fn end_dwell(&mut self, d: Dwell, waited: Timestamp, end: DwellEnd) {
        let arrival = if end == DwellEnd::Visit {
            self.record_region_arrival(d.cluster)
        } else {
            None
        };
        let recorded = arrival.is_some();
        let visits = arrival.as_ref().map(|a| a.0);
        if recorded {
            self.reselect.clear(d.cluster);
        }
        let faced = d
            .facing_since
            .map_or(0, |f| self.last_now.saturating_sub(f));
        let line = if end == DwellEnd::Unseen {
            format_dwell_unseen_line(d.cluster, waited, d.cycles, d.yaw_cycles, d.seen_cycles)
        } else if end == DwellEnd::Labelled {
            format_dwell_labelled_line(d.cluster, waited, d.cycles)
        } else {
            format_dwell_end_line(
                d.cluster,
                waited,
                d.cycles,
                faced,
                visits,
                self.config.max_cluster_visits,
            )
        };
        eprintln!("{line}");
        #[cfg(test)]
        self.dwell_lines.push(line);
        if let Some((_, lines)) = arrival {
            self.ledger_print(lines);
        }
        if end == DwellEnd::Unseen {
            // Mark the region unseen before the stall so the stall's lines print last.
            self.record_region_unseen(d.cluster);
            self.record_region_stall(d.cluster);
        }
        self.global_dwell = None;
        self.global_path = None;
        self.global_cluster = None;
        self.global_goal = None;
        self.clear_final_approach();
        self.mode = Mode::Local;
        self.low_gain_streak = 0;
        self.reset_global_stall();
    }

    fn record_region_arrival(&mut self, id: u64) -> Option<(u8, Vec<String>)> {
        let before = self
            .frontiers
            .clusters()
            .iter()
            .find(|c| c.id == id)
            .map(|c| (c.visits, c.approach))?;
        let prior: HashMap<u64, u8> = self
            .frontiers
            .clusters()
            .iter()
            .map(|c| (c.id, c.visits))
            .collect();
        if !self.frontiers.record_arrival(id) {
            return None;
        }
        let v = self
            .frontiers
            .clusters()
            .iter()
            .find(|c| c.id == id)
            .map_or(before.0, |c| c.visits);
        let cap = u8::try_from(RESELECT_CAP).unwrap_or(u8::MAX);
        self.frontiers.clear_stalls(before.1, cap);
        let max = self.config.max_cluster_visits;
        let mut lines = vec![format_ledger_arrival_line(id, before.1, v, max)];
        let cleared = self.frontiers.clear_unseen(before.1);
        if cleared > 0 {
            lines.push(format_skin_clear_line(id, before.1, cleared));
        }
        if before.0 < max && v >= max {
            lines.push(format_ledger_retired_line(id, before.1, v, id));
        }
        for c in self.frontiers.clusters() {
            let was = prior.get(&c.id).copied().unwrap_or(0);
            if c.id != id && was < max && c.visits >= max {
                lines.push(format_ledger_retired_line(c.id, before.1, c.visits, id));
            }
        }
        Some((v, lines))
    }

    fn ledger_print(&mut self, lines: Vec<String>) {
        for line in lines {
            eprintln!("{line}");
            #[cfg(test)]
            {
                if line.starts_with("[AETHER] cluster retired:") {
                    self.retirement_lines.push(line.clone());
                }
                self.ledger_lines.push(line);
            }
        }
    }

    fn emit_dwell(&mut self, drone_pos: [f32; 3]) -> [f32; 4] {
        let Some(mut d) = self.global_dwell else {
            return [
                drone_pos[0],
                drone_pos[1],
                drone_pos[2],
                self.last_target[3],
            ];
        };
        let band = self.config.flight_band;
        let goal = [
            d.goal[0],
            d.goal[1],
            clamp_z_to_flight_band(d.goal[2], band),
        ];
        let banned = |p: [f32; 3]| self.global_bans.iter().any(|b| same_tuple(b.tuple, p));
        let to_goal = !banned(goal)
            && self
                .grid
                .corridor_clear(drone_pos, goal, self.config.routing_policy());
        let p = if to_goal {
            goal
        } else {
            let pose = brake_target(drone_pos, band);
            let east = [pose[0] + 0.01, pose[1], pose[2]];
            let p = if banned(pose) { east } else { pose };
            if !d.hover_logged {
                d.hover_logged = true;
                let line = format_dwell_pose_line(p, goal, banned(goal), d.cluster);
                eprintln!("{line}");
                #[cfg(test)]
                self.dwell_lines.push(line);
            }
            p
        };
        d.face_yaw = self.centroid_yaw(p, d.cluster);
        self.global_dwell = Some(d);
        let moving = self
            .velocity
            .filter(|v| v[0].is_finite() && v[1].is_finite() && v[0].hypot(v[1]) > BRAKE_TURN_MPS);
        let yaw = match moving {
            Some(v) => v[1].atan2(v[0]),
            None => self.dwell_yaw(p, d.cluster),
        };
        self.record_global_emission(p, drone_pos);
        [p[0], p[1], p[2], yaw]
    }

    fn dwell_yaw(&self, p: [f32; 3], cluster: u64) -> f32 {
        self.centroid_yaw(p, cluster).unwrap_or(self.last_target[3])
    }

    fn centroid_yaw(&self, p: [f32; 3], cluster: u64) -> Option<f32> {
        let c = self
            .target_ref(cluster)
            .or_else(|| self.global_target.filter(|t| t.id == cluster))
            .map(|t| t.centroid)?;
        (!below_heading_min_xy(p, c) && c[0].is_finite() && c[1].is_finite())
            .then(|| (c[1] - p[1]).atan2(c[0] - p[0]))
    }

    /// Installs the selected route or brakes first; returns whether it braked.
    fn install_route(
        &mut self,
        drone_pos: [f32; 3],
        path: VecDeque<NodeId>,
        cluster: u64,
        approach: [f32; 3],
        via: Option<Via>,
        judge: bool,
    ) -> bool {
        if self.view_on()
            && dist3(drone_pos, approach) < self.config.arrival_radius
            && self.frontiers.is_alive(cluster)
        {
            self.start_dwell(drone_pos, cluster, approach, true);
            return false;
        }
        let head = path.front().copied();
        let first = via
            .and_then(|v| v.points().first().copied())
            .unwrap_or(approach);
        let at = head
            .and_then(|id| self.graph.position(id))
            .map_or(first, |p| [p.x, p.y, p.z]);
        let emitted = [
            at[0],
            at[1],
            clamp_z_to_flight_band(at[2], self.config.flight_band),
        ];
        let prev = [
            self.last_target[0],
            self.last_target[1],
            self.last_target[2],
        ];
        let why = if judge && !same_tuple(emitted, prev) {
            head_brake_why(
                &self.grid,
                self.stop_point,
                self.velocity,
                drone_pos,
                at,
                self.config.routing_policy(),
            )
        } else {
            None
        }
        .or_else(|| start_reversal_why(self.velocity, drone_pos, at));
        self.global_cluster = Some(cluster);
        self.global_target = self.target_ref(cluster);
        if let Some(why) = why {
            let head = match head {
                Some(id) => BrakeHead::Node(id),
                None if via.is_some_and(|v| !v.points().is_empty()) => BrakeHead::Waypoint(1),
                None => BrakeHead::Goal,
            };
            self.start_brake(drone_pos, head, at, BrakeSource::RouteStart, why);
            return true;
        }
        self.global_path = Some(path);
        self.global_goal = Some(approach);
        self.global_via = via.map_or_else(VecDeque::new, |v| v.points().iter().copied().collect());
        self.global_via_held = None;
        self.admitted_head = Some(at);
        self.reset_global_stall();
        false
    }

    /// Judges a new route head not yet admitted this cycle; returns whether it braked.
    fn judge_new_head(&mut self, drone_pos: [f32; 3]) -> bool {
        let Some(path) = self.global_path.as_ref() else {
            return false;
        };
        let node = path.front().copied();
        let at = match node {
            Some(id) => match self.graph.position(id) {
                Some(p) => [p.x, p.y, p.z],
                None => return false,
            },
            None => match self.final_approach_head() {
                Some(g) => g,
                None => return false,
            },
        };
        let emitted = [
            at[0],
            at[1],
            clamp_z_to_flight_band(at[2], self.config.flight_band),
        ];
        let prev = [
            self.last_target[0],
            self.last_target[1],
            self.last_target[2],
        ];
        if self.admitted_head == Some(at) || same_tuple(emitted, prev) {
            return false;
        }
        let Some(why) = head_brake_why(
            &self.grid,
            self.stop_point,
            self.velocity,
            drone_pos,
            at,
            self.config.routing_policy(),
        ) else {
            self.admitted_head = Some(at);
            return false;
        };
        let head = match node {
            Some(id) => BrakeHead::Node(id),
            None if !self.global_via.is_empty() => BrakeHead::Waypoint(1),
            None => BrakeHead::Goal,
        };
        self.start_brake(drone_pos, head, at, BrakeSource::NewHead, why);
        true
    }

    fn reroute(
        &mut self,
        drone_pos: [f32; 3],
        causes: &[InvalidationCause],
        exempt: Option<u64>,
        exit_exempt: Option<u64>,
        brake_exempt: Option<u64>,
        judge: bool,
    ) {
        match self.select_route_exempting(drone_pos, exempt, exit_exempt, brake_exempt) {
            RouteOutcome::Route {
                path,
                cluster,
                approach,
                via,
            } => {
                let line = format_route_invalidated_line(cluster, path.len(), approach, causes);
                eprintln!("{line}");
                #[cfg(test)]
                self.invalidation_lines.push(line);
                let _ = self.install_route(drone_pos, path, cluster, approach, via, judge);
            }
            RouteOutcome::Unroutable => {
                let line = format!(
                    "[AETHER] WARN: GLOBAL re-route unroutable {} — falling back to LOCAL{}",
                    self.unroutable_why(),
                    format_cause_suffix(causes)
                );
                eprintln!("{line}");
                #[cfg(test)]
                self.invalidation_lines.push(line);
                self.global_path = None;
                self.global_cluster = None;
                self.global_goal = None;
                self.clear_final_approach();
                self.mode = Mode::Local;
                self.low_gain_streak = 0;
            }
            RouteOutcome::NoClusters => {
                let (live, retired) = live_retired_counts(
                    &self.frontiers,
                    self.config.max_cluster_visits,
                    &self.skip_retired,
                );
                let line = format!(
                    "[AETHER] GLOBAL → DONE: no live unretired clusters \
                     (live={} retired={}) — hovering at current pose; \
                     reversible: a new live cluster or feasible gain \
                     ≥ {} wakes to LOCAL{}{}",
                    live,
                    retired,
                    self.config.gain_threshold,
                    done_retired_note(retired),
                    format_cause_suffix(causes)
                );
                eprintln!("{line}");
                #[cfg(test)]
                self.invalidation_lines.push(line);
                self.global_path = None;
                self.global_cluster = None;
                self.global_goal = None;
                self.clear_final_approach();
                self.mode = Mode::Done;
                self.low_gain_streak = 0;
                self.done_logged_counts = Some((live, retired));
                self.log_done_residue();
                self.log_done_retired_trail();
            }
        }
    }

    fn log_banned_in_route(&self, drone_pos: [f32; 3], bans: &BanView) {
        let Some(path) = self.global_path.as_ref() else {
            return;
        };
        let policy = self.config.routing_policy();
        let unbanned = BanView::default();
        let via: Vec<[f32; 3]> = self.global_via.iter().copied().collect();
        if global_route_blocked(
            path,
            drone_pos,
            &via,
            self.global_goal,
            &self.graph,
            &self.grid,
            policy,
            &unbanned,
        ) {
            return; // stale whatever the bans say
        }
        let Some((t, on, flight)) = self.banned_in_route(path, bans) else {
            return;
        };
        let why = match on {
            BanOn::Goal => "its goal is banned".to_string(),
            BanOn::Node(id) => format!("banned node {id} cannot be passed through"),
            BanOn::Via(k) => format!("its final-approach waypoint {k} is banned"),
        };
        eprintln!(
            "[AETHER] {} — re-routing: ENU=({:.2}, {:.2}, {:.2}) — the route is stale because {}",
            if flight {
                "GLOBAL emission banned"
            } else {
                "GLOBAL emission suppressed"
            },
            t[0],
            t[1],
            t[2],
            why
        );
    }

    /// First banned tuple on the route and whether its ban is flight-long (else a 10 s ring).
    fn banned_in_route(
        &self,
        path: &VecDeque<NodeId>,
        bans: &BanView,
    ) -> Option<([f32; 3], BanOn, bool)> {
        let band = self.config.flight_band;
        let emitted = |p: [f32; 3]| [p[0], p[1], clamp_z_to_flight_band(p[2], band)];
        let banned_goal = self
            .global_goal
            .map(emitted)
            .filter(|&g| bans.banned(g))
            .map(|g| (g, BanOn::Goal))
            .or_else(|| {
                self.global_via
                    .iter()
                    .enumerate()
                    .map(|(k, &w)| (emitted(w), k + 1))
                    .find(|&(w, _)| bans.banned(w))
                    .map(|(w, k)| (w, BanOn::Via(k)))
            });
        let banned_node = || {
            path.iter().find_map(|&id| {
                let p = self.graph.position(id)?;
                let t = emitted([p.x, p.y, p.z]);
                bans.banned(t).then_some((t, BanOn::Node(id)))
            })
        };
        let (t, on) = banned_goal.or_else(banned_node)?;
        let flight = self
            .global_bans
            .iter()
            .any(|b| b.until.is_none() && same_tuple(b.tuple, t));
        Some((t, on, flight))
    }

    fn invalidation_causes(
        &self,
        drone_pos: [f32; 3],
        bans: &BanView,
        path_is_stale: bool,
        cluster_live: bool,
        forced: ForcedReroute,
    ) -> Vec<InvalidationCause> {
        let mut out = Vec::new();
        if path_is_stale {
            let policy = self.config.routing_policy();
            match self.global_path.as_ref() {
                None => out.push(InvalidationCause::Blocked {
                    row: RouteBlock::NoRoute,
                    cell: None,
                }),
                Some(path) => {
                    let via: Vec<[f32; 3]> = self.global_via.iter().copied().collect();
                    let walk = |b: &BanView| {
                        global_route_first_block(
                            path,
                            drone_pos,
                            &via,
                            self.global_goal,
                            &self.graph,
                            &self.grid,
                            policy,
                            b,
                        )
                    };
                    let cause = match walk(&BanView::default()) {
                        Some(row) => InvalidationCause::Blocked {
                            row,
                            cell: self.route_block_cell(row, policy),
                        },
                        None => match (walk(bans), self.banned_in_route(path, bans)) {
                            (Some(row), Some((_, on, flight))) => InvalidationCause::Banned {
                                flight,
                                on,
                                row,
                                cell: self.route_block_cell(row, policy),
                            },
                            (row, _) => InvalidationCause::Unattributed { row },
                        },
                    };
                    out.push(cause);
                }
            }
        }
        if !cluster_live {
            out.push(match self.global_cluster {
                Some(id) if self.frontiers.is_residue(id) => {
                    InvalidationCause::Labelled { cluster: id }
                }
                cluster => InvalidationCause::Dissolved { cluster },
            });
        }
        for (set, kind) in [
            (forced.stall, ForcedKind::Stall),
            (forced.ban, ForcedKind::Ban),
            (forced.ring, ForcedKind::Ring),
        ] {
            if set {
                out.push(InvalidationCause::Forced(kind));
            }
        }
        out
    }

    fn route_block_cell(&self, row: RouteBlock, policy: CorridorPolicy) -> Option<[i32; 3]> {
        let first = |a: [f32; 3], b: [f32; 3]| {
            self.grid
                .corridor_first_block(a, b, policy)
                .filter(|&c| c != CORRIDOR_NON_FINITE_BLOCK)
        };
        match row {
            RouteBlock::Leg { a, b, .. } => first(a, b),
            RouteBlock::FinalHop { a, goal, .. } => first(a, goal),
            RouteBlock::ApproachLeg { a, b, .. } => first(a, b),
            RouteBlock::Edge { from, to } => {
                let pa = self.graph.position(from)?;
                let pb = self.graph.position(to)?;
                let (pa, pb) = ([pa.x, pa.y, pa.z], [pb.x, pb.y, pb.z]);
                first(pa, pb).or_else(|| first(pb, pa))
            }
            RouteBlock::NoRoute
            | RouteBlock::BannedGoal
            | RouteBlock::BannedVia(_)
            | RouteBlock::MissingNode(_)
            | RouteBlock::TrailingBanned => None,
        }
    }

    fn node_emitting(&self, tuple: [f32; 3]) -> Option<NodeId> {
        let band = self.config.flight_band;
        self.graph
            .node_ids()
            .filter(|&id| {
                self.graph.position(id).is_some_and(|p| {
                    same_tuple([p.x, p.y, clamp_z_to_flight_band(p.z, band)], tuple)
                })
            })
            .min()
    }

    fn final_banned_node(&self, id: NodeId) -> bool {
        let band = self.config.flight_band;
        self.graph.position(id).is_some_and(|p| {
            let t = [p.x, p.y, clamp_z_to_flight_band(p.z, band)];
            self.global_bans
                .iter()
                .any(|b| b.until.is_none() && same_tuple(b.tuple, t))
        })
    }

    fn bridged_by_replacement(&self, banned: NodeId, p: NodeId, n: NodeId) -> bool {
        let bans = self.ban_view();
        self.replacements.get(&banned).is_some_and(|ws| {
            ws.iter().any(|&w| {
                !bans.node_banned(&self.graph, w)
                    && self.graph.edge_admissible(w, p)
                    && self.graph.edge_admissible(w, n)
            })
        })
    }

    /// Reuse or place a waypoint replacing a flight-long banned node; never published to peers.
    fn replace_banned(
        &mut self,
        banned: NodeId,
        prev: LegEnd,
        next: LegEnd,
        joins: &[(NodeId, [f32; 3])],
        cell: [i32; 3],
        site: &str,
    ) -> Option<NodeId> {
        let bp = self.graph.position(banned)?;
        let bpos = [bp.x, bp.y, bp.z];
        let bans = self.ban_view();
        let mine = self.replacements.get(&banned).cloned().unwrap_or_default();
        let existing: Vec<(NodeId, [f32; 3])> = mine
            .iter()
            .filter(|&&w| !bans.node_banned(&self.graph, w))
            .filter_map(|&w| self.graph.position(w).map(|p| (w, [p.x, p.y, p.z])))
            .collect();
        let routing = self.config.routing_policy();
        let pilot = self.config.corridor_policy();
        let pick = replacement_search(
            bpos,
            prev,
            next,
            joins,
            &existing,
            mine.len() < REPLACEMENTS_PER_BAN,
            &self.grid,
            &self.graph,
            pilot,
            routing,
            &bans,
            self.config.flight_band,
        )?;
        let w = match pick.reuse {
            Some(w) => w,
            None => {
                let w = self.graph.add_replacement_node(pick.at);
                self.replacements.entry(banned).or_default().push(w);
                w
            }
        };
        for end in [prev, next] {
            if let LegEnd::Node(n, _) = end {
                self.graph.join_walked(w, n, &self.grid, routing);
            }
        }
        // No node end: join every joinable node; the search admitted the pick only if one exists.
        let mut joined: Vec<NodeId> = Vec::new();
        if !matches!(prev, LegEnd::Node(..)) && !matches!(next, LegEnd::Node(..)) {
            for &(n, p) in joins {
                if n != w && replacement_join_clear(&self.grid, pick.at, p, pilot, &bans) {
                    self.graph.join_walked(w, n, &self.grid, routing);
                    joined.push(n);
                }
            }
        }
        let line = format_replacement_line(
            banned,
            w,
            &pick,
            dist3(pick.at, bpos),
            site,
            prev,
            next,
            cell,
            &joined,
        );
        eprintln!("{line}");
        #[cfg(test)]
        self.replacement_lines.push(line);
        Some(w)
    }

    fn replacement_joins(&self, banned: NodeId, bans: &BanView) -> Vec<(NodeId, [f32; 3])> {
        let Some(bp) = self.graph.position(banned) else {
            return Vec::new();
        };
        let bpos = [bp.x, bp.y, bp.z];
        let mut out: Vec<(f32, NodeId, [f32; 3])> = Vec::new();
        let ids = self
            .graph
            .admissible_edges(banned)
            .map(|e| e.to)
            .chain(self.graph.attached_node());
        for n in ids {
            if n == banned
                || out.iter().any(|o| o.1 == n)
                || bans.node_banned(&self.graph, n)
                || self.graph.stranded_replacement(n)
            {
                continue;
            }
            if let Some(p) = self.graph.position(n) {
                let p = [p.x, p.y, p.z];
                out.push((dist3(p, bpos), n, p));
            }
        }
        out.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        out.into_iter().map(|(_, n, p)| (n, p)).collect()
    }

    fn bridge_route(&mut self, drone_pos: [f32; 3]) {
        if !self.global_bans.iter().any(|b| b.until.is_none()) {
            return;
        }
        let Some(path) = self.global_path.clone() else {
            return;
        };
        let bans = self.ban_view();
        let routing = self.config.routing_policy();
        let pos = |g: &TopologicalGraph, id: NodeId| g.position(id).map(|p| [p.x, p.y, p.z]);
        let mut prev = LegEnd::Drone(drone_pos);
        let mut out: VecDeque<NodeId> = VecDeque::with_capacity(path.len());
        let mut changed = false;
        let mut i = 0;
        while i < path.len() {
            let id = path[i];
            if !bans.node_banned(&self.graph, id) {
                if let Some(p) = pos(&self.graph, id) {
                    prev = LegEnd::Node(id, p);
                }
                out.push_back(id);
                i += 1;
                continue;
            }
            let j = (i..path.len())
                .find(|&k| !bans.node_banned(&self.graph, path[k]))
                .unwrap_or(path.len());
            let next = match path.get(j) {
                Some(&n) => pos(&self.graph, n).map(|p| LegEnd::Node(n, p)),
                None => self.final_approach_head().map(LegEnd::Goal),
            };
            let joins = match (prev, next) {
                (LegEnd::Drone(_), Some(LegEnd::Goal(_))) => self.replacement_joins(id, &bans),
                _ => Vec::new(),
            };
            let replaced = match next {
                Some(next) if j == i + 1 && self.final_banned_node(id) => self
                    .grid
                    .corridor_first_block(prev.pos(), next.pos(), routing)
                    .filter(|&c| c != CORRIDOR_NON_FINITE_BLOCK)
                    .and_then(|cell| {
                        self.replace_banned(id, prev, next, &joins, cell, "the route")
                    }),
                _ => None,
            };
            match replaced.and_then(|w| pos(&self.graph, w).map(|p| (w, p))) {
                Some((w, p)) => {
                    out.push_back(w);
                    prev = LegEnd::Node(w, p);
                    changed = true;
                }
                None => out.extend(path.range(i..j)),
            }
            i = j;
        }
        if changed {
            self.global_path = Some(out);
        }
    }

    fn bridge_read_box(
        &self,
        bpos: [f32; 3],
        a: [f32; 3],
        b: [f32; 3],
    ) -> crate::voxel_grid::DirtyBox {
        let res = self.grid.resolution();
        let cell = |p: [f32; 3]| p.map(|v| (v / res).floor() as i32);
        let ball = (REPLACEMENT_RADIUS_M / res).ceil() as i32;
        let pad = self
            .graph
            .margin_policy(self.config.routing_policy())
            .clearance_cells as i32
            + 1;
        let (ca, cb, cbn) = (cell(a), cell(b), cell(bpos));
        let lo = [0, 1, 2].map(|k| ca[k].min(cb[k]).min(cbn[k] - ball) - pad);
        let hi = [0, 1, 2].map(|k| ca[k].max(cb[k]).max(cbn[k] + ball) + pad);
        (lo, hi)
    }

    fn bridge_memo_observe(
        &mut self,
        dirty: Option<crate::voxel_grid::DirtyBox>,
        recentered: bool,
    ) {
        if recentered {
            self.bridge_memo.failed.clear();
        } else if let Some(d) = dirty {
            self.bridge_memo.touch(d);
        }
    }

    fn bridge_triple(
        &mut self,
        banned: NodeId,
        p: (NodeId, [f32; 3]),
        next: LegEnd,
        cell: [i32; 3],
    ) -> bool {
        let res = self.grid.resolution();
        let end = match next {
            LegEnd::Node(n, _) => BridgeEnd::Node(n),
            LegEnd::Goal(g) | LegEnd::Drone(g) => {
                BridgeEnd::Goal(g.map(|v| (v / res).floor() as i32))
            }
        };
        let key = (banned, p.0, end);
        let minted = self.replacements.get(&banned).map_or(0, Vec::len);
        if self
            .bridge_memo
            .failed
            .get(&key)
            .is_some_and(|&(_, n)| n == minted)
        {
            return false;
        }
        #[cfg(test)]
        {
            self.bridge_searches += 1;
        }
        let prev = LegEnd::Node(p.0, p.1);
        if self
            .replace_banned(banned, prev, next, &[], cell, "the ranking")
            .is_some()
        {
            self.bridge_memo.failed.remove(&key);
            return true;
        }
        let Some(bp) = self.graph.position(banned) else {
            return false;
        };
        let read = self.bridge_read_box([bp.x, bp.y, bp.z], p.1, next.pos());
        self.bridge_memo.failed.insert(key, (read, minted));
        false
    }

    fn bridge_for_ranking(
        &mut self,
        table: &mut AnchorTable,
        unrouted: &[(u64, AnchorChoice)],
        shell_blocked: &[u64],
    ) -> bool {
        let Some(from) = table.from else {
            return false;
        };
        if (unrouted.is_empty() && shell_blocked.is_empty())
            || !self.global_bans.iter().any(|b| b.until.is_none())
        {
            return false;
        }
        if self.bridge_memo.bans != self.global_bans {
            self.bridge_memo.failed.clear();
            self.bridge_memo.bans = self.global_bans.clone();
        }
        let routing = self.config.routing_policy();
        let bans = self.ban_view();
        let pos = |g: &TopologicalGraph, id: NodeId| g.position(id).map(|p| [p.x, p.y, p.z]);
        let first_block = |grid: &VoxelGrid, a: [f32; 3], b: [f32; 3]| {
            grid.corridor_first_block(a, b, routing)
                .filter(|&c| c != CORRIDOR_NON_FINITE_BLOCK)
        };
        let mut tried: HashSet<(NodeId, NodeId, BridgeEnd)> = HashSet::new();
        let mut grew = false;
        for (_, choice) in unrouted {
            let anchors = std::iter::once(choice.anchor).chain(choice.r_tier.map(|(a, _, _)| a));
            for anchor in anchors {
                let Some(path) = self.graph.route_path(from, anchor) else {
                    continue;
                };
                for k in 1..path.len().saturating_sub(1) {
                    let (p, b, n) = (path[k - 1], path[k], path[k + 1]);
                    if !self.final_banned_node(b)
                        || bans.node_banned(&self.graph, p)
                        || bans.node_banned(&self.graph, n)
                        || !tried.insert((b, p, BridgeEnd::Node(n)))
                        || self.bridged_by_replacement(b, p, n)
                    {
                        continue;
                    }
                    let (Some(pp), Some(np)) = (pos(&self.graph, p), pos(&self.graph, n)) else {
                        continue;
                    };
                    let Some(cell) = first_block(&self.grid, pp, np) else {
                        continue;
                    };
                    grew |= self.bridge_triple(b, (p, pp), LegEnd::Node(n, np), cell);
                }
            }
        }
        let rank = self.config.rank_policy();
        #[cfg(test)]
        let rank = RankPolicy {
            parent_goal_rule: self.view_off,
            ..rank
        };
        let mut rechoose: Vec<u64> = Vec::new();
        let reach = if shell_blocked.is_empty() {
            HashSet::new()
        } else {
            reachable_from(&self.graph, from)
        };
        let final_banned: HashSet<NodeId> = reach
            .iter()
            .copied()
            .filter(|&n| self.final_banned_node(n))
            .collect();
        if !final_banned.is_empty() {
            let res = self.grid.resolution();
            // Cloned: bridging grows the graph between reads.
            let blocked: Vec<FrontierCluster> = shell_blocked
                .iter()
                .filter_map(|&id| self.frontiers.clusters().iter().find(|c| c.id == id))
                .cloned()
                .collect();
            for cluster in &blocked {
                let mut candidates = final_banned.clone();
                while let Some((b, g)) = banned_anchor_goal(
                    GoalTarget::of(cluster),
                    &self.graph,
                    &self.grid,
                    rank,
                    &reach,
                    &candidates,
                    &bans,
                ) {
                    // Each candidate is removed once, so the loop terminates.
                    if !candidates.remove(&b) {
                        break;
                    }
                    let Some(path) = self.graph.route_path(from, b) else {
                        continue;
                    };
                    let Some(&p) = path.len().checked_sub(2).and_then(|k| path.get(k)) else {
                        continue;
                    };
                    let end = BridgeEnd::Goal(g.map(|v| (v / res).floor() as i32));
                    if bans.node_banned(&self.graph, p) || !tried.insert((b, p, end)) {
                        continue;
                    }
                    let Some(pp) = pos(&self.graph, p) else {
                        continue;
                    };
                    let Some(cell) = first_block(&self.grid, pp, g) else {
                        continue;
                    };
                    if self.bridge_triple(b, (p, pp), LegEnd::Goal(g), cell) {
                        grew = true;
                        rechoose.push(cluster.id);
                        break;
                    }
                }
            }
        }
        if !rechoose.is_empty() {
            let reach = reachable_from(&self.graph, from);
            for id in rechoose {
                let Some(cluster) = self.frontiers.clusters().iter().find(|c| c.id == id) else {
                    continue;
                };
                if let Some(choice) = choose_goal(
                    GoalTarget::of(cluster),
                    &self.graph,
                    &self.grid,
                    rank,
                    &reach,
                    &bans,
                ) {
                    table.choices.insert(id, choice);
                    self.anchor_cache.insert(id, choice.anchor);
                }
            }
        }
        grew
    }

    /// Bans (final) or suppresses (transient) the matched recent GLOBAL emission; true if matched.
    fn note_global_refusal(
        &mut self,
        refused: [f32; 3],
        class: RefusalClass,
        exact_only: bool,
    ) -> bool {
        let tol = REFUSAL_MATCH_VOXELS * self.grid.resolution() + 1e-6;
        let mut best: Option<(f32, usize)> = None;
        for (i, &(t, _)) in self.global_emitted.iter().enumerate() {
            if exact_only && !same_tuple(t, refused) {
                continue;
            }
            let d = (0..3)
                .map(|k| (t[k] - refused[k]).abs())
                .fold(0.0_f32, f32::max);
            if d <= tol && best.is_none_or(|(bd, _)| d <= bd) {
                best = Some((d, i));
            }
        }
        let Some((_, idx)) = best else {
            return false;
        };
        let (tuple, emitted_from) = self.global_emitted[idx];
        let existing = self
            .global_bans
            .iter()
            .position(|b| same_tuple(b.tuple, tuple));
        let repeat = match existing.map(|i| self.global_bans[i].until) {
            Some(None) => true,
            Some(Some(_)) => class == RefusalClass::Transient,
            None => false,
        };
        let enu = format!("ENU=({:.2}, {:.2}, {:.2})", tuple[0], tuple[1], tuple[2]);
        if repeat {
            eprintln!(
                "[AETHER] GLOBAL refusal repeats a live ban: {enu} — no-op (no re-route, nothing \
                 counted)"
            );
            return true;
        }
        let policy = self.config.corridor_policy();
        let block = self
            .grid
            .corridor_first_block(emitted_from, tuple, policy)
            .filter(|&c| c != CORRIDOR_NON_FINITE_BLOCK);
        let node = self.node_emitting(tuple);
        let brake = node.is_none() && self.brake_tuples.iter().any(|&b| same_tuple(b, tuple));
        let what = match node {
            Some(n) => format!("node {n}"),
            None if brake => "brake target".to_string(),
            None => "goal".to_string(),
        };
        let cell = match block {
            Some(c) => format!("first blocking cell ({}, {}, {})", c[0], c[1], c[2]),
            None => "the planner's leg reads clear".to_string(),
        };
        if let Some(i) = existing {
            self.global_bans.remove(i);
        }
        match class {
            RefusalClass::Final => {
                self.global_bans.push(GlobalBan {
                    tuple,
                    until: None,
                    block,
                });
                let keep_out = self.config.corridor_clearance_cells + 1;
                let exempt = node.is_some_and(|n| self.graph.exempt_from_spacing(n, keep_out));
                eprintln!(
                    "[AETHER] GLOBAL emission banned: {enu} — the pilot refused this {what} for \
                     good (final); never emitted again this flight, it stays a routing vertex \
                     ({cell}){}",
                    if exempt {
                        format!("; exempt from graph spacing (a replacement mints >= {keep_out} cells away)")
                    } else {
                        String::new()
                    }
                );
            }
            RefusalClass::Transient => {
                self.global_bans.push(GlobalBan {
                    tuple,
                    until: Some(self.last_now.saturating_add(GLOBAL_RING_TTL_NS)),
                    block,
                });
                let forced = self.mode == Mode::Global && self.route_emits(tuple);
                if forced {
                    self.force_reroute.ring = true;
                }
                eprintln!(
                    "[AETHER] GLOBAL emission suppressed {} s: {enu} — the pilot refused this \
                     {what} (transient; never a ban) ({cell}){}",
                    GLOBAL_RING_TTL_NS / 1_000_000_000,
                    if forced { " — re-routing" } else { "" }
                );
            }
        }
        true
    }

    fn release_commit(&mut self, reason: ReleaseReason, now: Timestamp, dist: f32) {
        let Some(c) = self.commit.take() else {
            return;
        };
        if reason.suppresses() {
            self.ring_suppress(c.target, now);
        }
        if reason == ReleaseReason::Stalled {
            self.local_stall_abandons = self.local_stall_abandons.saturating_add(1);
        }
        eprintln!(
            "{}",
            format_commit_release_line(reason, &c, now, dist, self.local_stall_abandons)
        );
    }

    fn ring_suppress(&mut self, p: [f32; 3], now: Timestamp) {
        self.suppression
            .push_back((p, now.saturating_add(RING_TTL_NS)));
        while self.suppression.len() > RING_CAP {
            self.suppression.pop_front();
        }
    }

    fn consume_uncommitted(&mut self, pos: [f32; 3], now: Timestamp) {
        let Some(u) = self.uncommitted.take() else {
            return;
        };
        if u.refused && self.mode == Mode::Local {
            self.ring_suppress(u.target, now);
            eprintln!(
                "{}",
                format_uncommitted_release_line(&u, now, dist3(pos, u.target))
            );
        }
    }

    /// One CPU planning cycle: commitment upkeep, candidate choice, mode machine, bookkeeping.
    fn plan_cycle(&mut self, inp: &CycleInputs<'_>) -> CycleOutcome {
        let now = inp.now;
        let pos = inp.drone_pos;
        let resolution = self.grid.resolution();

        self.suppression.retain(|&(_, expires)| expires > now);
        self.expire_route_skips(now);
        self.inherit_region_stall_skips();
        self.last_now = now;
        self.last_yaw = inp.yaw;
        let velocity = pose_velocity(self.prev_pose, pos, now);
        self.prev_pose = Some((pos, now));
        self.velocity = velocity;
        self.stop_point = stop_point(pos, velocity, self.config.pilot_max_accel_mps2);
        self.global_bans
            .retain(|b| b.until.is_none_or(|expiry| expiry > now));
        let was_lifted = self.liftoff == Liftoff::Lifted;
        self.liftoff = liftoff_update(self.liftoff, pos, self.config.flight_band);
        let lifted = self.liftoff == Liftoff::Lifted;
        if lifted && !was_lifted {
            eprintln!(
                "[AETHER] LOCAL stall clock armed: liftoff at pos=({:.2}, {:.2}, {:.2}) — \
                 >= {LIFTOFF_XY_M:.1} m xy from the first pose{}",
                pos[0],
                pos[1],
                pos[2],
                if self.config.flight_band.is_some() {
                    ", inside the flight band"
                } else {
                    ""
                }
            );
        }

        if self.mode != Mode::Local {
            self.commit = None;
        }
        if let Some(c) = self.commit {
            let dist = dist3(pos, c.target);
            let pause = StallPause {
                before_liftoff: !lifted,
                pivoting: pivot_exempt(pos, c.target, inp.yaw, self.config.heading_gate_floor_deg),
                dwell: false,
            };
            let c = c.sample(dist, now, pause);
            self.commit = Some(c);
            let committed_effective = inp.committed_gain.map(|raw| {
                compute_effective_gain(
                    raw,
                    c.target,
                    &self.pheromones,
                    self.drone_id,
                    self.config.swarm_penalty,
                    resolution,
                )
            });
            let reason = if c.refused {
                Some(ReleaseReason::Refused)
            } else if dist < self.config.arrival_radius {
                Some(ReleaseReason::Arrived)
            } else if !self
                .grid
                .corridor_clear(pos, c.target, self.config.corridor_policy())
            {
                Some(ReleaseReason::Infeasible)
            } else if committed_effective
                .is_some_and(|e| below_g_min(e, self.config.gain_threshold))
            {
                Some(ReleaseReason::GainCollapse)
            } else if stall_expired(c.progress, now) {
                Some(ReleaseReason::Stalled)
            } else {
                None
            };
            if let Some(reason) = reason {
                self.release_commit(reason, now, dist);
            }
        }
        self.consume_uncommitted(pos, now);

        if self.mode != Mode::Global || self.global_brake.is_some() {
            self.global_stall = None;
        }
        if let Some(tr) = self.global_stall {
            let pause = StallPause {
                before_liftoff: !lifted,
                pivoting: pivot_exempt(
                    pos,
                    tr.emission,
                    inp.yaw,
                    self.config.heading_gate_floor_deg,
                ),
                dwell: self.global_dwell.is_some(),
            };
            let tr = tr.sample(dist3(pos, tr.emission), now, pause);
            if tr.stalled(now) && self.margin_wait_on_head() {
                // A stall lapses the margin wait instead of skipping; the tracker re-arms.
                if let Some(w) = self.global_margin_wait.as_mut() {
                    w.lapsed = true;
                }
                self.global_stall = None;
            } else if tr.stalled(now) {
                self.stall_global_route(tr, pos, now);
            } else {
                self.global_stall = Some(tr);
            }
        }

        let winner = select_first_feasible_unsuppressed(
            inp.candidates,
            inp.gains,
            &self.suppression,
            &self.pheromones,
            self.drone_id,
            self.config.swarm_penalty,
            resolution,
            &self.grid,
            pos,
            self.config.corridor_policy(),
        );
        let effective_of = |raw: u32, p: [f32; 3]| {
            compute_effective_gain(
                raw,
                p,
                &self.pheromones,
                self.drone_id,
                self.config.swarm_penalty,
                resolution,
            )
        };
        let winner_scored = winner.map(|(i, raw)| (i, raw, effective_of(raw, inp.candidates[i])));
        let emitted = winner.map(|(r_best, _)| {
            let i = margin_preferred_winner(
                inp.candidates,
                inp.gains,
                &self.suppression,
                &self.pheromones,
                self.drone_id,
                self.config.swarm_penalty,
                resolution,
                &self.grid,
                pos,
                self.graph.margin_policy(self.config.corridor_policy()),
                self.config.gain_threshold,
                r_best,
            );
            (i, effective_of(inp.gains[i], inp.candidates[i]))
        });

        let capped = self.mode == Mode::Local && self.local_stall_abandons >= STALL_ABANDON_CAP;
        let (local_candidate, local_idx, best_gain, best_effective, emit_effective) = if capped {
            self.commit = None;
            eprintln!(
                "[AETHER] WARN: local commit stalled — {} stall abandons this LOCAL episode \
                 (cap {}); LOCAL treated as all-blocked (best_gain 0) until a mode transition",
                self.local_stall_abandons, STALL_ABANDON_CAP
            );
            (None, None, 0, 0.0, 0.0)
        } else if let Some(c) = self.commit {
            // Held: the committed point is candidate N+1 of the batch.
            let committed_raw = inp.committed_gain;
            let committed_scored = committed_raw.map(|raw| (raw, effective_of(raw, c.target)));
            let (best_raw, best_eff) = match (committed_scored, winner_scored) {
                (Some((c_raw, c_eff)), Some((_, w_raw, w_eff))) => {
                    if w_eff > c_eff {
                        (w_raw, w_eff)
                    } else {
                        (c_raw, c_eff)
                    }
                }
                (Some((c_raw, c_eff)), None) => (c_raw, c_eff),
                (None, Some((_, w_raw, w_eff))) => (w_raw, w_eff),
                (None, None) => (0, 0.0),
            };
            (
                Some(c.target),
                Some(inp.candidates.len()),
                best_raw,
                best_eff,
                best_eff,
            )
        } else {
            match winner_scored.zip(emitted) {
                Some(((_, raw, eff), (e, e_eff))) => {
                    (Some(inp.candidates[e]), Some(e), raw, eff, e_eff)
                }
                None => {
                    let suppressed = inp
                        .candidates
                        .iter()
                        .filter(|p| ring_suppresses(&self.suppression, **p))
                        .count();
                    let ring_note = if suppressed > 0 {
                        format!(" ({suppressed} ring-suppressed)")
                    } else {
                        String::new()
                    };
                    eprintln!(
                        "[AETHER] WARN: all candidates blocked — no supercover-feasible \
                         candidate among {}{}; emitting hover at current pose",
                        inp.candidates.len(),
                        ring_note
                    );
                    (None, None, 0, 0.0, 0.0)
                }
            }
        };

        let mode_before = self.mode;
        let target = self.update_and_select_target(pos, local_candidate, best_gain);

        if self.mode != mode_before {
            self.commit = None;
            self.local_stall_abandons = 0;
        }
        if self.mode == Mode::Local && self.commit.is_none() {
            if let Some(t) =
                local_candidate.filter(|_| !below_g_min(emit_effective, self.config.gain_threshold))
            {
                let pause = StallPause {
                    before_liftoff: !lifted,
                    pivoting: pivot_exempt(pos, t, inp.yaw, self.config.heading_gate_floor_deg),
                    dwell: false,
                };
                self.commit = Some(Commit::new(t, now, dist3(pos, t), pause));
                if let (Some((r_best, raw, _)), Some(e)) = (winner_scored, local_idx) {
                    if e != r_best {
                        let r = inp.candidates[r_best];
                        let margin = self.graph.margin_policy(self.config.corridor_policy());
                        let cell = self
                            .grid
                            .corridor_first_block(pos, r, margin)
                            .unwrap_or(CORRIDOR_NON_FINITE_BLOCK);
                        eprintln!(
                            "{}",
                            format_margin_preference_line(t, inp.gains[e], r, raw, cell)
                        );
                    }
                }
            }
        }
        self.uncommitted = match local_candidate {
            Some(t) if self.mode == Mode::Local && self.commit.is_none() => {
                debug_assert_eq!([target[0], target[1], target[2]], t);
                Some(UncommittedEmission {
                    target: t,
                    since: now,
                    refused: false,
                })
            }
            _ => None,
        };
        if self.mode == Mode::Global && self.global_brake.is_none() {
            let e = [target[0], target[1], target[2]];
            if self.global_stall.is_none_or(|tr| tr.emission != e) {
                let pause = StallPause {
                    before_liftoff: !lifted,
                    pivoting: pivot_exempt(pos, e, inp.yaw, self.config.heading_gate_floor_deg),
                    dwell: self.global_dwell.is_some(),
                };
                self.global_stall = Some(GlobalStall::anchor(e, dist3(pos, e), now, pause));
            }
        } else {
            self.global_stall = None;
        }

        CycleOutcome {
            target,
            best_gain,
            best_effective,
            local_idx,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_cycle(
        &mut self,
        drone_pos: [f32; 3],
        yaw: Option<f32>,
        now: Timestamp,
        batch: Vec<[f32; 3]>,
        gains: Vec<u32>,
        committed_appended: bool,
        cycle_started: std::time::Instant,
    ) -> [f32; 4] {
        let n_sampled = batch.len().saturating_sub(usize::from(committed_appended));
        let committed_gain = if committed_appended {
            gains.get(n_sampled).copied()
        } else {
            None
        };
        let outcome = self.plan_cycle(&CycleInputs {
            drone_pos,
            yaw,
            now,
            candidates: &batch[..n_sampled],
            gains: gains.get(..n_sampled).unwrap_or(&[]),
            committed_gain,
        });
        let chosen = outcome.target;
        self.advance_residue(drone_pos);

        let committed_age_s = self
            .commit
            .map(|c| now.saturating_sub(c.since) as f64 * 1e-9);
        eprintln!(
            "{}",
            format_plan_line(
                self.mode,
                drone_pos,
                chosen,
                outcome.best_gain,
                self.low_gain_streak,
                n_sampled,
                committed_age_s,
            )
        );

        // Raw gains, not effective: RViz colours candidates by raw information gain.
        self.last_candidates = batch;
        self.last_gains = gains;
        self.last_target_idx = outcome.local_idx;
        self.last_drone_pos = drone_pos;
        self.last_target = chosen;

        publish_own_intent(self.swarm.as_ref(), self.drone_id, chosen, now);

        // Stamp last so the intent publish falls inside the measured cycle time.
        self.last_cycle =
            CycleDiag::finish(cycle_started, outcome.best_gain, outcome.best_effective);
        chosen
    }

    fn global_emission(&self, drone_pos: [f32; 3]) -> Option<[f32; 4]> {
        if let Some(path) = &self.global_path {
            if let Some(&head) = path.front() {
                if let Some(hp) = self.graph.position(head) {
                    let yaw = self
                        .held_head_yaw(path, [hp.x, hp.y, hp.z], drone_pos)
                        .unwrap_or_else(|| (hp.y - drone_pos[1]).atan2(hp.x - drone_pos[0]));
                    let z = band_guarded_global_z(hp.z, self.config.flight_band, "node waypoint");
                    return Some([hp.x, hp.y, z, yaw]);
                }
            } else if let Some(&w) = self.global_via.front() {
                let yaw = self
                    .held_via_yaw(w, drone_pos)
                    .unwrap_or_else(|| (w[1] - drone_pos[1]).atan2(w[0] - drone_pos[0]));
                let z =
                    band_guarded_global_z(w[2], self.config.flight_band, "final-approach waypoint");
                return Some([w[0], w[1], z, yaw]);
            } else if let Some(goal) = self.global_goal {
                let yaw = (goal[1] - drone_pos[1]).atan2(goal[0] - drone_pos[0]);
                let z =
                    band_guarded_global_z(goal[2], self.config.flight_band, "final-hop approach");
                return Some([goal[0], goal[1], z, yaw]);
            }
        }
        None
    }

    /// Run the mode state machine for one cycle and return the target (x, y, z, yaw).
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
        self.admitted_head = None;
        if best_gain >= self.config.gain_threshold {
            self.low_gain_streak = 0;
        } else {
            self.low_gain_streak = self.low_gain_streak.saturating_add(1);
        }

        // Wake check runs first among the mode blocks: at most one mode transition per call.
        if self.mode == Mode::Done {
            // Judge new clusters before reading the live set, so a residue never wakes Done.
            self.refresh_residue(drone_pos);
            let (live, retired) = live_retired_counts(
                &self.frontiers,
                self.config.max_cluster_visits,
                &self.skip_retired,
            );
            let unjudged = self.residue.unjudged_unretired(
                &self.frontiers,
                self.config.max_cluster_visits,
                &self.skip_retired,
            );
            let wake_cluster = live > retired + unjudged;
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
                // Zero the streak so the gate cannot fire on the wake cycle.
                self.low_gain_streak = 0;
                self.done_logged_counts = None;
            } else if self.done_logged_counts != Some((live, retired)) {
                eprintln!("[AETHER] DONE: live={} retired={}", live, retired);
                self.done_logged_counts = Some((live, retired));
            }
        }

        let braking = self.mode == Mode::Global && self.brake_step(drone_pos);
        let dwelling = self.mode == Mode::Global && !braking && self.dwell_step(drone_pos);
        if self.mode == Mode::Global && !braking && !dwelling {
            let _ = self.gain_exit(drone_pos, best_gain);
        }
        if self.mode == Mode::Global && !braking && !dwelling {
            // A target dissolved by observation is the normal replan trigger; no visit counts.
            self.bridge_route(drone_pos);
            let bans = self.ban_view();
            let forced = std::mem::take(&mut self.force_reroute);
            if !forced.any()
                && self.global_cluster.is_some_and(|id| {
                    !self.frontiers.is_alive(id) && !self.frontiers.is_residue(id)
                })
            {
                let _ = self.adopt_successor(drone_pos, &bans);
            }
            let via: Vec<[f32; 3]> = self.global_via.iter().copied().collect();
            let path_is_stale = self
                .global_path
                .as_ref()
                .map(|p| {
                    global_route_blocked(
                        p,
                        drone_pos,
                        &via,
                        self.global_goal,
                        &self.graph,
                        &self.grid,
                        self.config.routing_policy(),
                        &bans,
                    )
                })
                .unwrap_or(true);
            if path_is_stale && !bans.is_empty() {
                self.log_banned_in_route(drone_pos, &bans);
            }
            let cluster_still_live = self
                .global_cluster
                .is_some_and(|id| self.frontiers.is_alive(id));
            if path_is_stale || !cluster_still_live || forced.any() {
                let causes = self.invalidation_causes(
                    drone_pos,
                    &bans,
                    path_is_stale,
                    cluster_still_live,
                    forced,
                );
                let exempt = reselect_exempt(&causes, self.global_cluster);
                let exit = reselect_exit_exempt(&causes, self.global_cluster);
                self.reroute(drone_pos, &causes, exempt, exit, None, true);
            }

            if self.mode == Mode::Global
                && self.global_brake.is_none()
                && self.global_dwell.is_none()
            {
                let _ = self.advance_global_path(drone_pos);
            }
            if self.mode == Mode::Global
                && self.global_brake.is_none()
                && self.global_dwell.is_none()
            {
                let _ = self.judge_new_head(drone_pos);
            }

            if self.mode == Mode::Global
                && self.global_brake.is_none()
                && self.global_dwell.is_none()
            {
                if let (Some(goal), Some(cluster)) = (self.global_goal, self.global_cluster) {
                    let dx = goal[0] - drone_pos[0];
                    let dy = goal[1] - drone_pos[1];
                    let dz = goal[2] - drone_pos[2];
                    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                    let arrived =
                        dist < self.config.arrival_radius && self.frontiers.is_alive(cluster);
                    if arrived && self.view_on() {
                        self.start_dwell(drone_pos, cluster, goal, false);
                    } else if arrived {
                        let ledger = self.record_region_arrival(cluster);
                        eprintln!(
                            "[AETHER] GLOBAL: arrived at cluster {} — switching to LOCAL",
                            cluster
                        );
                        if let Some((_, lines)) = ledger {
                            self.ledger_print(lines);
                        }
                        self.global_path = None;
                        self.global_cluster = None;
                        self.global_goal = None;
                        self.clear_final_approach();
                        self.mode = Mode::Local;
                        self.low_gain_streak = 0;
                        self.reselect.clear(cluster);
                        self.reset_global_stall();
                    }
                }
            }
        }

        if self.mode != Mode::Global {
            self.global_hold = None;
            self.global_stall = None;
            self.force_reroute = ForcedReroute::default();
            self.global_episode = None;
            self.global_margin_wait = None;
            self.global_target = None;
            self.global_brake = None;
            self.global_dwell = None;
            self.clear_final_approach();
        }

        if self.mode == Mode::Local && self.low_gain_streak >= self.config.hysteresis_k {
            match self.select_route(drone_pos) {
                RouteOutcome::Route {
                    path,
                    cluster,
                    approach,
                    via,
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
                    self.mode = Mode::Global;
                    self.global_episode = Some(GlobalEpisode::armed(drone_pos));
                    let _ = self.install_route(drone_pos, path, cluster, approach, via, true);
                }
                RouteOutcome::Unroutable => {
                    eprintln!(
                        "[AETHER] WARN: low-gain streak {} ≥ {} but routing unroutable {} — \
                         staying LOCAL",
                        self.low_gain_streak,
                        self.config.hysteresis_k,
                        self.unroutable_why(),
                    );
                }
                RouteOutcome::NoClusters => {
                    let (live, retired) = live_retired_counts(
                        &self.frontiers,
                        self.config.max_cluster_visits,
                        &self.skip_retired,
                    );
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
                    self.log_done_residue();
                    self.log_done_retired_trail();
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
            if self.global_brake.is_some() {
                return self.emit_brake(drone_pos);
            }
            if self.global_dwell.is_some() {
                return self.emit_dwell(drone_pos);
            }
            let emission = self.global_emission(drone_pos);
            if let Some(e) = emission.and_then(|e| self.emit_global(e, drone_pos)) {
                return e;
            }
        }
        match local_candidate {
            Some(c) => {
                let yaw = (c[1] - drone_pos[1]).atan2(c[0] - drone_pos[0]);
                [c[0], c[1], c[2], yaw]
            }
            None => {
                // Hover with the last yaw; yaw 0 on a cold start.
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

impl PlannerState {
    fn residue_policy(&self) -> ResiduePolicy {
        // Recentering keeps the drone RECENTER_MARGIN_XY of the extent inside each x/y edge.
        let (dx, dy, _) = self.grid.dims();
        let extent = dx.min(dy) as f32 * self.grid.resolution();
        ResiduePolicy {
            corridor: self.config.routing_policy(),
            flight_band: self.config.flight_band,
            gain_band: self.config.gain_band,
            ray_budget: RESIDUE_RAY_BUDGET,
            range_m: RESIDUE_RANGE_M,
            window_reach_m: extent * (1.0 - RECENTER_MARGIN_XY),
            vis_bar: false,
        }
    }

    /// Whether cluster `id` lies in a region where a viewing dwell ended unseen.
    fn skin_marked(&self, id: u64) -> bool {
        self.frontiers
            .clusters()
            .iter()
            .chain(self.frontiers.residue())
            .find(|c| c.id == id)
            .is_some_and(|c| self.frontiers.region_unseen(c.approach))
    }

    fn cluster_policy(&self, policy: &ResiduePolicy, id: u64) -> ResiduePolicy {
        ResiduePolicy {
            vis_bar: policy.vis_bar || self.skin_marked(id),
            ..*policy
        }
    }

    fn residue_seeds(&self, drone_pos: [f32; 3]) -> Vec<[f32; 3]> {
        let mut seeds: Vec<[f32; 3]> = self
            .graph
            .node_ids()
            .filter_map(|n| self.graph.position(n))
            .map(|p| [p.x, p.y, p.z])
            .collect();
        seeds.push(drone_pos);
        seeds
    }

    fn residue_slice_units(&self) -> u64 {
        #[cfg(test)]
        if let Some(u) = self.unobs_slice_units {
            return u;
        }
        RESIDUE_SLICE_UNITS
    }

    fn residue_meter(&self, now: Timestamp) -> Meter {
        match self.residue.meter {
            Some((at, m)) if at == now => m,
            _ => Meter::new(self.residue_slice_units()),
        }
    }

    fn unobs_line(&mut self, line: String) {
        eprintln!("{line}");
        #[cfg(test)]
        {
            self.unobs_log_lines.push(line.clone());
            self.unobs_lines.push(line);
        }
    }

    /// Re-judges residue labels and live clusters; runs before every ranking and DONE cycle.
    fn refresh_residue(&mut self, drone_pos: [f32; 3]) {
        let policy = self.residue_policy();
        if policy.flight_band.is_none() {
            self.residue.dirty = None;
            return;
        }
        let now = self.last_now;
        let mut meter = self.residue_meter(now);
        let gone: Vec<u64> = self
            .residue
            .records
            .keys()
            .copied()
            .filter(|id| !self.frontiers.is_residue(*id))
            .collect();
        let mut dissolved: Vec<(u64, ResidueRecord)> = Vec::new();
        for id in gone {
            let rec = self.residue.records.remove(&id).expect("listed");
            self.residue.reproofs.remove(&id);
            self.unobs_line(format_residue_dissolved_line(id, rec.cells.len()));
            dissolved.push((id, rec));
        }
        if let Some(region) = self.residue.dirty.take() {
            for rec in self.residue.records.values_mut() {
                if !rec.pending {
                    rec.queue_dirt(region);
                }
            }
        }
        // A label proved under the vis bar whose region was since unmarked must be re-proved.
        let unmarked: Vec<u64> = self
            .residue
            .records
            .iter()
            .filter(|(id, r)| r.proof.bar.is_some() && !r.pending && !self.skin_marked(**id))
            .map(|(id, _)| *id)
            .collect();
        for id in unmarked {
            let rec = self.residue.records.get_mut(&id).expect("listed");
            rec.pending = true;
            rec.scan = None;
            rec.queued = None;
        }
        let share = if self.residue.done_entry.is_some() {
            0
        } else {
            meter.left() / 2
        };
        let mut sub = Meter::new(share);
        residue_work(
            &self.grid,
            &mut self.residue,
            &policy,
            Work::Scans,
            &mut sub,
        );
        meter.spend(sub.spent());
        let mut seeds: Option<Vec<[f32; 3]>> = None;
        self.start_reproofs(false, &policy, drone_pos, &mut seeds);
        let live: Vec<(u64, Vec<GVox>)> = self
            .frontiers
            .clusters()
            .iter()
            .map(|c| (c.id, c.cells.clone()))
            .collect();
        let alive: HashSet<u64> = live.iter().map(|(id, _)| *id).collect();
        self.residue.verdicts.retain(|id, _| alive.contains(id));
        self.residue.firsts.retain(|(id, _)| alive.contains(id));
        for (id, cells) in live {
            let cpolicy = self.cluster_policy(&policy, id);
            match self.residue.verdicts.get(&id) {
                Some(LiveVerdict::Observable(w))
                    if witness_counts(&self.grid, w, &cpolicy, &cells) =>
                {
                    continue;
                }
                Some(LiveVerdict::Doubt {
                    why: DoubtReason::Budget,
                    at,
                }) if now.saturating_sub(*at) < RESIDUE_RETRY_NS => continue,
                _ => {}
            }
            // Only a proof without the vis bar is inherited; a successor's own sample may pass it.
            let mut scanned = 0_u64;
            let inherited = residue_targets(&cells, &self.grid, policy.gain_band)
                .ok()
                .and_then(|tg| {
                    dissolved.iter().find_map(|(from, rec)| {
                        (rec.proof.bar.is_none()
                            && subset_of(&rec.proof, &cells, &rec.cells, &tg)
                            && {
                                let (w, n) =
                                    weakened_counted(&rec.proof, &self.grid, &policy, None);
                                scanned += n;
                                !w
                            })
                        .then(|| {
                            (
                                *from,
                                ResidueProof {
                                    targets: tg.clone(),
                                    ..rec.proof.clone()
                                },
                            )
                        })
                    })
                });
            meter.spend(weakened_units(scanned));
            if let Some((from, proof)) = inherited {
                self.residue.firsts.retain(|(j, _)| *j != id);
                self.label_residue(id, cells, proof, Some(from), now);
                continue;
            }
            if let Some(k) = self.residue.firsts.iter().position(|(j, _)| *j == id) {
                if self.residue.firsts[k].1.job.barred() == cpolicy.vis_bar {
                    continue;
                }
                let (_, old) = self.residue.firsts.remove(k).expect("in range");
                let seeds = seeds.get_or_insert_with(|| self.residue_seeds(drone_pos));
                let job = ProofJob::first(&cells, &self.grid, &cpolicy, seeds);
                let mut again = ResidueJob::new(cells, job, now);
                again.done_wait = old.done_wait;
                self.residue.firsts.insert(k, (id, again));
                continue;
            }
            // A budget doubt is kept so the cluster stays rankable while its retry runs.
            if !matches!(
                self.residue.verdicts.get(&id),
                Some(LiveVerdict::Doubt {
                    why: DoubtReason::Budget,
                    ..
                })
            ) {
                self.residue.verdicts.remove(&id);
            }
            let seeds = seeds.get_or_insert_with(|| self.residue_seeds(drone_pos));
            let job = ProofJob::first(&cells, &self.grid, &cpolicy, seeds);
            self.residue
                .firsts
                .push_back((id, ResidueJob::new(cells, job, now)));
        }
        self.step_residue_jobs(&policy, &mut meter, drone_pos);
        self.residue.meter = Some((now, meter));
        self.residue.deferred = self.residue.unjudged();
        self.log_unobs_trail(&policy);
    }

    fn start_reproofs(
        &mut self,
        force: bool,
        policy: &ResiduePolicy,
        drone_pos: [f32; 3],
        seeds: &mut Option<Vec<[f32; 3]>>,
    ) -> Vec<u64> {
        let now = self.last_now;
        let rpolicy = self.reprove_policy(policy);
        let due: Vec<u64> = self
            .residue
            .records
            .iter()
            .filter(|(id, r)| {
                !self.residue.reproofs.contains_key(id)
                    && if force {
                        r.pending || r.unscanned()
                    } else {
                        r.pending && now.saturating_sub(r.proved_at) >= RESIDUE_RECHECK_NS
                    }
            })
            .map(|(id, _)| *id)
            .collect();
        for &id in &due {
            let rec = self.residue.records.get_mut(&id).expect("listed");
            rec.pending = true;
            rec.scan = None;
            rec.queued = None;
            let cells = rec.cells.clone();
            let seeds = seeds.get_or_insert_with(|| self.residue_seeds(drone_pos));
            let lpolicy = self.cluster_policy(&rpolicy, id);
            let job = self.reprove_job(&cells, &lpolicy, seeds);
            self.residue
                .reproofs
                .insert(id, ResidueJob::new(cells, job, now));
        }
        due
    }

    /// DONE-entry jobs first; then scans, re-proofs and first proofs share the rest fairly.
    fn step_residue_jobs(
        &mut self,
        policy: &ResiduePolicy,
        meter: &mut Meter,
        drone_pos: [f32; 3],
    ) -> bool {
        residue_work(
            &self.grid,
            &mut self.residue,
            policy,
            Work::DoneEntry,
            meter,
        );
        let kinds = [Work::Scans, Work::Reproofs, Work::Firsts];
        let busy: Vec<Work> = kinds
            .into_iter()
            .filter(|&k| residue_busy(&self.residue, k))
            .collect();
        let mut left = busy.len() as u64;
        for k in busy {
            let mut sub = Meter::new(meter.left() / left.max(1));
            residue_work(&self.grid, &mut self.residue, policy, k, &mut sub);
            meter.spend(sub.spent());
            left -= 1;
        }
        for k in kinds {
            residue_work(&self.grid, &mut self.residue, policy, k, meter);
        }
        let released = self.apply_reproofs();
        self.apply_firsts(policy, drone_pos);
        residue_work(&self.grid, &mut self.residue, policy, Work::Scans, meter);
        released
    }

    fn apply_reproofs(&mut self) -> bool {
        let now = self.last_now;
        let res = self.grid.resolution();
        let ended: Vec<u64> = self
            .residue
            .reproofs
            .iter()
            .filter(|(_, j)| !j.running())
            .map(|(id, _)| *id)
            .collect();
        let mut released = false;
        for id in ended {
            let job = self.residue.reproofs.remove(&id).expect("listed");
            if !self.frontiers.is_residue(id) || !self.residue.records.contains_key(&id) {
                continue;
            }
            let (verdict, _) = job.outcome.expect("ended");
            match verdict {
                ResidueVerdict::Residue(proof) => {
                    let rec = self.residue.records.get_mut(&id).expect("held");
                    let rule_changed = rec.proof.bar.is_some() != proof.bar.is_some();
                    let hold = rule_changed.then(|| format_residue_hold_line(id, &proof));
                    rec.proof = proof;
                    rec.proved_at = job.started_at;
                    rec.pending = false;
                    rec.scan = None;
                    rec.queued = None;
                    if let Some(d) = job.dirty_since {
                        rec.queue_dirt(d);
                    }
                    if let Some(line) = hold {
                        self.unobs_line(line);
                    }
                }
                ResidueVerdict::Observable(w) => {
                    self.release_residue(id, LiveVerdict::Observable(w), res);
                    released = true;
                }
                ResidueVerdict::Doubt(why) => {
                    self.release_residue(id, LiveVerdict::Doubt { why, at: now }, res);
                    released = true;
                }
            }
        }
        released
    }

    fn apply_firsts(&mut self, policy: &ResiduePolicy, drone_pos: [f32; 3]) {
        let now = self.last_now;
        let mut k = 0;
        while k < self.residue.firsts.len() {
            if self.residue.firsts[k].1.running() {
                k += 1;
                continue;
            }
            let (id, job) = self.residue.firsts.remove(k).expect("in range");
            if !self.frontiers.is_alive(id) {
                continue;
            }
            let (verdict, _) = job.outcome.expect("ended");
            match verdict {
                ResidueVerdict::Residue(proof) => {
                    let covered = held_targets(
                        &job.cells,
                        &self.grid,
                        policy.gain_band,
                        policy.corridor.reach,
                    )
                    .is_ok_and(|tg| subset_of(&proof, &job.cells, &job.cells, &tg));
                    if !covered {
                        let seeds = self.residue_seeds(drone_pos);
                        let cpolicy = self.cluster_policy(policy, id);
                        let fresh = ProofJob::first(&job.cells, &self.grid, &cpolicy, &seeds);
                        let mut again = ResidueJob::new(job.cells, fresh, now);
                        again.done_wait = job.done_wait;
                        self.residue.firsts.insert(k, (id, again));
                        k += 1;
                        continue;
                    }
                    self.label_residue(id, job.cells, proof, None, job.started_at);
                    if let (Some(rec), Some(d)) =
                        (self.residue.records.get_mut(&id), job.dirty_since)
                    {
                        rec.queue_dirt(d);
                    }
                }
                ResidueVerdict::Observable(w) => {
                    self.residue.verdicts.insert(id, LiveVerdict::Observable(w));
                }
                ResidueVerdict::Doubt(why) => {
                    self.residue
                        .verdicts
                        .insert(id, LiveVerdict::Doubt { why, at: now });
                }
            }
        }
    }

    fn advance_residue(&mut self, drone_pos: [f32; 3]) {
        let now = self.last_now;
        if self
            .residue
            .done_entry
            .as_ref()
            .is_some_and(|e| e.last != now)
        {
            self.end_done_entry(false);
        }
        if self.residue.idle() {
            return;
        }
        let policy = self.residue_policy();
        if policy.flight_band.is_none() {
            return;
        }
        let mut meter = self.residue_meter(now);
        let frontiers = &self.frontiers;
        self.residue
            .reproofs
            .retain(|id, _| frontiers.is_residue(*id));
        self.residue
            .firsts
            .retain(|(id, _)| frontiers.is_alive(*id));
        for (id, rec) in self.residue.records.iter_mut() {
            if !frontiers.is_residue(*id) {
                rec.scan = None;
                rec.queued = None;
            }
        }
        self.step_residue_jobs(&policy, &mut meter, drone_pos);
        self.residue.meter = Some((now, meter));
        self.residue.deferred = self.residue.unjudged();
    }

    fn log_unobs_trail(&mut self, policy: &ResiduePolicy) {
        let res = self.grid.resolution();
        let grid = &self.grid;
        let needs_front = |w: &Witness| witness_needs_front(grid, w, policy);
        let book = &mut self.residue;
        let lines = book.trail.observe(
            &book.verdicts,
            &book.deferred,
            self.frontiers.clusters(),
            self.frontiers.residue(),
            res,
            &needs_front,
        );
        for line in lines {
            self.unobs_trail_line(line);
        }
        #[cfg(test)]
        {
            let grid = &self.grid;
            let needs_front = |w: &Witness| witness_needs_front(grid, w, policy);
            self.residue.trail.check_current(
                &self.residue.verdicts,
                &self.residue.deferred,
                self.frontiers.clusters(),
                self.frontiers.residue(),
                res,
                &needs_front,
            );
        }
    }

    fn log_done_retired_trail(&mut self) {
        let retired: Vec<(u64, Option<TrailVerdict>)> = retired_ids(
            &self.frontiers,
            self.config.max_cluster_visits,
            &self.skip_retired,
        )
        .into_iter()
        .map(|id| (id, self.residue.trail.last(id)))
        .collect();
        if retired.is_empty() {
            return;
        }
        let line = format_unobs_done_retired_line(&retired, self.grid.resolution());
        self.unobs_trail_line(line);
    }

    fn unobs_trail_line(&mut self, line: String) {
        eprintln!("{line}");
        #[cfg(test)]
        self.unobs_log_lines.push(line);
    }

    fn reprove_policy(&self, policy: &ResiduePolicy) -> ResiduePolicy {
        #[cfg(test)]
        if let Some(b) = self.unobs_reprove_budget {
            return ResiduePolicy {
                ray_budget: b,
                ..*policy
            };
        }
        *policy
    }

    fn reprove_job(&self, cells: &[GVox], policy: &ResiduePolicy, seeds: &[[f32; 3]]) -> ProofJob {
        ProofJob::reprove(cells, &self.grid, policy, seeds)
    }

    /// Re-proves pending labels before DONE; returns true while DONE must wait.
    fn reprove_pending_now(&mut self, drone_pos: [f32; 3]) -> bool {
        let policy = self.residue_policy();
        if policy.flight_band.is_none() {
            return false;
        }
        let now = self.last_now;
        let mut meter = self.residue_meter(now);
        if self.residue.done_entry.is_none() {
            let mut seeds = None;
            let forced = self.start_reproofs(true, &policy, drone_pos, &mut seeds);
            for job in self.residue.reproofs.values_mut() {
                job.done_wait = true;
            }
            for (_, job) in self.residue.firsts.iter_mut() {
                job.done_wait = true;
            }
            self.residue.done_entry = Some(DoneEntry {
                since: now,
                last: now,
                deferred: 0,
                forced,
                logged: None,
            });
        }
        let released = self.step_residue_jobs(&policy, &mut meter, drone_pos);
        self.residue.meter = Some((now, meter));
        self.residue.deferred = self.residue.unjudged();
        self.log_unobs_trail(&policy);
        let waiting = self.residue.done_waiting();
        let entry = self.residue.done_entry.as_mut().expect("an episode");
        let new_cycle = entry.deferred == 0 || entry.last != now;
        entry.last = now;
        if !released && waiting.0.is_empty() && waiting.1.is_empty() {
            self.end_done_entry(true);
            return false;
        }
        if new_cycle {
            entry.deferred += 1;
        }
        if !released && entry.logged.as_ref() != Some(&waiting) {
            let line = format_unobs_done_deferred_line(&waiting.0, &waiting.1);
            entry.logged = Some(waiting);
            self.unobs_line(line);
        }
        true
    }

    fn unroutable_why(&self) -> &'static str {
        if self
            .residue
            .done_entry
            .as_ref()
            .is_some_and(|e| e.last == self.last_now)
        {
            "(DONE deferred: no live unretired cluster; residue proofs in progress)"
        } else {
            "(clusters live, no route)"
        }
    }

    fn end_done_entry(&mut self, entered: bool) {
        let Some(entry) = self.residue.done_entry.take() else {
            return;
        };
        for job in self
            .residue
            .reproofs
            .values_mut()
            .chain(self.residue.firsts.iter_mut().map(|(_, j)| j))
        {
            job.done_wait = false;
        }
        if entry.deferred > 0 {
            let line = format_unobs_done_deferral_end_line(
                entry.deferred,
                entry.last.saturating_sub(entry.since),
                &entry.forced,
                entered,
            );
            self.unobs_line(line);
        }
    }

    fn label_residue(
        &mut self,
        id: u64,
        cells: Vec<GVox>,
        proof: ResidueProof,
        inherited: Option<u64>,
        now: Timestamp,
    ) {
        let Some(c) = self
            .frontiers
            .clusters()
            .iter()
            .find(|c| c.id == id)
            .cloned()
        else {
            return;
        };
        let moved = self.frontiers.mark_residue(id);
        debug_assert!(moved, "a live cluster moves");
        self.residue.verdicts.remove(&id);
        let line = format_residue_label_line(&c, &proof, inherited);
        self.residue
            .records
            .insert(id, ResidueRecord::new(cells, proof, now));
        self.note_unobs_trail(id, TrailVerdict::Residue, &line);
        self.unobs_line(line);
    }

    fn release_residue(&mut self, id: u64, why: LiveVerdict, res: f32) {
        self.frontiers.release_residue(id);
        self.residue.records.remove(&id);
        let line = format_residue_release_line(id, &why, res);
        self.note_unobs_trail(id, TrailVerdict::released(&why), &line);
        self.residue.verdicts.insert(id, why);
        self.unobs_line(line);
        self.follow_release_trail(id, res);
    }

    fn follow_release_trail(&mut self, id: u64, res: f32) {
        let policy = self.residue_policy();
        let grid = &self.grid;
        let Some(v) = self.residue.verdicts.get(&id) else {
            return;
        };
        let held = TrailVerdict::of(v, &|w| witness_needs_front(grid, w, &policy));
        if let Some(line) = self.residue.trail.change(id, held, res) {
            self.unobs_trail_line(line);
        }
    }

    fn note_unobs_trail(&mut self, id: u64, v: TrailVerdict, line: &str) {
        self.residue.trail.note(id, v, line);
    }

    fn log_done_residue(&mut self) {
        if self.frontiers.residue().is_empty() {
            return;
        }
        let line = format_residue_done_line(self.frontiers.residue());
        self.unobs_line(line);
    }
}

/// Grid origin (world frame), dims (voxels), resolution (metres).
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

/// frontier_buf[i] is 1 when node i anchors a live frontier cluster; nodes go in NodeId order.
pub fn get_graph_nodes(positions_buf: &mut [f32], frontier_buf: &mut [u8]) -> Option<usize> {
    let guard = PLANNER_STATE.lock().ok()?;
    let state = guard.as_ref()?;
    let mut ids: Vec<NodeId> = state.graph.node_ids().collect();
    ids.sort_unstable();
    let anchors: HashSet<NodeId> = state
        .anchor_cache
        .iter()
        .filter(|(id, _)| state.frontiers.is_alive(**id))
        .map(|(_, node)| *node)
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
    *mode_out = state.mode.ffi_code();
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

fn count_u32(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

pub fn get_diagnostics(out: &mut crate::AetherDiagnostics) -> bool {
    let Ok(guard) = PLANNER_STATE.lock() else {
        return false;
    };
    let Some(state) = guard.as_ref() else {
        return false;
    };
    let (live, retired) = live_retired_counts(
        &state.frontiers,
        state.config.max_cluster_visits,
        &state.skip_retired,
    );
    *out = crate::AetherDiagnostics {
        cycle_time_ms: state.last_cycle.cycle_time_ms,
        gain_effective: state.last_cycle.gain_effective,
        gain_raw: state.last_cycle.gain_raw,
        low_gain_streak: state.low_gain_streak,
        pheromone_count: count_u32(state.pheromones.len()),
        peer_graph_node_count: count_u32(state.peer_graph_nodes.len()),
        graph_node_count: count_u32(state.graph.len()),
        frontier_live: count_u32(live),
        frontier_retired: count_u32(retired),
        mode: state.mode.ffi_code(),
    };
    true
}

/// Number of clusters labelled unobservable residue; not in the live or retired counts.
pub fn get_frontier_residue() -> Option<usize> {
    let guard = PLANNER_STATE.lock().ok()?;
    let state = guard.as_ref()?;
    Some(state.frontiers.residue().len())
}

#[cfg(test)]
mod tests;
