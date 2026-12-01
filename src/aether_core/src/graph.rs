// SPDX-License-Identifier: Apache-2.0

#![allow(dead_code)]

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::sync::OnceLock;

use crate::gridpath;
use crate::voxel_grid::{CorridorPolicy, DirtyBox, VoxelGrid, FREE};

pub(crate) const CRUMB_MIN_SPACING: f32 = 1.0;
pub(crate) const CRUMB_REATTACH_RADIUS: f32 = 2.5;
pub(crate) const CRUMB_MARGIN_CELLS: u32 = 1;
pub(crate) const EDGE_SEVER_GRIDS: u32 = 10;
pub(crate) const JOIN_SPLIT_PAIRS: usize = 4;

fn debug_graph_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("AETHER_DEBUG_GRAPH")
            .map(|v| !v.is_empty())
            .unwrap_or(false)
    })
}

pub type NodeId = u32;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Position {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Position {
    fn distance(self, other: Self) -> f32 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        let dz = self.z - other.z;
        (dx * dx + dy * dy + dz * dz).sqrt()
    }
}

impl From<[f32; 3]> for Position {
    fn from(p: [f32; 3]) -> Self {
        Self {
            x: p[0],
            y: p[1],
            z: p[2],
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Edge {
    pub to: NodeId,
    pub cost: f32,
}

#[derive(Copy, Clone, PartialEq)]
struct AStarEntry {
    f_score: f32,
    node: NodeId,
}

impl Eq for AStarEntry {}

impl PartialOrd for AStarEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for AStarEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .f_score
            .partial_cmp(&self.f_score)
            .unwrap()
            .then_with(|| self.node.cmp(&other.node))
    }
}

pub struct TopologicalGraph {
    node_spacing: f32,
    edge_max_length: f32,
    flight_band: Option<(f32, f32)>,
    next_id: NodeId,
    positions: HashMap<NodeId, Position>,
    edges: HashMap<NodeId, Vec<Edge>>,
    crumbs: HashSet<NodeId>,
    attach: Option<Attachment>,
    edge_watch: HashMap<(NodeId, NodeId), EdgeWatch>,
    crumb_margin_cells: u32,
    wait_cycles: u32,
    demoted: HashSet<(NodeId, NodeId)>,
    spacing_exempt: HashSet<NodeId>,
    exempt_keep_out_cells: i64,
    replacements: HashSet<NodeId>,
    chain_gap: Option<ChainGap>,
    chain_bridges: HashSet<NodeId>,
    sever_bridged: HashSet<(NodeId, NodeId)>,
    split_joined: HashSet<(NodeId, NodeId)>,
    #[cfg(test)]
    chain_bridge_off: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ChainGap {
    pub(crate) node: NodeId,
    pub(crate) attached: NodeId,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ChainBridge {
    Bridged {
        gap: ChainGap,
        nodes: Vec<NodeId>,
        margin: bool,
        metres: f32,
    },
    Broken { gap: ChainGap },
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SeverBridge {
    pub(crate) a: NodeId,
    pub(crate) b: NodeId,
    pub(crate) bridge: Option<(Vec<NodeId>, gridpath::Via)>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SplitJoin {
    pub(crate) a: NodeId,
    pub(crate) m: NodeId,
    pub(crate) nodes: Vec<NodeId>,
    pub(crate) via: gridpath::Via,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Attachment {
    node: NodeId,
    last_visible: [f32; 3],
    last_clear: [f32; 3],
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    Position::from(a).distance(Position::from(b))
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct EdgeWatch {
    blocked: bool,
    run: u32,
    fresh: bool,
    chain: bool,
    margin_blocked: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Minted {
    pub(crate) id: NodeId,
    pub(crate) crumb: bool,
    pub(crate) joined_to: Option<NodeId>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct EdgeChange {
    pub(crate) a: NodeId,
    pub(crate) b: NodeId,
    pub(crate) severed: bool,
    pub(crate) chain: bool,
}

impl EdgeWatch {
    fn admissible(self) -> bool {
        if self.chain {
            self.run < EDGE_SEVER_GRIDS
        } else {
            !self.blocked
        }
    }
}

fn edge_key(a: NodeId, b: NodeId) -> (NodeId, NodeId) {
    (a.min(b), a.max(b))
}

impl TopologicalGraph {
    pub fn new(node_spacing: f32, edge_max_length: f32, flight_band: Option<(f32, f32)>) -> Self {
        Self {
            node_spacing,
            edge_max_length,
            flight_band,
            next_id: 0,
            positions: HashMap::new(),
            edges: HashMap::new(),
            crumbs: HashSet::new(),
            attach: None,
            edge_watch: HashMap::new(),
            crumb_margin_cells: CRUMB_MARGIN_CELLS,
            wait_cycles: 0,
            demoted: HashSet::new(),
            spacing_exempt: HashSet::new(),
            exempt_keep_out_cells: 0,
            replacements: HashSet::new(),
            chain_gap: None,
            chain_bridges: HashSet::new(),
            sever_bridged: HashSet::new(),
            split_joined: HashSet::new(),
            #[cfg(test)]
            chain_bridge_off: false,
        }
    }

    #[cfg(test)]
    pub(crate) fn set_chain_bridge_off(&mut self, off: bool) {
        self.chain_bridge_off = off;
    }

    #[cfg(test)]
    pub(crate) fn set_attachment_for_test(
        &mut self,
        node: NodeId,
        last_visible: [f32; 3],
        last_clear: [f32; 3],
    ) {
        assert!(self.positions.contains_key(&node), "attach to a node");
        self.attach = Some(Attachment {
            node,
            last_visible,
            last_clear,
        });
    }

    #[cfg(test)]
    pub(crate) fn set_crumb_margin(&mut self, cells: u32) {
        self.crumb_margin_cells = cells;
    }

    #[cfg(test)]
    pub(crate) fn from_parts(
        node_spacing: f32,
        edge_max_length: f32,
        flight_band: Option<(f32, f32)>,
        nodes: &[(NodeId, [f32; 3])],
        edges: &[(NodeId, NodeId)],
    ) -> Self {
        let mut graph = Self::new(node_spacing, edge_max_length, flight_band);
        for &(id, p) in nodes {
            graph.positions.insert(id, p.into());
            graph.edges.entry(id).or_default();
            graph.next_id = graph.next_id.max(id + 1);
        }
        for &(a, b) in edges {
            let cost = graph.positions[&a].distance(graph.positions[&b]);
            graph
                .edges
                .get_mut(&a)
                .expect("edge source")
                .push(Edge { to: b, cost });
            graph
                .edges
                .get_mut(&b)
                .expect("edge target")
                .push(Edge { to: a, cost });
        }
        graph
    }

    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    pub fn position(&self, id: NodeId) -> Option<Position> {
        self.positions.get(&id).copied()
    }

    pub fn node_ids(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.positions.keys().copied()
    }

    pub fn edges(&self, id: NodeId) -> &[Edge] {
        self.edges.get(&id).map_or(&[], Vec::as_slice)
    }

    pub fn nearest_node(&self, pos: [f32; 3]) -> Option<NodeId> {
        let probe: Position = pos.into();
        self.positions
            .iter()
            .map(|(id, p)| (*id, p.distance(probe)))
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(id, _)| id)
    }

    pub fn insert_node_if_needed(&mut self, pos: [f32; 3], grid: &VoxelGrid) -> Option<NodeId> {
        let w2g = grid.world_to_grid(pos[0], pos[1], pos[2]);
        let existing_count = self.positions.len();
        let debug = debug_graph_enabled();
        let Some((ix, iy, iz)) = w2g else {
            if debug {
                eprintln!(
                    "[AETHER/graph] insert_node_if_needed: pos=({:.3},{:.3},{:.3}) w2g=None decision=out-of-bounds existing={}",
                    pos[0], pos[1], pos[2], existing_count
                );
            }
            return None;
        };
        let state = grid.get_voxel(ix, iy, iz);
        if state != FREE {
            if debug {
                eprintln!(
                    "[AETHER/graph] insert_node_if_needed: pos=({:.3},{:.3},{:.3}) w2g=({},{},{}) voxel={} decision=not-free existing={}",
                    pos[0], pos[1], pos[2], ix, iy, iz, state, existing_count
                );
            }
            return None;
        }
        if let Some((lo, hi)) = self.flight_band {
            if !(lo..=hi).contains(&pos[2]) {
                if debug {
                    eprintln!(
                        "[AETHER/graph] insert_node_if_needed: pos=({:.3},{:.3},{:.3}) w2g=({},{},{}) voxel=FREE decision=out-of-band band=[{:.2},{:.2}] existing={}",
                        pos[0], pos[1], pos[2], ix, iy, iz, lo, hi, existing_count
                    );
                }
                return None;
            }
        }

        let probe: Position = pos.into();
        let too_close = self
            .positions
            .iter()
            .filter(|(id, _)| !self.spacing_exempt.contains(id))
            .any(|(_, existing)| probe.distance(*existing) <= self.node_spacing)
            || self.in_exempt_keep_out(pos, grid.resolution());
        if too_close {
            if debug {
                eprintln!(
                    "[AETHER/graph] insert_node_if_needed: pos=({:.3},{:.3},{:.3}) w2g=({},{},{}) voxel=FREE decision=too-close existing={}",
                    pos[0], pos[1], pos[2], ix, iy, iz, existing_count
                );
            }
            return None;
        }
        if debug {
            eprintln!(
                "[AETHER/graph] insert_node_if_needed: pos=({:.3},{:.3},{:.3}) w2g=({},{},{}) voxel=FREE decision=INSERTING existing={}",
                pos[0], pos[1], pos[2], ix, iy, iz, existing_count
            );
        }

        let neighbors: Vec<(NodeId, f32)> = self
            .positions
            .iter()
            .filter_map(|(nid, npos)| {
                let dist = probe.distance(*npos);
                if dist > self.edge_max_length {
                    return None;
                }
                let (a, b) = ([probe.x, probe.y, probe.z], [npos.x, npos.y, npos.z]);
                if !grid.line_of_sight(a, b) {
                    return None;
                }
                if !grid.line_of_sight_observed(a, b) {
                    return None;
                }
                Some((*nid, dist))
            })
            .collect();

        let id = self.add_node(probe);
        for (neighbor_id, cost) in &neighbors {
            self.add_edge(id, *neighbor_id, *cost, false);
        }
        Some(id)
    }

    fn add_node(&mut self, pos: Position) -> NodeId {
        let id = self.next_id;
        self.next_id += 1;
        self.positions.insert(id, pos);
        self.edges.entry(id).or_default();
        id
    }

    fn add_edge(&mut self, a: NodeId, b: NodeId, cost: f32, chain: bool) {
        if a == b || self.has_edge(a, b) {
            return;
        }
        self.edges.entry(a).or_default().push(Edge { to: b, cost });
        self.edges.entry(b).or_default().push(Edge { to: a, cost });
        self.edge_watch.insert(
            edge_key(a, b),
            EdgeWatch {
                blocked: false,
                run: 0,
                fresh: true,
                chain,
                margin_blocked: false,
            },
        );
    }

    fn mark_flown(&mut self, a: NodeId, b: NodeId) {
        if let Some(w) = self.edge_watch.get_mut(&edge_key(a, b)) {
            w.chain = true;
        }
    }

    #[cfg(test)]
    pub(crate) fn is_chain_edge(&self, a: NodeId, b: NodeId) -> bool {
        self.edge_watch
            .get(&edge_key(a, b))
            .is_some_and(|w| w.chain)
    }

    #[cfg(test)]
    pub(crate) fn is_crumb(&self, id: NodeId) -> bool {
        self.crumbs.contains(&id)
    }

    pub(crate) fn attached_node(&self) -> Option<NodeId> {
        self.attach.map(|a| a.node)
    }

    pub(crate) fn wait_cycles(&self) -> u32 {
        self.wait_cycles
    }

    #[cfg(test)]
    pub(crate) fn crumb_count(&self) -> usize {
        self.crumbs.len()
    }

    pub(crate) fn edge_admissible(&self, a: NodeId, b: NodeId) -> bool {
        match self.edge_watch.get(&edge_key(a, b)) {
            Some(w) => w.admissible(),
            None => self.edges(a).iter().any(|e| e.to == b),
        }
    }

    pub(crate) fn admissible_edges(&self, id: NodeId) -> impl Iterator<Item = &Edge> + '_ {
        self.edges(id)
            .iter()
            .filter(move |e| self.edge_admissible(id, e.to))
    }

    #[cfg(test)]
    pub(crate) fn edge_blocked_run(&self, a: NodeId, b: NodeId) -> Option<u32> {
        self.edge_watch.get(&edge_key(a, b)).map(|w| w.run)
    }

    fn pose_admits(&self, pos: [f32; 3], grid: &VoxelGrid) -> bool {
        if !pos.iter().all(|v| v.is_finite()) {
            return false;
        }
        let Some((ix, iy, iz)) = grid.world_to_grid(pos[0], pos[1], pos[2]) else {
            return false;
        };
        if grid.get_voxel(ix, iy, iz) != FREE {
            return false;
        }
        self.flight_band
            .is_none_or(|(lo, hi)| (lo..=hi).contains(&pos[2]))
    }

    fn leg_verified(grid: &VoxelGrid, a: [f32; 3], b: [f32; 3], policy: CorridorPolicy) -> bool {
        grid.corridor_clear_observed(a, b, policy) && grid.corridor_clear_observed(b, a, policy)
    }

    pub(crate) fn margin_policy(&self, policy: CorridorPolicy) -> CorridorPolicy {
        CorridorPolicy {
            reach: policy.reach,
            ..CorridorPolicy::dilated(
                policy.clearance_cells + self.crumb_margin_cells,
                policy.start_exempt_cells,
            )
        }
    }

    fn pos_of(&self, id: NodeId) -> [f32; 3] {
        let p = self.positions[&id];
        [p.x, p.y, p.z]
    }

    fn has_edge(&self, a: NodeId, b: NodeId) -> bool {
        self.edges(a).iter().any(|e| e.to == b)
    }

    fn nearest_within(&self, pos: [f32; 3], radius: f32) -> Option<NodeId> {
        let probe: Position = pos.into();
        self.positions
            .iter()
            .map(|(id, p)| (*id, p.distance(probe)))
            .filter(|&(_, d)| d < radius)
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
            .map(|(id, _)| id)
    }

    fn nearest_spaced_within(&self, pos: [f32; 3], radius: f32) -> Option<NodeId> {
        let probe: Position = pos.into();
        self.positions
            .iter()
            .filter(|(id, _)| !self.spacing_exempt.contains(id))
            .map(|(id, p)| (*id, p.distance(probe)))
            .filter(|&(_, d)| d < radius)
            .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
            .map(|(id, _)| id)
    }

    fn in_exempt_keep_out(&self, pos: [f32; 3], res: f32) -> bool {
        if self.spacing_exempt.is_empty() {
            return false;
        }
        let cell = |p: [f32; 3]| p.map(|v| (v / res).floor() as i64);
        let c = cell(pos);
        self.spacing_exempt.iter().any(|id| {
            let e = cell(self.pos_of(*id));
            (0..3).map(|k| (c[k] - e[k]).abs()).max().unwrap_or(0) < self.exempt_keep_out_cells
        })
    }

    pub(crate) fn exempt_from_spacing(&mut self, id: NodeId, keep_out_cells: u32) -> bool {
        if !self.positions.contains_key(&id) {
            return false;
        }
        self.exempt_keep_out_cells = self.exempt_keep_out_cells.max(i64::from(keep_out_cells));
        self.spacing_exempt.insert(id)
    }

    pub(crate) fn is_spacing_exempt(&self, id: NodeId) -> bool {
        self.spacing_exempt.contains(&id)
    }

    pub(crate) fn track_pose(
        &mut self,
        pos: [f32; 3],
        grid: &VoxelGrid,
        policy: CorridorPolicy,
    ) -> Vec<Minted> {
        let mut minted = Vec::new();
        self.chain_gap = None;
        if !self.pose_admits(pos, grid) {
            return minted;
        }
        let margin = self.margin_policy(policy);
        let mut waited = false;
        if let Some(att) = self.attach {
            let a_pos = self.pos_of(att.node);
            if Self::leg_verified(grid, pos, a_pos, policy) {
                if Self::leg_verified(grid, pos, a_pos, margin) {
                    self.attach = Some(Attachment {
                        node: att.node,
                        last_visible: pos,
                        last_clear: pos,
                    });
                } else {
                    self.attach = Some(Attachment {
                        last_visible: pos,
                        ..att
                    });
                    if let Some(c) = self.try_mint_crumb(att.last_clear, att.node, grid, margin) {
                        minted.push(Minted {
                            id: c,
                            crumb: true,
                            joined_to: Some(att.node),
                        });
                        self.attach_from(c, pos, grid, policy);
                    }
                }
            } else if let Some(m) = self.reattach_candidate(pos, grid, policy) {
                self.attach_from(m, pos, grid, policy);
            } else if let Some(c) = self
                .try_mint_crumb(att.last_clear, att.node, grid, margin)
                .or_else(|| self.try_mint_crumb(att.last_visible, att.node, grid, policy))
            {
                minted.push(Minted {
                    id: c,
                    crumb: true,
                    joined_to: Some(att.node),
                });
                self.attach_from(c, pos, grid, policy);
            } else if let Some(m) = self
                .nearest_within(att.last_visible, CRUMB_MIN_SPACING)
                .filter(|&m| m != att.node)
            {
                self.attach_from(m, pos, grid, policy);
            } else {
                waited = true;
            }
        }
        let attached = self.attach.map(|a| a.node);
        if let Some(id) = self.insert_node_if_needed(pos, grid) {
            if let Some(a) = attached {
                if Self::leg_verified(grid, pos, self.pos_of(a), policy) {
                    if self.has_edge(id, a) {
                        self.mark_flown(id, a);
                    }
                } else {
                    self.chain_gap = Some(ChainGap {
                        node: id,
                        attached: a,
                    });
                }
            }
            minted.push(Minted {
                id,
                crumb: false,
                joined_to: None,
            });
            self.attach = Some(Attachment {
                node: id,
                last_visible: pos,
                last_clear: pos,
            });
            waited = false;
        }
        self.wait_cycles = if waited {
            self.wait_cycles.saturating_add(1)
        } else {
            0
        };
        minted
    }

    fn attach_from(
        &mut self,
        node: NodeId,
        pos: [f32; 3],
        grid: &VoxelGrid,
        policy: CorridorPolicy,
    ) {
        let n_pos = self.pos_of(node);
        let visible = Self::leg_verified(grid, pos, n_pos, policy);
        let clear = visible && Self::leg_verified(grid, pos, n_pos, self.margin_policy(policy));
        self.attach = Some(Attachment {
            node,
            last_visible: if visible { pos } else { n_pos },
            last_clear: if clear { pos } else { n_pos },
        });
    }

    fn try_mint_crumb(
        &mut self,
        at: [f32; 3],
        joined: NodeId,
        grid: &VoxelGrid,
        policy: CorridorPolicy,
    ) -> Option<NodeId> {
        let j_pos = self.pos_of(joined);
        if !self.pose_admits(at, grid)
            || self.nearest_spaced_within(at, CRUMB_MIN_SPACING).is_some()
            || self.in_exempt_keep_out(at, grid.resolution())
            || !Self::leg_verified(grid, at, j_pos, policy)
        {
            return None;
        }
        let c = self.add_node(at.into());
        self.crumbs.insert(c);
        self.add_edge(c, joined, dist(at, j_pos), true);
        Some(c)
    }

    fn reattach_candidate(
        &self,
        pos: [f32; 3],
        grid: &VoxelGrid,
        policy: CorridorPolicy,
    ) -> Option<NodeId> {
        let probe: Position = pos.into();
        let mut near: Vec<(f32, NodeId)> = self
            .positions
            .iter()
            .map(|(id, p)| (p.distance(probe), *id))
            .filter(|&(d, _)| d <= CRUMB_REATTACH_RADIUS)
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        near.into_iter()
            .map(|(_, id)| id)
            .find(|&id| Self::leg_verified(grid, pos, self.pos_of(id), policy))
    }

    pub(crate) fn observe_edges(
        &mut self,
        grid: &VoxelGrid,
        policy: CorridorPolicy,
        dirty: Option<DirtyBox>,
        full: bool,
    ) -> Vec<EdgeChange> {
        let res = f64::from(grid.resolution());
        let margin = self.margin_policy(policy);
        let pad = i64::from(margin.clearance_cells) + 1;
        let cell = |p: Position| {
            [
                (f64::from(p.x) / res).floor() as i64,
                (f64::from(p.y) / res).floor() as i64,
                (f64::from(p.z) / res).floor() as i64,
            ]
        };
        let mut keys: Vec<(NodeId, NodeId)> = self.edge_watch.keys().copied().collect();
        keys.sort_unstable();
        let mut changes = Vec::new();
        for key in keys {
            let (Some(pa), Some(pb)) = (
                self.positions.get(&key.0).copied(),
                self.positions.get(&key.1).copied(),
            ) else {
                continue;
            };
            let watch = self.edge_watch[&key];
            let (ca, cb) = (cell(pa), cell(pb));
            let touched = dirty.is_some_and(|(lo, hi)| {
                (0..3).all(|k| {
                    ca[k].min(cb[k]) - pad <= i64::from(hi[k])
                        && ca[k].max(cb[k]) + pad >= i64::from(lo[k])
                })
            });
            let rewalk = full || watch.fresh || touched;
            if rewalk {
                for (from, to, p, q) in [(key.0, key.1, pa, pb), (key.1, key.0, pb, pa)] {
                    if self.demoted.contains(&(from, to))
                        && grid.corridor_clear([p.x, p.y, p.z], [q.x, q.y, q.z], policy)
                    {
                        self.demoted.remove(&(from, to));
                    }
                }
            }
            let (blocked, margin_blocked) = if rewalk {
                let (a, b) = ([pa.x, pa.y, pa.z], [pb.x, pb.y, pb.z]);
                if watch.chain {
                    let clear = grid.corridor_clear_evidenced(a, b, policy)
                        && grid.corridor_clear_evidenced(b, a, policy);
                    (!clear, false)
                } else {
                    Self::s7_verdict(grid, a, b, policy, margin)
                }
            } else {
                (watch.blocked, watch.margin_blocked)
            };
            let run = if blocked {
                watch.run.saturating_add(1)
            } else {
                0
            };
            let next = EdgeWatch {
                blocked,
                run,
                fresh: false,
                margin_blocked,
                ..watch
            };
            let (was, now) = (watch.admissible(), next.admissible());
            if was != now {
                changes.push(EdgeChange {
                    a: key.0,
                    b: key.1,
                    severed: !now,
                    chain: watch.chain,
                });
            }
            self.edge_watch.insert(key, next);
        }
        changes
    }

    fn s7_verdict(
        grid: &VoxelGrid,
        a: [f32; 3],
        b: [f32; 3],
        policy: CorridorPolicy,
        margin: CorridorPolicy,
    ) -> (bool, bool) {
        let clear = grid.corridor_clear(a, b, policy) && grid.corridor_clear(b, a, policy);
        let margin_clear =
            clear && grid.corridor_clear(a, b, margin) && grid.corridor_clear(b, a, margin);
        (!clear, !margin_clear)
    }

    pub(crate) fn add_replacement_node(&mut self, at: [f32; 3]) -> NodeId {
        let id = self.add_node(at.into());
        self.replacements.insert(id);
        id
    }

    pub(crate) fn stranded_replacement(&self, id: NodeId) -> bool {
        (self.replacements.contains(&id) || self.chain_bridges.contains(&id))
            && self.admissible_edges(id).next().is_none()
    }

    pub(crate) fn chain_gap(&self) -> Option<ChainGap> {
        self.chain_gap
    }

    pub(crate) fn is_chain_bridge(&self, id: NodeId) -> bool {
        self.chain_bridges.contains(&id)
    }

    pub(crate) fn bridge_chain_gap(
        &mut self,
        grid: &VoxelGrid,
        policy: CorridorPolicy,
        routing: CorridorPolicy,
    ) -> Option<ChainBridge> {
        let gap = self.chain_gap.take()?;
        #[cfg(test)]
        if self.chain_bridge_off {
            return None;
        }
        Some(
            match self.bridge_between(gap.attached, gap.node, grid, policy, routing) {
                Some((nodes, via)) => ChainBridge::Bridged {
                    gap,
                    nodes,
                    margin: via.margin,
                    metres: via.metres,
                },
                None => ChainBridge::Broken { gap },
            },
        )
    }

    pub(crate) fn bridge_severed_edge(
        &mut self,
        a: NodeId,
        b: NodeId,
        grid: &VoxelGrid,
        policy: CorridorPolicy,
        routing: CorridorPolicy,
    ) -> Option<SeverBridge> {
        let flown = self
            .edge_watch
            .get(&edge_key(a, b))
            .is_some_and(|w| w.chain);
        if !flown || self.sever_bridged.contains(&edge_key(a, b)) {
            return None;
        }
        #[cfg(test)]
        if self.chain_bridge_off {
            return None;
        }
        let bridge = self
            .bridge_between(a, b, grid, policy, routing)
            .filter(|(nodes, _)| !nodes.is_empty());
        if bridge.is_some() {
            self.sever_bridged.insert(edge_key(a, b));
        }
        Some(SeverBridge { a, b, bridge })
    }

    pub(crate) fn reachable_from(&self, from: NodeId) -> HashSet<NodeId> {
        let mut seen: HashSet<NodeId> = HashSet::from([from]);
        let mut queue: VecDeque<NodeId> = VecDeque::from([from]);
        while let Some(id) = queue.pop_front() {
            for edge in self.admissible_edges(id) {
                if seen.insert(edge.to) {
                    queue.push_back(edge.to);
                }
            }
        }
        seen
    }

    fn outside_of(&self, component: &HashSet<NodeId>) -> Vec<NodeId> {
        self.node_ids()
            .filter(|id| {
                !component.contains(id)
                    && !self.stranded_replacement(*id)
                    && !self.spacing_exempt.contains(id)
            })
            .collect()
    }

    pub(crate) fn split_from(&self, seed: NodeId) -> bool {
        !self.outside_of(&self.reachable_from(seed)).is_empty()
    }

    pub(crate) fn join_across_split(
        &mut self,
        seed: NodeId,
        grid: &VoxelGrid,
        policy: CorridorPolicy,
        routing: CorridorPolicy,
    ) -> Option<SplitJoin> {
        #[cfg(test)]
        if self.chain_bridge_off {
            return None;
        }
        let component = self.reachable_from(seed);
        let in_window = |p: [f32; 3]| grid.world_to_grid(p[0], p[1], p[2]).is_some();
        let mut pairs: Vec<(f32, NodeId, NodeId)> = self
            .outside_of(&component)
            .into_iter()
            .filter_map(|m| {
                let pm = self.pos_of(m);
                let (d, a) = component
                    .iter()
                    .filter(|a| !self.spacing_exempt.contains(a))
                    .map(|&a| (dist(self.pos_of(a), pm), a))
                    .min_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)))?;
                // shortcut: a pair whose edge exists but is blocked is not bridged
                // round here (it waits for observe_edges); bridge it if a flight
                // ever ends early on such a split.
                (d <= gridpath::GRIDPATH_REACH_M
                    && in_window(pm)
                    && in_window(self.pos_of(a))
                    && !self.has_edge(a, m)
                    && !self.split_joined.contains(&edge_key(a, m)))
                .then_some((d, a, m))
            })
            .collect();
        pairs.sort_by(|x, y| x.0.total_cmp(&y.0).then((x.1, x.2).cmp(&(y.1, y.2))));
        for (_, a, m) in pairs.into_iter().take(JOIN_SPLIT_PAIRS) {
            if let Some((nodes, via)) = self.bridge_between(a, m, grid, policy, routing) {
                self.split_joined.insert(edge_key(a, m));
                return Some(SplitJoin { a, m, nodes, via });
            }
        }
        None
    }

    fn bridge_between(
        &mut self,
        from_id: NodeId,
        to_id: NodeId,
        grid: &VoxelGrid,
        policy: CorridorPolicy,
        routing: CorridorPolicy,
    ) -> Option<(Vec<NodeId>, gridpath::Via)> {
        let (from, to) = (self.pos_of(from_id), self.pos_of(to_id));
        let q = gridpath::Query {
            grid,
            rule: policy,
            margin: self.margin_policy(policy),
            flight_band: self.flight_band,
            blocks: &[],
        };
        let res = grid.resolution();
        let via = gridpath::find_chain_bridge(&q, from, to, |w| {
            self.pose_admits(w, grid) && !self.in_exempt_keep_out(w, res)
        })?;
        let mut nodes = Vec::with_capacity(via.points().len());
        let mut prev = from_id;
        for &w in via.points() {
            let id = self.add_node(w.into());
            self.chain_bridges.insert(id);
            self.join_walked(prev, id, grid, routing);
            nodes.push(id);
            prev = id;
        }
        self.join_walked(prev, to_id, grid, routing);
        Some((nodes, via))
    }

    pub(crate) fn join_walked(
        &mut self,
        a: NodeId,
        b: NodeId,
        grid: &VoxelGrid,
        policy: CorridorPolicy,
    ) -> bool {
        if a == b
            || self.has_edge(a, b)
            || !self.positions.contains_key(&a)
            || !self.positions.contains_key(&b)
        {
            return false;
        }
        let (pa, pb) = (self.pos_of(a), self.pos_of(b));
        let (blocked, margin_blocked) =
            Self::s7_verdict(grid, pa, pb, policy, self.margin_policy(policy));
        self.add_edge(a, b, dist(pa, pb), false);
        self.edge_watch.insert(
            edge_key(a, b),
            EdgeWatch {
                blocked,
                run: u32::from(blocked),
                fresh: false,
                chain: false,
                margin_blocked,
            },
        );
        true
    }

    pub fn shortest_path(&self, from: NodeId, to: NodeId) -> Option<Vec<NodeId>> {
        self.astar_over(from, to, |a, b| self.edge_admissible(a, b))
    }

    pub(crate) fn edge_preferred(&self, a: NodeId, b: NodeId) -> bool {
        if self.demoted.contains(&(a, b)) {
            return false;
        }
        match self.edge_watch.get(&edge_key(a, b)) {
            Some(w) => w.admissible() && (w.chain || !w.margin_blocked),
            None => self.edges(a).iter().any(|e| e.to == b),
        }
    }

    pub(crate) fn demote_if_refused(
        &mut self,
        from: NodeId,
        to: NodeId,
        grid: &VoxelGrid,
        policy: CorridorPolicy,
    ) -> bool {
        if !self.has_edge(from, to) {
            return false;
        }
        if !grid.corridor_clear(self.pos_of(from), self.pos_of(to), policy) {
            self.demoted.insert((from, to));
        }
        self.demoted.contains(&(from, to))
    }

    pub(crate) fn is_demoted(&self, from: NodeId, to: NodeId) -> bool {
        self.demoted.contains(&(from, to))
    }

    pub(crate) fn demoted_segments(&self) -> Vec<(NodeId, NodeId)> {
        let mut v: Vec<(NodeId, NodeId)> = self.demoted.iter().copied().collect();
        v.sort_unstable();
        v
    }

    pub(crate) fn route_path(&self, from: NodeId, to: NodeId) -> Option<Vec<NodeId>> {
        self.astar_over(from, to, |a, b| self.edge_preferred(a, b))
            .or_else(|| self.shortest_path(from, to))
    }

    pub(crate) fn preferred_path(&self, from: NodeId, to: NodeId) -> Option<Vec<NodeId>> {
        self.astar_over(from, to, |a, b| self.edge_preferred(a, b))
    }

    pub(crate) fn preferred_path_avoiding<F: Fn(NodeId) -> bool>(
        &self,
        from: NodeId,
        to: NodeId,
        avoid: F,
    ) -> Option<Vec<NodeId>> {
        self.astar_over(from, to, |a, b| !avoid(b) && self.edge_preferred(a, b))
    }

    pub(crate) fn admissible_path_avoiding<F: Fn(NodeId) -> bool>(
        &self,
        from: NodeId,
        to: NodeId,
        avoid: F,
    ) -> Option<Vec<NodeId>> {
        self.astar_over(from, to, |a, b| !avoid(b) && self.edge_admissible(a, b))
    }

    fn astar_over(
        &self,
        from: NodeId,
        to: NodeId,
        keep: impl Fn(NodeId, NodeId) -> bool,
    ) -> Option<Vec<NodeId>> {
        if !self.positions.contains_key(&from) || !self.positions.contains_key(&to) {
            return None;
        }
        if from == to {
            return Some(vec![from]);
        }

        let goal_pos = self.positions[&to];
        let start_pos = self.positions[&from];

        let mut open: BinaryHeap<AStarEntry> = BinaryHeap::new();
        let mut g_score: HashMap<NodeId, f32> = HashMap::new();
        let mut came_from: HashMap<NodeId, NodeId> = HashMap::new();

        g_score.insert(from, 0.0);
        open.push(AStarEntry {
            f_score: start_pos.distance(goal_pos),
            node: from,
        });

        while let Some(AStarEntry { node: current, .. }) = open.pop() {
            if current == to {
                let mut path = vec![current];
                let mut cur = current;
                while let Some(&prev) = came_from.get(&cur) {
                    path.push(prev);
                    cur = prev;
                }
                path.reverse();
                return Some(path);
            }

            let current_g = *g_score.get(&current).unwrap_or(&f32::INFINITY);

            for edge in self.edges(current).iter().filter(|e| keep(current, e.to)) {
                let Some(neighbor_pos) = self.positions.get(&edge.to).copied() else {
                    continue;
                };
                let tentative_g = current_g + edge.cost;
                let best_g = *g_score.get(&edge.to).unwrap_or(&f32::INFINITY);
                if tentative_g < best_g {
                    came_from.insert(edge.to, current);
                    g_score.insert(edge.to, tentative_g);
                    open.push(AStarEntry {
                        f_score: tentative_g + neighbor_pos.distance(goal_pos),
                        node: edge.to,
                    });
                }
            }
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel_grid::OCCUPIED;

    fn test_grid() -> VoxelGrid {
        let mut grid = VoxelGrid::new(150, 150, 20, 0.2);
        grid.set_origin(-15.0, -15.0, -2.0);
        grid
    }

    fn mark_free(grid: &mut VoxelGrid, pos: [f32; 3]) {
        let (ix, iy, iz) = grid
            .world_to_grid(pos[0], pos[1], pos[2])
            .expect("test coord must fall inside test_grid");
        grid.set_voxel(ix, iy, iz, FREE);
    }

    #[test]
    fn test_insert_first_node_in_free_space() {
        let mut grid = test_grid();
        mark_free(&mut grid, [0.0, 0.0, 0.0]);

        let mut graph = TopologicalGraph::new(5.0, 15.0, None);
        let id = graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &grid)
            .expect("first FREE insertion must succeed");

        assert_eq!(graph.len(), 1);
        let pos = graph.position(id).expect("new id must be retrievable");
        assert!((pos.x - 0.0).abs() < 1e-6);
        assert!((pos.y - 0.0).abs() < 1e-6);
        assert!((pos.z - 0.0).abs() < 1e-6);
        assert!(
            graph.edges(id).is_empty(),
            "first node has no existing neighbors, so no edges"
        );
    }

    #[test]
    fn test_insert_within_spacing_is_no_op() {
        let mut grid = test_grid();
        mark_free(&mut grid, [0.0, 0.0, 0.0]);
        mark_free(&mut grid, [2.0, 0.0, 0.0]);

        let mut graph = TopologicalGraph::new(5.0, 15.0, None);
        assert!(graph
            .insert_node_if_needed([0.0, 0.0, 0.0], &grid)
            .is_some());
        let second = graph.insert_node_if_needed([2.0, 0.0, 0.0], &grid);
        assert!(
            second.is_none(),
            "2m < 5m node_spacing — second insertion must be suppressed"
        );
        assert_eq!(graph.len(), 1);
    }

    #[test]
    fn test_insert_beyond_spacing_adds_node() {
        let mut grid = test_grid();
        mark_free(&mut grid, [0.0, 0.0, 0.0]);
        mark_free(&mut grid, [6.0, 0.0, 0.0]);

        let mut graph = TopologicalGraph::new(5.0, 15.0, None);
        let a = graph.insert_node_if_needed([0.0, 0.0, 0.0], &grid);
        let b = graph.insert_node_if_needed([6.0, 0.0, 0.0], &grid);

        assert!(a.is_some() && b.is_some());
        assert_ne!(a, b, "each insertion must mint a fresh NodeId");
        assert_eq!(graph.len(), 2);
    }

    #[test]
    fn test_insert_rejected_on_non_free_voxel() {
        let mut grid = test_grid();
        let (ix, iy, iz) = grid.world_to_grid(3.0, 0.0, 0.0).unwrap();
        grid.set_voxel(ix, iy, iz, OCCUPIED);
        let mut graph = TopologicalGraph::new(5.0, 15.0, None);
        assert!(graph
            .insert_node_if_needed([3.0, 0.0, 0.0], &grid)
            .is_none());
        assert_eq!(graph.len(), 0);

        let fresh = test_grid();
        let mut g2 = TopologicalGraph::new(5.0, 15.0, None);
        assert!(g2.insert_node_if_needed([0.0, 0.0, 0.0], &fresh).is_none());
        assert_eq!(g2.len(), 0);

        let fresh2 = test_grid();
        let mut g3 = TopologicalGraph::new(5.0, 15.0, None);
        assert!(g3
            .insert_node_if_needed([500.0, 0.0, 0.0], &fresh2)
            .is_none());
        assert_eq!(g3.len(), 0);
    }

    #[test]
    fn test_nearest_node() {
        let mut grid = test_grid();
        mark_free(&mut grid, [0.0, 0.0, 0.0]);
        mark_free(&mut grid, [10.0, 0.0, 0.0]);

        let mut graph = TopologicalGraph::new(5.0, 15.0, None);
        let a = graph.insert_node_if_needed([0.0, 0.0, 0.0], &grid).unwrap();
        let b = graph
            .insert_node_if_needed([10.0, 0.0, 0.0], &grid)
            .unwrap();

        assert_eq!(graph.nearest_node([4.0, 0.0, 0.0]), Some(a));
        assert_eq!(graph.nearest_node([7.0, 0.0, 0.0]), Some(b));

        let empty = TopologicalGraph::new(5.0, 15.0, None);
        assert!(empty.is_empty());
        assert_eq!(empty.nearest_node([0.0, 0.0, 0.0]), None);
    }

    #[test]
    fn test_edges_created_bidirectionally_within_range_with_los() {
        let mut grid = test_grid();
        mark_free(&mut grid, [0.0, 0.0, 0.0]);
        mark_free(&mut grid, [6.0, 0.0, 0.0]);
        mark_free(&mut grid, [12.0, 0.0, 0.0]);
        crate::voxel_grid::observe_leg(&mut grid, [0.0, 0.0, 0.0], [12.0, 0.0, 0.0]);

        let mut graph = TopologicalGraph::new(5.0, 15.0, None);
        let a = graph.insert_node_if_needed([0.0, 0.0, 0.0], &grid).unwrap();
        let b = graph
            .insert_node_if_needed([12.0, 0.0, 0.0], &grid)
            .unwrap();
        let c = graph.insert_node_if_needed([6.0, 0.0, 0.0], &grid).unwrap();

        let c_neighbors: Vec<NodeId> = graph.edges(c).iter().map(|e| e.to).collect();
        assert!(
            c_neighbors.contains(&a),
            "C must link to A (distance 6m ≤ 15m, clear LOS)"
        );
        assert!(
            c_neighbors.contains(&b),
            "C must link to B (distance 6m ≤ 15m, clear LOS)"
        );

        assert!(
            graph.edges(a).iter().any(|e| e.to == c),
            "A must carry back-edge to C"
        );
        assert!(
            graph.edges(b).iter().any(|e| e.to == c),
            "B must carry back-edge to C"
        );

        let c_to_a = graph.edges(c).iter().find(|e| e.to == a).unwrap();
        assert!(
            (c_to_a.cost - 6.0).abs() < 1e-4,
            "edge cost must match Euclidean distance"
        );
    }

    #[test]
    fn test_no_edge_beyond_max_length() {
        let mut grid = test_grid();
        mark_free(&mut grid, [-10.0, 0.0, 0.0]);
        mark_free(&mut grid, [10.0, 0.0, 0.0]);

        let mut graph = TopologicalGraph::new(5.0, 15.0, None);
        let a = graph
            .insert_node_if_needed([-10.0, 0.0, 0.0], &grid)
            .unwrap();
        let b = graph
            .insert_node_if_needed([10.0, 0.0, 0.0], &grid)
            .unwrap();

        assert!(
            graph.edges(a).is_empty(),
            "A—B distance 20m exceeds 15m edge_max_length, no edge expected"
        );
        assert!(graph.edges(b).is_empty());
    }

    #[test]
    fn test_no_edge_through_occupied_wall() {
        let mut grid = test_grid();
        mark_free(&mut grid, [0.0, 0.0, 0.0]);
        mark_free(&mut grid, [10.0, 0.0, 0.0]);
        let (ix, iy, iz) = grid
            .world_to_grid(5.0, 0.0, 0.0)
            .expect("midpoint must fall inside test_grid");
        grid.set_voxel(ix, iy, iz, OCCUPIED);

        let mut graph = TopologicalGraph::new(5.0, 15.0, None);
        let a = graph.insert_node_if_needed([0.0, 0.0, 0.0], &grid).unwrap();
        let b = graph
            .insert_node_if_needed([10.0, 0.0, 0.0], &grid)
            .unwrap();

        assert!(
            graph.edges(a).is_empty(),
            "LOS blocked by OCCUPIED voxel on direct path — no edge"
        );
        assert!(graph.edges(b).is_empty());
    }

    fn build_graph(
        nodes: &[(NodeId, [f32; 3])],
        edges: &[(NodeId, NodeId, f32)],
    ) -> TopologicalGraph {
        let mut graph = TopologicalGraph::new(5.0, 15.0, None);
        let mut max_id = 0;
        for (id, p) in nodes {
            graph.positions.insert(*id, (*p).into());
            graph.edges.insert(*id, Vec::new());
            if *id > max_id {
                max_id = *id;
            }
        }
        graph.next_id = max_id + 1;
        for (u, v, cost) in edges {
            graph
                .edges
                .get_mut(u)
                .expect("source of test edge must be in positions")
                .push(Edge {
                    to: *v,
                    cost: *cost,
                });
            graph
                .edges
                .get_mut(v)
                .expect("target of test edge must be in positions")
                .push(Edge {
                    to: *u,
                    cost: *cost,
                });
        }
        graph
    }

    #[test]
    fn test_astar_chain() {
        let graph = build_graph(
            &[
                (0, [0.0, 0.0, 0.0]),
                (1, [1.0, 0.0, 0.0]),
                (2, [2.0, 0.0, 0.0]),
                (3, [3.0, 0.0, 0.0]),
            ],
            &[(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)],
        );
        assert_eq!(graph.shortest_path(0, 3), Some(vec![0, 1, 2, 3]));
    }

    #[test]
    fn test_astar_prefers_cheaper() {
        let graph = build_graph(
            &[
                (0, [0.0, 0.0, 0.0]),
                (1, [1.0, 0.0, 0.0]),
                (2, [100.0, 0.0, 0.0]),
                (3, [2.0, 0.0, 0.0]),
            ],
            &[(0, 1, 1.0), (1, 3, 1.0), (0, 2, 100.0), (2, 3, 98.0)],
        );
        assert_eq!(graph.shortest_path(0, 3), Some(vec![0, 1, 3]));
    }

    #[test]
    fn test_astar_disconnected_returns_none() {
        let graph = build_graph(
            &[
                (0, [0.0, 0.0, 0.0]),
                (1, [1.0, 0.0, 0.0]),
                (2, [100.0, 0.0, 0.0]),
                (3, [101.0, 0.0, 0.0]),
            ],
            &[(0, 1, 1.0), (2, 3, 1.0)],
        );
        assert_eq!(graph.shortest_path(0, 3), None);
    }

    #[test]
    fn test_astar_source_equals_target() {
        let graph = build_graph(&[(0, [0.0, 0.0, 0.0])], &[]);
        assert_eq!(graph.shortest_path(0, 0), Some(vec![0]));
    }

    fn test_grid_with_floor(origin_z: f32) -> VoxelGrid {
        let mut grid = VoxelGrid::new(150, 150, 20, 0.2);
        grid.set_origin(-15.0, -15.0, origin_z);
        grid
    }

    fn assert_in_window_free(grid: &VoxelGrid, pos: [f32; 3]) {
        let (ix, iy, iz) = grid
            .world_to_grid(pos[0], pos[1], pos[2])
            .expect("fixture pose must be in-window");
        assert_eq!(
            grid.get_voxel(ix, iy, iz),
            FREE,
            "fixture pose {pos:?} must be FREE"
        );
    }

    #[test]
    fn test_mint_refuses_below_band_pose() {
        let mut grid = test_grid();
        let tumble = [0.0_f32, 0.0, -1.45];
        mark_free(&mut grid, tumble);
        assert_in_window_free(&grid, tumble);

        let mut graph = TopologicalGraph::new(5.0, 15.0, Some((1.0, 3.5)));
        assert_eq!(
            graph.insert_node_if_needed(tumble, &grid),
            None,
            "a below-band pose must not mint (parent minted it)"
        );
        assert_eq!(graph.len(), 0, "node count must be unchanged");
        assert!(graph.is_empty());

        let in_band = [0.0_f32, 0.0, 1.5];
        mark_free(&mut grid, in_band);
        assert_in_window_free(&grid, in_band);
        assert!(
            graph.insert_node_if_needed(in_band, &grid).is_some(),
            "the in-band control pose must mint on the same graph"
        );
        assert_eq!(graph.len(), 1);
    }

    #[test]
    fn test_mint_refuses_above_band_pose() {
        let mut grid = test_grid_with_floor(0.0);
        let above = [0.0_f32, 0.0, 3.7];
        mark_free(&mut grid, above);
        assert_in_window_free(&grid, above);

        let mut graph = TopologicalGraph::new(5.0, 15.0, Some((1.0, 3.5)));
        assert_eq!(
            graph.insert_node_if_needed(above, &grid),
            None,
            "an above-band pose must not mint"
        );
        assert_eq!(graph.len(), 0);
    }

    #[test]
    fn test_mint_band_edges_closed_intervals() {
        let mut grid = test_grid_with_floor(0.0);
        let (lo, hi) = (1.0_f32, 3.5_f32);
        let step = grid.resolution();
        let at_lo = [-6.0_f32, 0.0, lo];
        let at_hi = [6.0_f32, 0.0, hi];
        let below_lo = [0.0_f32, -6.0, lo - step];
        let above_hi = [0.0_f32, 6.0, hi + step];
        for p in [at_lo, at_hi, below_lo, above_hi] {
            mark_free(&mut grid, p);
            assert_in_window_free(&grid, p);
        }

        let mut graph = TopologicalGraph::new(5.0, 15.0, Some((lo, hi)));
        assert!(
            graph.insert_node_if_needed(at_lo, &grid).is_some(),
            "z == lo must mint (closed interval)"
        );
        assert!(
            graph.insert_node_if_needed(at_hi, &grid).is_some(),
            "z == hi must mint (closed interval)"
        );
        assert_eq!(graph.len(), 2);
        assert_eq!(
            graph.insert_node_if_needed(below_lo, &grid),
            None,
            "one voxel step below lo must refuse"
        );
        assert_eq!(
            graph.insert_node_if_needed(above_hi, &grid),
            None,
            "one voxel step above hi must refuse"
        );
        assert_eq!(
            graph.len(),
            2,
            "the two refusals must leave the count alone"
        );
    }

    #[test]
    fn test_mint_band_none_is_legacy() {
        let mut grid = test_grid();
        let tumble = [0.0_f32, 0.0, -1.45];
        mark_free(&mut grid, tumble);
        assert_in_window_free(&grid, tumble);

        let mut graph = TopologicalGraph::new(5.0, 15.0, None);
        let id = graph
            .insert_node_if_needed(tumble, &grid)
            .expect("band None: the parent behaviour — the pose mints");
        assert_eq!(graph.len(), 1);
        let p = graph.position(id).expect("minted id must resolve");
        assert_eq!(p.z, -1.45, "stored position is the raw pose");
    }
}

#[cfg(test)]
mod s31_tests {
    use super::*;
    use crate::voxel_grid::{observe_leg, EVIDENCE_SOLID, OCCUPIED, UNKNOWN};

    fn r2k2() -> CorridorPolicy {
        CorridorPolicy::dilated(2, 2.0)
    }

    fn set_world(grid: &mut VoxelGrid, p: [f32; 3], state: u8) {
        let (ix, iy, iz) = grid.world_to_grid(p[0], p[1], p[2]).expect("in window");
        grid.set_voxel(ix, iy, iz, state);
    }

    fn observed_grid(dims: [usize; 3], origin: [f32; 3]) -> VoxelGrid {
        let mut g = VoxelGrid::new(dims[0], dims[1], dims[2], 0.2);
        g.set_origin(origin[0], origin[1], origin[2]);
        for ix in 0..dims[0] {
            for iy in 0..dims[1] {
                for iz in 0..dims[2] {
                    g.set_voxel(ix, iy, iz, FREE);
                }
            }
        }
        g
    }

    #[test]
    fn test_spacing_exempt_node_admits_a_replacement_outside_its_keep_out() {
        let grid = observed_grid([100, 60, 20], [-10.0, -6.0, 0.0]);
        let mut g = TopologicalGraph::new(5.0, 15.0, None);
        let b = g.insert_node_if_needed([0.0, 0.0, 2.0], &grid).unwrap();
        assert_eq!(
            g.insert_node_if_needed([0.7, 0.0, 2.0], &grid),
            None,
            "parent: inside the 5 m spacing"
        );
        assert!(g.exempt_from_spacing(b, 3));
        assert!(!g.exempt_from_spacing(b, 3), "already exempt");
        assert!(!g.exempt_from_spacing(99, 3), "no such node");
        assert!(g.is_spacing_exempt(b));
        assert_eq!(
            g.insert_node_if_needed([0.5, 0.0, 2.0], &grid),
            None,
            "2 cells: inside the keep-out"
        );
        let r = g
            .insert_node_if_needed([0.7, 0.0, 2.0], &grid)
            .expect("3 cells: the replacement mints");
        assert!(g.edges(r).iter().any(|e| e.to == b), "joined to B (S7)");
        assert!(!g.is_spacing_exempt(r));
        assert_eq!(
            g.insert_node_if_needed([1.9, 0.0, 2.0], &grid),
            None,
            "the replacement's own spacing holds"
        );
        let mut h = TopologicalGraph::new(5.0, 15.0, None);
        let j = h.add_node([-3.0, 0.0, 2.0].into());
        let m = h.add_node([0.0, 0.0, 2.0].into());
        assert_eq!(
            h.try_mint_crumb([0.8, 0.0, 2.0], j, &grid, r2k2()),
            None,
            "1 m floor"
        );
        assert!(h.exempt_from_spacing(m, 3));
        assert_eq!(
            h.try_mint_crumb([0.5, 0.0, 2.0], j, &grid, r2k2()),
            None,
            "keep-out"
        );
        let c = h
            .try_mint_crumb([0.8, 0.0, 2.0], j, &grid, r2k2())
            .expect("the crumb mints beside the exempt node");
        assert!(h.is_crumb(c) && h.edges(c).iter().any(|e| e.to == j));
    }

    #[test]
    fn test_ban_free_route_tiers_never_enter_an_avoided_vertex() {
        let build = |marginal: bool| {
            let mut grid = observed_grid([100, 60, 20], [-10.0, -6.0, 0.0]);
            if marginal {
                let ov = grid.origin_voxel();
                grid.set_voxel(
                    (7 - ov[0]) as usize,
                    (18 - ov[1]) as usize,
                    (10 - ov[2]) as usize,
                    OCCUPIED,
                );
            }
            let mut g = TopologicalGraph::new(1.0, 3.5, None);
            let ids = [
                [0.1, 0.1, 2.1],
                [3.1, 0.1, 2.1],
                [6.1, 0.1, 2.1],
                [0.1, 3.1, 2.1],
                [3.1, 3.1, 2.1],
                [6.1, 3.1, 2.1],
            ]
            .map(|p| g.insert_node_if_needed(p, &grid).unwrap());
            g.observe_edges(&grid, r2k2(), None, true);
            (g, ids)
        };
        let (g, [a, b, c, d, f, e]) = build(true);
        assert!(
            !g.edges(a).iter().any(|x| x.to == c || x.to == f),
            "fixture: 3 m edges only"
        );
        assert!(
            g.edge_admissible(d, f) && !g.edge_preferred(d, f),
            "fixture: D–F marginal"
        );
        assert!(g.edge_preferred(a, d) && g.edge_preferred(f, e) && g.edge_preferred(e, c));
        assert_eq!(g.preferred_path(a, c), Some(vec![a, b, c]));
        assert_eq!(g.preferred_path(a, c), g.route_path(a, c));
        assert_eq!(
            g.preferred_path_avoiding(a, c, |_| false),
            g.route_path(a, c)
        );
        assert_eq!(g.preferred_path_avoiding(a, c, |v| v == b), None);
        assert_eq!(
            g.admissible_path_avoiding(a, c, |v| v == b),
            Some(vec![a, d, f, e, c])
        );
        assert_eq!(g.admissible_path_avoiding(a, c, |v| v == b || v == f), None);
        assert_eq!(g.preferred_path_avoiding(a, c, |v| v == b || v == f), None);
        let (g, [a, b, c, d, f, e]) = build(false);
        assert_eq!(
            g.preferred_path_avoiding(a, c, |v| v == b),
            Some(vec![a, d, f, e, c]),
            "the detour is preferred without the marginal cell"
        );
    }

    fn two_room_world() -> VoxelGrid {
        let mut g = observed_grid([100, 60, 20], [-10.0, -6.0, 0.0]);
        for iy in 0..60 {
            if (27..33).contains(&iy) {
                continue;
            }
            for iz in 0..20 {
                g.set_voxel(50, iy, iz, OCCUPIED);
            }
        }
        g
    }

    fn polyline(waypoints: &[[f32; 3]], step: f32) -> Vec<[f32; 3]> {
        let mut out = vec![waypoints[0]];
        for w in waypoints.windows(2) {
            let (a, b) = (w[0], w[1]);
            let n = (dist(a, b) / step).ceil().max(1.0) as usize;
            for i in 1..=n {
                let t = i as f32 / n as f32;
                out.push([0, 1, 2].map(|k| a[k] + t * (b[k] - a[k])));
            }
        }
        out
    }

    fn two_room_track() -> Vec<[f32; 3]> {
        polyline(
            &[
                [-6.0, -3.0, 2.0],
                [-1.5, 0.1, 2.0],
                [1.6, 0.1, 2.0],
                [2.6, 4.5, 2.0],
                [8.5, 4.5, 2.0],
            ],
            0.3,
        )
    }

    fn path_legs_fly(graph: &TopologicalGraph, grid: &VoxelGrid, path: &[NodeId]) -> bool {
        path.windows(2).all(|w| {
            let (a, b) = (graph.pos_of(w[0]), graph.pos_of(w[1]));
            grid.corridor_clear(a, b, r2k2()) && grid.corridor_clear(b, a, r2k2())
        })
    }

    #[test]
    fn test_crumbs_connect_two_rooms_through_a_1_2_m_doorway() {
        let grid = two_room_world();
        let track = two_room_track();
        let mut parent = TopologicalGraph::new(5.0, 15.0, Some((1.0, 3.5)));
        for &p in &track {
            parent.insert_node_if_needed(p, &grid);
        }
        let (p_first, p_last) = (0, parent.len() as NodeId - 1);
        assert!(
            parent.len() >= 3,
            "fixture: the track spans ≥ 3 node spacings"
        );
        assert_eq!(
            parent.shortest_path(p_first, p_last),
            None,
            "parent: the doorway leaves the graph disconnected"
        );

        let mut child = TopologicalGraph::new(5.0, 15.0, Some((1.0, 3.5)));
        let mut minted = Vec::new();
        for &p in &track {
            minted.extend(child.track_pose(p, &grid, r2k2()));
        }
        let first = minted.first().expect("a node minted").id;
        let last = minted
            .iter()
            .rev()
            .find(|m| !m.crumb)
            .expect("a 5 m node minted")
            .id;
        assert!(child.len() > parent.len(), "crumbs were minted");
        println!(
            "S3-1-G1: parent {} nodes, child {} nodes / {} crumbs",
            parent.len(),
            child.len(),
            child.crumb_count()
        );
        assert!(
            (1..=3).contains(&child.crumb_count()),
            "≤ 3 crumbs, got {}",
            child.crumb_count()
        );
        let path = child
            .shortest_path(first, last)
            .expect("child: the flown path's graph crosses the doorway");
        assert!(
            path_legs_fly(&child, &grid, &path),
            "every A* leg passes the pilot's rule both ways"
        );
        assert!(path.windows(2).any(|w| {
            let (a, b) = (child.pos_of(w[0]), child.pos_of(w[1]));
            (a[0] - 0.1) * (b[0] - 0.1) < 0.0
        }));
    }

    #[test]
    fn test_open_corridor_mints_exactly_the_5m_nodes_and_no_crumbs() {
        let mut grid = observed_grid([520, 20, 15], [-2.0, -2.0, 0.0]);
        for ix in 0..520 {
            for iz in 0..15 {
                grid.set_voxel(ix, 0, iz, OCCUPIED);
                grid.set_voxel(ix, 19, iz, OCCUPIED);
            }
            for iy in 0..20 {
                grid.set_voxel(ix, iy, 0, OCCUPIED);
                grid.set_voxel(ix, iy, 14, OCCUPIED);
            }
        }
        let mut seed: u64 = 0x0531_0C0D;
        let mut jitter = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.6
        };
        let track: Vec<[f32; 3]> = (0..=334)
            .map(|i| [i as f32 * 0.3, jitter(), 1.5 + jitter() * 0.5])
            .collect();
        let band = Some((1.0, 2.0));
        let mut parent = TopologicalGraph::new(5.0, 15.0, band);
        let mut child = TopologicalGraph::new(5.0, 15.0, band);
        for &p in &track {
            parent.insert_node_if_needed(p, &grid);
            child.track_pose(p, &grid, r2k2());
        }
        assert!(
            parent.len() >= 19,
            "fixture: ~20 spacings, got {}",
            parent.len()
        );
        assert_eq!(child.crumb_count(), 0, "no crumbs in open space");
        assert_eq!(child.len(), parent.len(), "exactly the 5 m rule's count");
        for id in 0..parent.len() as NodeId {
            assert_eq!(child.pos_of(id), parent.pos_of(id), "node {id}");
        }
        assert!(child.shortest_path(0, child.len() as NodeId - 1).is_some());
    }

    #[test]
    fn test_crumb_spacing_floor_band_and_free_invariants() {
        let band = (0.8_f32, 3.2_f32);
        let mut total_crumbs = 0;
        for world in 0..24_u64 {
            let mut seed = 0xC0FFEE ^ (world * 0x9E37_79B9);
            let mut u = move || {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (seed >> 33) as f32 / (1u64 << 31) as f32
            };
            let mut grid = observed_grid([100, 100, 20], [-10.0, -10.0, 0.0]);
            for _ in 0..6 {
                let (x0, y0) = ((u() * 90.0) as usize + 5, (u() * 90.0) as usize + 5);
                let (lx, ly) = if u() < 0.5 {
                    ((u() * 30.0) as usize + 1, 1)
                } else {
                    (2, (u() * 30.0) as usize + 1)
                };
                for ix in x0..(x0 + lx).min(100) {
                    for iy in y0..(y0 + ly).min(100) {
                        for iz in 0..20 {
                            grid.set_voxel(ix, iy, iz, OCCUPIED);
                        }
                    }
                }
            }
            for _ in 0..4 {
                let c = [
                    (u() * 90.0) as usize,
                    (u() * 90.0) as usize,
                    (u() * 16.0) as usize,
                ];
                for ix in c[0]..c[0] + 8 {
                    for iy in c[1]..c[1] + 8 {
                        for iz in c[2]..(c[2] + 4).min(20) {
                            if grid.get_voxel(ix, iy, iz) == FREE {
                                grid.set_voxel(ix, iy, iz, UNKNOWN);
                            }
                        }
                    }
                }
            }
            let mut graph = TopologicalGraph::new(5.0, 15.0, Some(band));
            let mut p = [0.0_f32, 0.0, 2.0];
            let mut heading = u() * std::f32::consts::TAU;
            for _ in 0..500 {
                heading += (u() - 0.5) * 1.2;
                let q = [
                    (p[0] + 0.3 * heading.cos()).clamp(-9.0, 9.0),
                    (p[1] + 0.3 * heading.sin()).clamp(-9.0, 9.0),
                    (p[2] + (u() - 0.5) * 0.4).clamp(0.3, 3.7),
                ];
                if grid
                    .world_to_grid(q[0], q[1], q[2])
                    .is_some_and(|(x, y, z)| grid.get_voxel(x, y, z) == OCCUPIED)
                {
                    heading += std::f32::consts::PI;
                    continue;
                }
                p = q;
                for m in graph.track_pose(p, &grid, r2k2()) {
                    if !m.crumb {
                        continue;
                    }
                    total_crumbs += 1;
                    let c = graph.pos_of(m.id);
                    assert!(
                        (band.0..=band.1).contains(&c[2]),
                        "world {world}: crumb out of band {c:?}"
                    );
                    let (ix, iy, iz) = grid.world_to_grid(c[0], c[1], c[2]).unwrap();
                    assert_eq!(
                        grid.get_voxel(ix, iy, iz),
                        FREE,
                        "world {world}: crumb not FREE"
                    );
                    let j = graph.pos_of(m.joined_to.unwrap());
                    assert!(
                        grid.corridor_clear_observed(c, j, r2k2())
                            && grid.corridor_clear_observed(j, c, r2k2()),
                        "world {world}: crumb edge not through observed FREE"
                    );
                    assert!(
                        graph.is_chain_edge(m.id, m.joined_to.unwrap()),
                        "the join is a chain edge"
                    );
                }
            }
            let ids: Vec<NodeId> = graph.node_ids().collect();
            for (i, &a) in ids.iter().enumerate() {
                for &b in &ids[i + 1..] {
                    assert!(
                        dist(graph.pos_of(a), graph.pos_of(b)) >= CRUMB_MIN_SPACING,
                        "world {world}: nodes {a} and {b} closer than the floor"
                    );
                }
            }
        }
        println!("S3-1-G3: {total_crumbs} crumbs over 24 worlds");
        assert!(
            total_crumbs >= 24,
            "non-vacuous: {total_crumbs} crumbs minted"
        );
    }

    #[test]
    fn test_return_leg_reattaches_instead_of_minting_duplicates() {
        let grid = two_room_world();
        let out = two_room_track();
        let mut graph = TopologicalGraph::new(5.0, 15.0, Some((1.0, 3.5)));
        for &p in &out {
            graph.track_pose(p, &grid, r2k2());
        }
        let (nodes, crumbs) = (graph.len(), graph.crumb_count());
        for &p in out.iter().rev() {
            graph.track_pose(p, &grid, r2k2());
        }
        println!("S3-1-G4: {nodes} nodes, {crumbs} crumbs outbound");
        assert!(crumbs >= 1, "fixture: the outbound leg minted crumbs");
        assert_eq!(
            graph.crumb_count(),
            crumbs,
            "no duplicate crumbs on the return"
        );
        assert_eq!(graph.len(), nodes);
        assert!(graph.shortest_path(0, nodes as NodeId - 1).is_some());
    }

    #[test]
    fn test_no_5m_edge_through_unobserved_space() {
        let mut grid = VoxelGrid::new(60, 20, 10, 0.2);
        let (a, b) = ([0.5_f32, 2.1, 1.1], [6.5_f32, 2.1, 1.1]);
        set_world(&mut grid, a, FREE);
        set_world(&mut grid, b, FREE);
        assert!(grid.line_of_sight(a, b), "the parent's rule joins them");
        let mut g = TopologicalGraph::new(5.0, 15.0, None);
        let na = g.insert_node_if_needed(a, &grid).unwrap();
        let nb = g.insert_node_if_needed(b, &grid).unwrap();
        assert!(
            g.edges(na).is_empty() && g.edges(nb).is_empty(),
            "UNKNOWN refuses the edge"
        );

        observe_leg(&mut grid, a, b);
        let mut g = TopologicalGraph::new(5.0, 15.0, None);
        let na = g.insert_node_if_needed(a, &grid).unwrap();
        let nb = g.insert_node_if_needed(b, &grid).unwrap();
        assert!(
            g.has_edge(na, nb) && g.has_edge(nb, na),
            "an observed leg is an edge"
        );

        set_world(&mut grid, [3.5, 2.1, 1.1], OCCUPIED);
        let mut g = TopologicalGraph::new(5.0, 15.0, None);
        let na = g.insert_node_if_needed(a, &grid).unwrap();
        g.insert_node_if_needed(b, &grid).unwrap();
        assert!(g.edges(na).is_empty(), "a wall on the leg refuses (S7)");
    }

    fn hysteresis_fixture() -> (TopologicalGraph, VoxelGrid, NodeId, NodeId, [f32; 3]) {
        let grid = observed_grid([60, 30, 10], [0.0, 0.0, 0.0]);
        let mut g = TopologicalGraph::new(3.0, 15.0, None);
        let a = g.track_pose([1.1, 3.1, 1.1], &grid, r2k2())[0].id;
        let b = g.track_pose([5.1, 3.1, 1.1], &grid, r2k2())[0].id;
        assert!(g.has_edge(a, b) && g.is_chain_edge(a, b), "a flown edge");
        (g, grid, a, b, [3.1, 3.5, 1.1])
    }

    fn s7_fixture() -> (TopologicalGraph, VoxelGrid, NodeId, NodeId, [f32; 3]) {
        let grid = observed_grid([60, 30, 10], [0.0, 0.0, 0.0]);
        let mut g = TopologicalGraph::new(3.0, 15.0, None);
        let a = g.insert_node_if_needed([1.1, 3.1, 1.1], &grid).unwrap();
        let b = g.insert_node_if_needed([5.1, 3.1, 1.1], &grid).unwrap();
        assert!(g.has_edge(a, b) && !g.is_chain_edge(a, b), "an S7 edge");
        (g, grid, a, b, [3.1, 3.5, 1.1])
    }

    fn set_evidenced(grid: &mut VoxelGrid, p: [f32; 3], solid: bool) {
        let (ix, iy, iz) = grid.world_to_grid(p[0], p[1], p[2]).unwrap();
        grid.set_voxel(ix, iy, iz, OCCUPIED);
        if solid {
            assert!(grid.set_evidence(ix, iy, iz, EVIDENCE_SOLID));
        }
    }

    #[test]
    fn test_edge_admissibility_hysteresis_n_consecutive_evidenced_grids() {
        let n = EDGE_SEVER_GRIDS;
        let (mut g, mut grid, a, b, shell) = hysteresis_fixture();
        set_evidenced(&mut grid, shell, false);
        assert!(!grid.corridor_clear(g.pos_of(a), g.pos_of(b), r2k2()));
        for _ in 0..3 * n {
            assert!(g.observe_edges(&grid, r2k2(), None, true).is_empty());
        }
        assert!(g.edge_admissible(a, b) && g.edge_blocked_run(a, b) == Some(0));

        let (mut g, mut grid, a, b, shell) = hysteresis_fixture();
        set_evidenced(&mut grid, shell, true);
        for k in 1..n {
            assert!(
                g.observe_edges(&grid, r2k2(), None, true).is_empty(),
                "grid {k}"
            );
            assert!(g.edge_admissible(a, b), "grid {k} < N: still admissible");
            assert_eq!(g.shortest_path(a, b), Some(vec![a, b]));
        }
        assert_eq!(
            g.observe_edges(&grid, r2k2(), None, true),
            vec![EdgeChange {
                a,
                b,
                severed: true,
                chain: true
            }]
        );
        assert!(!g.edge_admissible(a, b));
        assert_eq!(g.shortest_path(a, b), None, "A* drops a severed edge");
        assert_eq!(g.admissible_edges(a).count(), 0);
        assert!(g.edges(a).iter().any(|e| e.to == b), "severed ≠ deleted");
        assert!(
            g.observe_edges(&grid, r2k2(), None, true).is_empty(),
            "reported once"
        );
        set_world(&mut grid, shell, FREE);
        assert_eq!(
            g.observe_edges(&grid, r2k2(), None, true),
            vec![EdgeChange {
                a,
                b,
                severed: false,
                chain: true
            }]
        );
        assert!(g.edge_admissible(a, b));
        assert_eq!(g.shortest_path(a, b), Some(vec![a, b]));

        let (mut g, mut grid, a, b, shell) = hysteresis_fixture();
        for _round in 0..4 {
            set_evidenced(&mut grid, shell, true);
            for _ in 1..n {
                assert!(g.observe_edges(&grid, r2k2(), None, true).is_empty());
            }
            set_world(&mut grid, shell, FREE);
            assert!(g.observe_edges(&grid, r2k2(), None, true).is_empty());
        }
        assert!(g.edge_admissible(a, b));
    }

    #[test]
    fn test_edge_admissibility_reads_both_directions() {
        let (mut g, mut grid, a, b, _) = hysteresis_fixture();
        let (pa, pb) = (g.pos_of(a), g.pos_of(b));
        set_evidenced(&mut grid, [pa[0], pa[1] + 0.4, pa[2]], true);
        assert!(
            grid.corridor_clear_evidenced(pa, pb, r2k2()),
            "A → B: exempt"
        );
        assert!(
            !grid.corridor_clear_evidenced(pb, pa, r2k2()),
            "B → A: anchored"
        );
        for _ in 1..EDGE_SEVER_GRIDS {
            assert!(g.observe_edges(&grid, r2k2(), None, true).is_empty());
        }
        assert_eq!(
            g.observe_edges(&grid, r2k2(), None, true),
            vec![EdgeChange {
                a,
                b,
                severed: true,
                chain: true
            }]
        );

        let (mut g, mut grid, a, b, _) = s7_fixture();
        let (pa, pb) = (g.pos_of(a), g.pos_of(b));
        set_evidenced(&mut grid, [pa[0], pa[1] + 0.4, pa[2]], false);
        assert!(grid.corridor_clear(pa, pb, r2k2()), "A → B: exempt");
        assert!(!grid.corridor_clear(pb, pa, r2k2()), "B → A: anchored");
        assert_eq!(
            g.observe_edges(&grid, r2k2(), None, true),
            vec![EdgeChange {
                a,
                b,
                severed: true,
                chain: false
            }]
        );
        assert!(!g.edge_admissible(a, b));
    }

    #[test]
    fn test_unflown_s7_edge_is_admissible_only_while_the_pilot_rule_clears_it() {
        let (mut g, mut grid, a, b, shell) = s7_fixture();
        assert!(g.edge_admissible(a, b), "fresh: admissible until walked");
        assert!(g.observe_edges(&grid, r2k2(), None, true).is_empty());
        assert!(g.edge_admissible(a, b), "clear grid: admissible");
        set_evidenced(&mut grid, shell, false);
        assert!(!grid.corridor_clear(g.pos_of(a), g.pos_of(b), r2k2()));
        assert_eq!(
            g.observe_edges(&grid, r2k2(), None, true),
            vec![EdgeChange {
                a,
                b,
                severed: true,
                chain: false
            }],
            "blocked on the first grid"
        );
        assert!(!g.edge_admissible(a, b));
        assert_eq!(g.shortest_path(a, b), None, "A* drops it at once");
        assert_eq!(g.admissible_edges(a).count(), 0);
        assert!(g.has_edge(a, b), "blocked ≠ deleted");
        for _ in 0..2 * EDGE_SEVER_GRIDS {
            assert!(
                g.observe_edges(&grid, r2k2(), None, true).is_empty(),
                "reported once"
            );
            assert!(!g.edge_admissible(a, b));
        }
        set_world(&mut grid, shell, FREE);
        assert_eq!(
            g.observe_edges(&grid, r2k2(), None, true),
            vec![EdgeChange {
                a,
                b,
                severed: false,
                chain: false
            }]
        );
        assert_eq!(g.shortest_path(a, b), Some(vec![a, b]));

        let (mut f, mut fgrid, fa, fb, fshell) = hysteresis_fixture();
        set_evidenced(&mut fgrid, fshell, false);
        for _ in 0..2 * EDGE_SEVER_GRIDS {
            assert!(f.observe_edges(&fgrid, r2k2(), None, true).is_empty());
        }
        assert_eq!(f.shortest_path(fa, fb), Some(vec![fa, fb]));
    }

    #[test]
    fn test_an_unadmitted_pose_moves_nothing() {
        for glitch_state in [UNKNOWN, OCCUPIED] {
            let mut grid = observed_grid([60, 30, 10], [0.0, 0.0, 0.0]);
            let mut g = TopologicalGraph::new(5.0, 15.0, None);
            for p in polyline(&[[1.0, 3.0, 1.0], [3.1, 3.0, 1.0]], 0.3) {
                g.track_pose(p, &grid, r2k2());
            }
            let before = g.attach;
            assert_eq!((g.len(), g.crumb_count()), (1, 0));
            let glitch = [4.3_f32, 4.5, 1.0];
            set_world(&mut grid, glitch, glitch_state);
            assert!(g.track_pose(glitch, &grid, r2k2()).is_empty());
            assert_eq!(g.attach, before, "{glitch_state}: attachment unchanged");
            assert_eq!((g.len(), g.crumb_count()), (1, 0));
            assert!(g.track_pose([4.3, 4.5, f32::NAN], &grid, r2k2()).is_empty());
            assert_eq!(g.attach, before);
        }
    }

    #[test]
    fn test_a_new_5m_node_becomes_the_attachment() {
        let mut grid = observed_grid([100, 60, 10], [0.0, 0.0, 0.0]);
        for ix in 0..55 {
            for iy in 33..60 {
                for iz in 0..10 {
                    grid.set_voxel(ix, iy, iz, OCCUPIED);
                }
            }
        }
        let mut g = TopologicalGraph::new(5.0, 15.0, None);
        let mut five_m = Vec::new();
        let mut first_crumb = None;
        for p in polyline(&[[1.0, 5.0, 1.0], [12.0, 5.0, 1.0], [12.0, 11.0, 1.0]], 0.3) {
            for m in g.track_pose(p, &grid, r2k2()) {
                if m.crumb {
                    first_crumb.get_or_insert(m);
                } else if first_crumb.is_none() {
                    five_m.push(m.id);
                }
            }
        }
        assert!(five_m.len() >= 3, "fixture: two 5 m nodes after the first");
        let c = first_crumb.expect("the corner mints a crumb");
        assert_eq!(
            c.joined_to,
            five_m.last().copied(),
            "the crumb joins the newest 5 m node"
        );
        assert!(dist(g.pos_of(c.id), g.pos_of(c.joined_to.unwrap())) < 3.0);
    }

    #[test]
    fn test_a_5m_edge_is_flown_only_from_a_pose_the_attachment_is_visible_from() {
        let (pa, pb) = ([1.1_f32, 3.1, 1.1], [7.1_f32, 3.1, 1.1]);
        for wall in [false, true] {
            let mut grid = observed_grid([60, 30, 10], [0.0, 0.0, 0.0]);
            if wall {
                set_world(&mut grid, [4.1, 3.5, 1.1], OCCUPIED);
            }
            let mut g = TopologicalGraph::new(5.0, 15.0, None);
            let a = g.track_pose(pa, &grid, r2k2())[0].id;
            let minted = g.track_pose(pb, &grid, r2k2());
            assert_eq!(minted.len(), 1, "one 5 m node, no crumb");
            let b = minted[0].id;
            assert!(
                g.has_edge(a, b),
                "the S7 edge exists (core clear, observed)"
            );
            assert_eq!(
                TopologicalGraph::leg_verified(&grid, pb, pa, r2k2()),
                !wall,
                "fixture: A visible from B iff no wall"
            );
            assert_eq!(g.is_chain_edge(a, b), !wall, "wall = {wall}");
            g.observe_edges(&grid, r2k2(), None, true);
            assert_eq!(g.edge_admissible(a, b), !wall);
            assert_eq!(g.shortest_path(a, b).is_some(), !wall);
        }
    }

    #[test]
    fn test_a_new_edge_is_walked_at_its_first_observation() {
        let mut grid = observed_grid([60, 30, 10], [0.0, 0.0, 0.0]);
        for ix in 0..60 {
            grid.set_voxel(ix, 17, 5, OCCUPIED);
            assert!(grid.set_evidence(ix, 17, 5, EVIDENCE_SOLID));
        }
        let mut g = TopologicalGraph::new(5.0, 15.0, None);
        let a = g.insert_node_if_needed([1.1, 3.1, 1.1], &grid).unwrap();
        let b = g.insert_node_if_needed([7.1, 3.1, 1.1], &grid).unwrap();
        assert!(g.has_edge(a, b) && !g.is_chain_edge(a, b), "an S7 edge");
        g.observe_edges(&grid, r2k2(), None, false);
        assert_eq!(
            g.edge_blocked_run(a, b),
            Some(1),
            "walked at its first observation"
        );
        assert!(!g.edge_admissible(a, b), "an unflown edge the rule blocks");
        g.observe_edges(&grid, r2k2(), None, false);
        assert_eq!(g.edge_blocked_run(a, b), Some(2), "then carried");
    }

    #[test]
    fn test_observe_edges_dirty_gate_equals_full_rewalk() {
        let mut grid = observed_grid([100, 100, 20], [-10.0, -10.0, 0.0]);
        grid.enable_world_memory();
        let nodes = [
            [-6.1_f32, -6.1, 2.1],
            [-0.1, -6.1, 2.1],
            [5.9, -6.1, 2.1],
            [-6.1, 0.1, 2.1],
            [-0.1, 0.1, 2.1],
            [5.9, 0.1, 2.1],
            [-0.1, 6.1, 2.1],
        ];
        let mut gated = TopologicalGraph::new(5.0, 15.0, None);
        let mut full = TopologicalGraph::new(5.0, 15.0, None);
        for p in nodes {
            gated.insert_node_if_needed(p, &grid).unwrap();
            full.insert_node_if_needed(p, &grid).unwrap();
        }
        let mut keys: Vec<(NodeId, NodeId)> = full.edge_watch.keys().copied().collect();
        keys.sort_unstable();
        assert!(keys.len() >= 10, "fixture: a meshed graph");
        for &(a, b) in keys.iter().step_by(2) {
            gated.mark_flown(a, b);
            full.mark_flown(a, b);
        }
        let mut seed: u64 = 0x0531_D127;
        let mut u = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as f32 / (1u64 << 31) as f32
        };
        let (mut max_flown_run, mut severed, mut blocked) = (0, 0, 0);
        let mut marginal = 0;
        for step in 0..300 {
            let recenter = step == 200;
            let dirty = if recenter {
                grid.recenter(1.0, 1.0, 2.0);
                None
            } else {
                let origin = [(u() - 0.5) * 16.0, (u() - 0.5) * 16.0, 1.0 + u() * 2.0];
                let c = [(u() - 0.5) * 14.0, (u() - 0.5) * 14.0, 1.2 + u() * 1.8];
                let mut cloud = Vec::new();
                for _ in 0..6 {
                    cloud.extend_from_slice(&[
                        c[0] + u() * 0.4,
                        c[1] + u() * 0.4,
                        c[2] + u() * 0.4,
                    ]);
                }
                grid.insert_cloud(&cloud, &origin)
            };
            let cg = gated.observe_edges(&grid, r2k2(), dirty, recenter);
            let cf = full.observe_edges(&grid, r2k2(), None, true);
            assert_eq!(cg, cf, "step {step}: the same transitions");
            for &(a, b) in &keys {
                let (rg, rf) = (gated.edge_blocked_run(a, b), full.edge_blocked_run(a, b));
                assert_eq!(rg, rf, "step {step}: edge {a}-{b}");
                assert_eq!(gated.edge_admissible(a, b), full.edge_admissible(a, b));
                assert_eq!(
                    gated.edge_preferred(a, b),
                    full.edge_preferred(a, b),
                    "step {step}: edge {a}-{b} preference"
                );
                if full.edge_admissible(a, b) && !full.edge_preferred(a, b) {
                    marginal += 1;
                }
                if full.is_chain_edge(a, b) {
                    max_flown_run = max_flown_run.max(rf.unwrap());
                }
            }
            severed += cf.iter().filter(|c| c.severed && c.chain).count();
            blocked += cf.iter().filter(|c| c.severed && !c.chain).count();
        }
        println!("S3-1-G7: max flown run {max_flown_run}, flown severed {severed}, unflown blocked {blocked}; S3-2 marginal edge x step {marginal}");
        assert!(
            max_flown_run >= EDGE_SEVER_GRIDS && severed >= 1 && blocked >= 1 && marginal >= 1,
            "non-vacuous: max flown run {max_flown_run}, severed {severed}, blocked {blocked}, \
             marginal {marginal}"
        );
    }

    fn corner_world() -> VoxelGrid {
        let mut g = observed_grid([60, 40, 10], [0.0, 0.0, 0.0]);
        for iy in 10..40 {
            for iz in 0..10 {
                g.set_voxel(30, iy, iz, OCCUPIED);
            }
        }
        g
    }

    fn corner_approach() -> Vec<[f32; 3]> {
        polyline(&[[1.1, 1.1, 1.1], [8.0, 1.1, 1.1]], 0.3)
    }

    const CORNER_STEP: [f32; 3] = [8.0, 5.0, 1.1];

    fn join_clears_margin(g: &TopologicalGraph, grid: &VoxelGrid, a: NodeId, b: NodeId) -> bool {
        let m = g.margin_policy(r2k2());
        TopologicalGraph::leg_verified(grid, g.pos_of(a), g.pos_of(b), m)
    }

    #[test]
    fn test_hard_loss_crumb_sits_at_the_last_margin_clear_pose() {
        let grid = corner_world();
        let track = corner_approach();
        let mut g = TopologicalGraph::new(20.0, 30.0, None);
        for &p in &track {
            assert!(g.track_pose(p, &grid, r2k2()).iter().all(|m| !m.crumb));
        }
        let a = 0;
        assert!(!TopologicalGraph::leg_verified(
            &grid,
            CORNER_STEP,
            g.pos_of(a),
            r2k2()
        ));
        let minted = g.track_pose(CORNER_STEP, &grid, r2k2());
        let c = minted
            .iter()
            .find(|m| m.crumb)
            .expect("the corner mints a crumb");
        assert_eq!(g.wait_cycles(), 0, "a mint is not a wait");
        assert_eq!(
            g.pos_of(c.id),
            *track.last().unwrap(),
            "at the last clear pose"
        );
        assert_eq!(c.joined_to, Some(a));
        assert!(
            join_clears_margin(&g, &grid, c.id, a),
            "the join clears R + 1"
        );

        let mut grid = corner_world();
        let x = [4.1_f32, 1.7, 1.1];
        let (p_i, p_j) = (track[track.len() - 2], track[track.len() - 1]);
        let mut g = TopologicalGraph::new(20.0, 30.0, None);
        for &p in &track[..track.len() - 1] {
            g.track_pose(p, &grid, r2k2());
        }
        set_world(&mut grid, x, OCCUPIED);
        let m = g.margin_policy(r2k2());
        assert!(
            TopologicalGraph::leg_verified(&grid, p_j, g.pos_of(a), r2k2())
                && !TopologicalGraph::leg_verified(&grid, p_j, g.pos_of(a), m)
                && !TopologicalGraph::leg_verified(&grid, p_i, g.pos_of(a), m),
            "fixture: X costs p_j and p_i the margin only"
        );
        assert!(
            g.track_pose(p_j, &grid, r2k2()).is_empty(),
            "soft loss: p_i's margin join is blocked on this grid — no crumb"
        );
        set_world(&mut grid, x, FREE);
        let minted = g.track_pose(CORNER_STEP, &grid, r2k2());
        let c = minted
            .iter()
            .find(|m| m.crumb)
            .expect("the hard loss mints");
        assert_eq!(g.pos_of(c.id), p_i, "the last MARGIN-clear pose, not p_j");
        assert!(
            join_clears_margin(&g, &grid, c.id, a),
            "the join clears R + 1"
        );
        assert_eq!(g.crumb_count(), 1);
    }

    #[test]
    fn test_no_crumb_on_a_last_pose_that_stopped_being_observed_free() {
        let track = corner_approach();
        let last = *track.last().unwrap();
        for variant in ["occupied", "out-of-window"] {
            let mut grid = corner_world();
            let mut g = TopologicalGraph::new(20.0, 30.0, None);
            for &p in &track {
                g.track_pose(p, &grid, r2k2());
            }
            let before = g.attach;
            assert_eq!(
                before.map(|a| (a.last_visible, a.last_clear)),
                Some((last, last))
            );
            let grid = if variant == "occupied" {
                set_world(&mut grid, last, OCCUPIED);
                grid
            } else {
                let mut w = observed_grid([60, 40, 10], [0.0, 2.0, 0.0]);
                for iy in 0..40 {
                    for iz in 0..10 {
                        w.set_voxel(30, iy, iz, OCCUPIED);
                    }
                }
                assert!(w.world_to_grid(last[0], last[1], last[2]).is_none());
                w
            };
            assert_eq!(g.wait_cycles(), 0);
            for step in 0..4 {
                let pos = [CORNER_STEP[0], CORNER_STEP[1] + 0.3 * step as f32, 1.1];
                for m in g.track_pose(pos, &grid, r2k2()) {
                    let c = g.pos_of(m.id);
                    assert_ne!(c, last, "{variant}: crumb on the stale pose");
                    let (ix, iy, iz) = grid.world_to_grid(c[0], c[1], c[2]).expect("in window");
                    assert_eq!(
                        grid.get_voxel(ix, iy, iz),
                        FREE,
                        "{variant}: crumb not FREE"
                    );
                }
                assert_eq!(
                    g.wait_cycles(),
                    step + 1,
                    "{variant}: the wait streak counts"
                );
            }
            assert_eq!(g.crumb_count(), 0, "{variant}: the flown path waits");
            assert_eq!(g.attach, before, "{variant}: attachment unchanged");
            g.track_pose([4.3, 7.0, f32::NAN], &grid, r2k2());
            assert_eq!(g.wait_cycles(), 4, "{variant}");
        }
        let grid = corner_world();
        let mut g = TopologicalGraph::new(20.0, 30.0, None);
        let mut occ = corner_world();
        for &p in &track {
            g.track_pose(p, &grid, r2k2());
        }
        set_world(&mut occ, last, OCCUPIED);
        g.track_pose(CORNER_STEP, &occ, r2k2());
        assert_eq!(g.wait_cycles(), 1);
        g.track_pose(track[track.len() - 3], &occ, r2k2());
        assert_eq!(g.wait_cycles(), 0, "visible again: the wait ends");
        assert_eq!(g.crumb_count(), 0);
    }

    #[test]
    fn test_observe_edges_dirty_gate_covers_the_margin_shell() {
        let mut grid = observed_grid([40, 20, 10], [0.0, 0.0, 0.0]);
        let (pa, pb) = ([1.1_f32, 2.1, 1.1], [4.0_f32, 2.1, 1.1]);
        let mut gated = TopologicalGraph::new(1.0, 15.0, None);
        let mut full = TopologicalGraph::new(1.0, 15.0, None);
        let (a, b) = (
            gated.insert_node_if_needed(pa, &grid).unwrap(),
            gated.insert_node_if_needed(pb, &grid).unwrap(),
        );
        full.insert_node_if_needed(pa, &grid).unwrap();
        full.insert_node_if_needed(pb, &grid).unwrap();
        gated.observe_edges(&grid, r2k2(), None, true);
        full.observe_edges(&grid, r2k2(), None, true);
        assert!(gated.edge_preferred(a, b) && full.edge_preferred(a, b));
        let c = [23_i32, 10, 5];
        grid.set_voxel(c[0] as usize, c[1] as usize, c[2] as usize, OCCUPIED);
        let margin = CorridorPolicy::dilated(2 + CRUMB_MARGIN_CELLS, 2.0);
        assert!(
            grid.corridor_clear(pb, pa, r2k2()) && grid.corridor_clear(pa, pb, r2k2()),
            "fixture: the pilot's R never reads the cell"
        );
        assert!(
            !grid.corridor_clear(pa, pb, margin),
            "fixture: the margin shell reads it (A → B, B anchored)"
        );
        gated.observe_edges(&grid, r2k2(), Some((c, c)), false);
        full.observe_edges(&grid, r2k2(), None, true);
        assert!(full.edge_admissible(a, b) && !full.edge_preferred(a, b));
        assert_eq!(
            gated.edge_preferred(a, b),
            full.edge_preferred(a, b),
            "the gated walk must see the margin-shell change"
        );
    }

    #[test]
    fn test_route_path_prefers_margin_clear_edges_and_falls_back_to_marginal() {
        let mut grid = observed_grid([45, 20, 10], [0.0, 0.0, 0.0]);
        for ix in 10..=25 {
            for iz in 0..10 {
                grid.set_voxel(ix, 13, iz, OCCUPIED);
            }
        }
        let mut g = TopologicalGraph::new(1.0, 15.0, None);
        let (ps, pm, pt) = (
            [1.1_f32, 2.1, 1.1],
            [4.1_f32, 0.5, 1.1],
            [7.1_f32, 2.1, 1.1],
        );
        let s = g.insert_node_if_needed(ps, &grid).unwrap();
        let m = g.insert_node_if_needed(pm, &grid).unwrap();
        let t = g.insert_node_if_needed(pt, &grid).unwrap();
        assert!(g.has_edge(s, t) && g.has_edge(s, m) && g.has_edge(m, t));
        g.observe_edges(&grid, r2k2(), None, true);
        let margin = CorridorPolicy::dilated(3, 2.0);
        assert!(grid.corridor_clear(ps, pt, r2k2()) && grid.corridor_clear(pt, ps, r2k2()));
        assert!(
            !grid.corridor_clear(ps, pt, margin),
            "fixture: S–T is clear only at the pilot's R"
        );
        assert!(
            g.edge_admissible(s, t) && !g.edge_preferred(s, t),
            "S–T marginal"
        );
        assert!(
            g.edge_preferred(s, m) && g.edge_preferred(m, t),
            "the detour preferred"
        );
        let cost = |g: &TopologicalGraph, p: &[NodeId]| -> f32 {
            p.windows(2)
                .map(|w| g.edges(w[0]).iter().find(|e| e.to == w[1]).unwrap().cost)
                .sum()
        };
        assert_eq!(g.shortest_path(s, t), Some(vec![s, t]));
        let r = g.route_path(s, t).unwrap();
        assert_eq!(r, vec![s, m, t], "the marginal edge is not flown");
        assert_eq!(g.preferred_path(s, t), Some(r.clone()));
        assert!((cost(&g, &r) - (dist(ps, pm) + dist(pm, pt))).abs() < 1e-4);
        let mid = [(pm[0] + pt[0]) / 2.0, (pm[1] + pt[1]) / 2.0 - 0.4, 1.1];
        let (ix, iy, iz) = grid.world_to_grid(mid[0], mid[1], mid[2]).unwrap();
        grid.set_voxel(ix, iy, iz, OCCUPIED);
        g.observe_edges(&grid, r2k2(), None, true);
        assert!(!g.edge_admissible(m, t), "fixture: the detour is refused");
        assert!(g.edge_admissible(s, t));
        assert_eq!(g.preferred_path(s, t), None);
        assert_eq!(
            g.route_path(s, t),
            Some(vec![s, t]),
            "the only way: the marginal edge is flown"
        );
        grid.set_voxel(ix, iy, iz, FREE);
        g.mark_flown(s, t);
        g.observe_edges(&grid, r2k2(), None, true);
        assert!(g.edge_preferred(m, t) && g.edge_preferred(s, t));
        assert_eq!(g.route_path(s, t), Some(vec![s, t]));
        assert!((cost(&g, &[s, t]) - dist(ps, pt)).abs() < 1e-4);
    }

    #[test]
    fn test_every_edge_cost_is_the_euclidean_distance() {
        let (mut joins, mut flown5, mut s7) = (0, 0, 0);
        for world in 0..24_u64 {
            let mut seed = 0xC0FFEE ^ (world * 0x9E37_79B9);
            let mut u = move || {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (seed >> 33) as f32 / (1u64 << 31) as f32
            };
            let mut grid = observed_grid([100, 100, 20], [-10.0, -10.0, 0.0]);
            for _ in 0..6 {
                let (x0, y0) = ((u() * 90.0) as usize + 5, (u() * 90.0) as usize + 5);
                let (lx, ly) = if u() < 0.5 {
                    ((u() * 30.0) as usize + 1, 1)
                } else {
                    (2, (u() * 30.0) as usize + 1)
                };
                for ix in x0..(x0 + lx).min(100) {
                    for iy in y0..(y0 + ly).min(100) {
                        for iz in 0..20 {
                            grid.set_voxel(ix, iy, iz, OCCUPIED);
                        }
                    }
                }
            }
            let mut graph = TopologicalGraph::new(5.0, 15.0, Some((0.8, 3.2)));
            let mut p = [0.0_f32, 0.0, 2.0];
            let mut heading = u() * std::f32::consts::TAU;
            for _ in 0..500 {
                heading += (u() - 0.5) * 1.2;
                let q = [
                    (p[0] + 0.3 * heading.cos()).clamp(-9.0, 9.0),
                    (p[1] + 0.3 * heading.sin()).clamp(-9.0, 9.0),
                    (p[2] + (u() - 0.5) * 0.4).clamp(0.3, 3.7),
                ];
                if grid
                    .world_to_grid(q[0], q[1], q[2])
                    .is_some_and(|(x, y, z)| grid.get_voxel(x, y, z) == OCCUPIED)
                {
                    heading += std::f32::consts::PI;
                    continue;
                }
                p = q;
                graph.track_pose(p, &grid, r2k2());
            }
            for a in graph.node_ids() {
                for e in graph.edges(a) {
                    let d = dist(graph.pos_of(a), graph.pos_of(e.to));
                    assert!(
                        (e.cost - d).abs() <= 1e-5 * d.max(1.0),
                        "world {world}: edge {a}-{} cost {} != |a − b| {d}",
                        e.to,
                        e.cost
                    );
                    if a < e.to {
                        match (
                            graph.is_chain_edge(a, e.to),
                            graph.is_crumb(a) || graph.is_crumb(e.to),
                        ) {
                            (true, true) => joins += 1,
                            (true, false) => flown5 += 1,
                            (false, _) => s7 += 1,
                        }
                    }
                }
            }
        }
        println!("S3-1-G14: {joins} crumb joins, {flown5} flown 5 m edges, {s7} unflown S7 edges");
        assert!(joins >= 1 && flown5 >= 1 && s7 >= 1, "non-vacuous");
    }
}

#[cfg(test)]
mod s31_h1_tests {
    use super::*;
    use crate::h1_fixtures::{load, EvidencePolicy, Fixture, FixtureCycle, FixtureGrid, H1_BAND};

    fn r2k2() -> CorridorPolicy {
        CorridorPolicy::dilated(2, 2.0)
    }

    const WALL_X_WORLD: f32 = -5.1;
    const WALL_WEST_FACE_WORLD: f32 = -5.2;
    const MOUTH_Y_WORLD: (f32, f32) = (2.0, 5.0);

    struct Geometry {
        wall_x: f32,
        west_face: f32,
        mouth_y: (f32, f32),
    }

    fn geometry(fx: &Fixture) -> Geometry {
        let (ox, oy) = (fx.world_offset[0] as f32, fx.world_offset[1] as f32);
        Geometry {
            wall_x: WALL_X_WORLD - ox,
            west_face: WALL_WEST_FACE_WORLD - ox,
            mouth_y: (MOUTH_Y_WORLD.0 - oy, MOUTH_Y_WORLD.1 - oy),
        }
    }

    impl Geometry {
        fn is_west(&self, p: [f32; 3]) -> bool {
            p[0] < self.west_face
        }
        fn in_doorway(&self, p: [f32; 3]) -> bool {
            (p[0] - self.wall_x).abs() <= 1.2 && (self.mouth_y.0..=self.mouth_y.1).contains(&p[1])
        }
    }

    struct Step<'a> {
        grid: &'a FixtureGrid,
        vg: &'a VoxelGrid,
        graph: &'a TopologicalGraph,
        changes: Vec<EdgeChange>,
    }

    fn replay(evidence: EvidencePolicy, margin: u32, check: impl FnMut(Step)) -> TopologicalGraph {
        let (track, seq) = (load("r2_n0_track"), load("r2_hub_west_seq"));
        assert!(track.cycles.iter().all(|c| c
            .pub_rel
            .is_some_and(|p| seq.grids.iter().any(|g| g.t_rel > p))));
        replay_on(&track, &seq, evidence, margin, check)
    }

    fn replay_on(
        track: &Fixture,
        seq: &Fixture,
        evidence: EvidencePolicy,
        margin: u32,
        mut check: impl FnMut(Step),
    ) -> TopologicalGraph {
        let mut by_grid: Vec<Vec<&FixtureCycle>> = vec![Vec::new(); seq.grids.len()];
        for c in &track.cycles {
            let Some(published) = c.pub_rel else {
                continue;
            };
            if let Some(k) = seq.grids.iter().position(|g| g.t_rel > published) {
                by_grid[k].push(c);
            }
        }
        let mut graph = TopologicalGraph::new(5.0, 15.0, Some(H1_BAND));
        graph.set_crumb_margin(margin);
        seq.for_each_voxel_grid(evidence, |k, g, vg| {
            for c in &by_grid[k] {
                graph.track_pose(c.pos, vg, r2k2());
            }
            let changes = graph.observe_edges(vg, r2k2(), None, true);
            check(Step {
                grid: g,
                vg,
                graph: &graph,
                changes,
            });
        });
        graph
    }

    fn reach(
        graph: &TopologicalGraph,
        from: NodeId,
        keep: impl Fn(NodeId, NodeId) -> bool,
    ) -> HashSet<NodeId> {
        let mut seen = HashSet::from([from]);
        let mut queue = vec![from];
        while let Some(u) = queue.pop() {
            for e in graph.edges(u) {
                if keep(u, e.to) && seen.insert(e.to) {
                    queue.push(e.to);
                }
            }
        }
        seen
    }

    fn west_nodes(graph: &TopologicalGraph, geo: &Geometry) -> Vec<NodeId> {
        let mut w: Vec<NodeId> = graph
            .node_ids()
            .filter(|&id| geo.is_west(graph.pos_of(id)))
            .collect();
        w.sort_unstable();
        w
    }

    #[test]
    fn test_h1_crumbs_join_hub_to_west_through_the_doorway() {
        let track = load("r2_n0_track");
        let geo = geometry(&track);
        let gr = track.graph.as_ref().unwrap();
        let mut parent_reach = HashSet::from([0]);
        loop {
            let before = parent_reach.len();
            for &(a, b) in &gr.edges {
                if parent_reach.contains(&a) || parent_reach.contains(&b) {
                    parent_reach.insert(a);
                    parent_reach.insert(b);
                }
            }
            if parent_reach.len() == before {
                break;
            }
        }
        let parent_west: Vec<NodeId> = gr
            .nodes
            .iter()
            .filter(|n| geo.is_west(n.pos))
            .map(|n| n.id)
            .collect();
        assert_eq!(
            parent_west,
            vec![1, 2, 3, 4],
            "parent: n1..n4 are the WEST nodes"
        );
        assert_eq!(
            parent_reach,
            HashSet::from([0]),
            "parent: n0 reaches nothing"
        );

        let (mut formed, mut grids_checked, mut paths_checked, mut legs_checked) = (None, 0, 0, 0);
        let graph = replay(EvidencePolicy::AllSolid, CRUMB_MARGIN_CELLS, |st| {
            let west = west_nodes(st.graph, &geo);
            if west.is_empty() || st.grid.t_rel > 300.0 {
                return;
            }
            formed.get_or_insert(st.grid.t_rel);
            grids_checked += 1;
            for &w in &west {
                for (from, to) in [(0, w), (w, 0)] {
                    let path = st.graph.shortest_path(from, to).unwrap_or_else(|| {
                        panic!("t+{:.1}: A* finds no path {from} → {to}", st.grid.t_rel)
                    });
                    assert!(
                        path.iter().any(|&id| geo.in_doorway(st.graph.pos_of(id))),
                        "t+{:.1}: A* path {from} → {to} skips the doorway: {path:?}",
                        st.grid.t_rel
                    );
                    for leg in path.windows(2) {
                        let (pa, pb) = (st.graph.pos_of(leg[0]), st.graph.pos_of(leg[1]));
                        assert!(
                            st.vg.corridor_clear(pa, pb, r2k2()),
                            "t+{:.1}: A* leg {} → {} of {path:?} fails the pilot's rule",
                            st.grid.t_rel,
                            leg[0],
                            leg[1]
                        );
                        legs_checked += 1;
                    }
                    paths_checked += 1;
                }
            }
        });
        let formed = formed.expect("a WEST node was minted");
        println!(
            "S3-1-H1: link formed t+{formed:.1}; {grids_checked} grids; {paths_checked} A* paths through the doorway, {legs_checked} legs pilot-clear; {} nodes ({} crumbs)",
            graph.len(),
            graph.crumb_count()
        );
        assert!(
            formed < 60.0,
            "the link forms at the first crossing (t+53..54)"
        );
        assert!(
            grids_checked >= 690,
            "every grid from the crossing to t+300"
        );
        let doorway: Vec<NodeId> = graph
            .node_ids()
            .filter(|&id| geo.in_doorway(graph.pos_of(id)))
            .collect();
        assert!(
            !doorway.is_empty() && doorway.iter().all(|&id| graph.is_crumb(id)),
            "doorway nodes are crumbs"
        );
    }

    fn s1_proof_run(evidence: EvidencePolicy) -> (usize, usize, usize, u32) {
        let geo = geometry(&load("r2_n0_track"));
        let (mut grids, mut severed, mut blocked, mut chain_max_run) = (0, 0, 0, 0);
        replay(evidence, CRUMB_MARGIN_CELLS, |st| {
            severed += st.changes.iter().filter(|c| c.severed && c.chain).count();
            blocked += st.changes.iter().filter(|c| c.severed && !c.chain).count();
            let west = west_nodes(st.graph, &geo);
            if west.is_empty() || st.grid.t_rel > 300.0 {
                return;
            }
            grids += 1;
            let admissible = reach(st.graph, 0, |a, b| st.graph.edge_admissible(a, b));
            for &w in &west {
                assert!(
                    admissible.contains(&w),
                    "{evidence:?} t+{:.1}: HUB↔WEST link severed (WEST node {w})",
                    st.grid.t_rel
                );
            }
            for watch in st.graph.edge_watch.values() {
                if watch.chain {
                    chain_max_run = chain_max_run.max(watch.run);
                }
            }
        });
        println!("S3-1-H2 {evidence:?}: {grids} grids, {severed} flown severs, {blocked} unflown blocks, flown-edge max evidenced run {chain_max_run}");
        (grids, severed, blocked, chain_max_run)
    }

    #[test]
    fn test_h1_hub_west_link_holds_on_every_grid_conservative_evidence() {
        let (grids, severed, blocked, chain_max_run) = s1_proof_run(EvidencePolicy::AllSolid);
        assert!(grids >= 690, "every grid from the crossing to t+300");
        assert!(blocked >= 1, "admissibility is live on this sequence");
        assert_eq!(severed, 0, "no flown edge is ever severed");
        assert_eq!(chain_max_run, 0, "no flown edge is ever evidenced-blocked");
    }

    #[test]
    fn test_h1_hub_west_link_holds_under_the_proxy_and_none_is_vacuous() {
        let (grids, severed, blocked, chain_max_run) =
            s1_proof_run(EvidencePolicy::ConsecutiveOcc(2));
        assert!(grids >= 690);
        assert!(blocked >= 1, "admissibility is live under the proxy");
        assert_eq!((severed, chain_max_run), (0, 0));
        let (grids, severed, blocked, chain_max_run) = s1_proof_run(EvidencePolicy::None);
        assert!(grids >= 690);
        assert_eq!(
            (severed, chain_max_run),
            (0, 0),
            "None: nothing is ever evidenced — the hysteresis is vacuous"
        );
        assert!(blocked >= 1, "the pilot's rule reads states, not evidence");
    }

    #[test]
    fn test_h1_margin_zero_red_variant_severs_the_doorway_link() {
        let geo = geometry(&load("r2_n0_track"));
        let mut first_loss: Option<f64> = None;
        let (mut jamb_evidenced, mut flown_severed) = (false, false);
        replay(EvidencePolicy::AllSolid, 0, |st| {
            let west = west_nodes(st.graph, &geo);
            if west.is_empty() || st.grid.t_rel > 300.0 || first_loss.is_some() {
                return;
            }
            let admissible = reach(st.graph, 0, |a, b| st.graph.edge_admissible(a, b));
            if west.iter().any(|w| !admissible.contains(w)) {
                first_loss = Some(st.grid.t_rel);
                flown_severed = st
                    .graph
                    .edge_watch
                    .values()
                    .any(|w| w.chain && w.run >= EDGE_SEVER_GRIDS);
                let jamb = [-14, 12, 9];
                let ov = st.vg.origin_voxel();
                let l = [0, 1, 2].map(|k| (jamb[k] - ov[k]) as usize);
                jamb_evidenced =
                    st.vg.evidence(l[0], l[1], l[2]) >= crate::voxel_grid::EVIDENCE_SOLID;
            }
        });
        let t = first_loss.expect("margin 0: the doorway chord is severed on some grid");
        println!("S3-1-H2c RED (margin 0): link severed at t+{t:.1}");
        assert!(
            flown_severed,
            "a FLOWN edge is severed (not only unflown ones blocked)"
        );
        assert!(
            jamb_evidenced,
            "the jamb-end cell (-14, 12, 9) is the evidenced blocker"
        );
    }

    fn is_east_r1(fx: &Fixture, p: [f32; 3]) -> bool {
        let (ox, oy) = (fx.world_offset[0] as f32, fx.world_offset[1] as f32);
        p[0] + ox > 5.2 && p[1] + oy > -5.0
    }

    fn in_east_doorway_r1(fx: &Fixture, p: [f32; 3]) -> bool {
        let (ox, oy) = (fx.world_offset[0] as f32, fx.world_offset[1] as f32);
        (p[0] + ox - 5.1).abs() <= 1.2 && (-5.0..=-2.0).contains(&(p[1] + oy))
    }

    #[test]
    fn test_h1_run1_crumbs_join_hub_to_east_through_the_doorway() {
        let seq = load("r1_hub_east_seq");
        let parent = load("r1_graph");
        let pg = parent.graph.as_ref().unwrap();
        let pos = |id: NodeId| pg.nodes.iter().find(|n| n.id == id).unwrap().pos;
        let east: Vec<NodeId> = pg
            .nodes
            .iter()
            .filter(|n| is_east_r1(&seq, n.pos))
            .map(|n| n.id)
            .collect();
        assert_eq!(east, vec![2, 3, 4], "parent: n2..n4 are the EAST nodes");
        let hub_east: Vec<(NodeId, NodeId)> = pg
            .edges
            .iter()
            .map(|&(a, b)| (a.min(b), a.max(b)))
            .filter(|&(a, b)| is_east_r1(&seq, pos(a)) != is_east_r1(&seq, pos(b)))
            .collect();
        assert!(
            hub_east.contains(&(0, 2)),
            "parent: n0–n2 crosses the doorway"
        );
        let mut parent_graph = TopologicalGraph::new(5.0, 15.0, Some(H1_BAND));
        for n in &pg.nodes {
            assert_eq!(parent_graph.add_node(n.pos.into()), n.id);
        }
        for &(a, b) in &pg.edges {
            parent_graph.add_edge(a, b, dist(pos(a), pos(b)), false);
        }
        let parent_path = parent_graph.shortest_path(0, 3).unwrap();
        assert_eq!(parent_path, vec![0, 2, 3], "parent: A* flies n0–n2");
        let mut refused = 0;
        seq.for_each_voxel_grid(EvidencePolicy::None, |_, _, vg| {
            let (a, b) = (pos(0), pos(2));
            if !(vg.corridor_clear(a, b, r2k2()) && vg.corridor_clear(b, a, r2k2())) {
                refused += 1;
            }
        });
        assert!(
            refused > 0,
            "parent: the pilot refuses n0–n2 on {refused} grids"
        );

        let (mut formed, mut grids, mut paths, mut legs, mut chain_max_run) = (None, 0, 0, 0, 0);
        let graph = replay_on(
            &seq,
            &seq,
            EvidencePolicy::AllSolid,
            CRUMB_MARGIN_CELLS,
            |st| {
                for w in st.graph.edge_watch.values().filter(|w| w.chain) {
                    chain_max_run = chain_max_run.max(w.run);
                }
                let mut east: Vec<NodeId> = st
                    .graph
                    .node_ids()
                    .filter(|&id| is_east_r1(&seq, st.graph.pos_of(id)))
                    .collect();
                east.sort_unstable();
                if east.is_empty() {
                    return;
                }
                formed.get_or_insert(st.grid.t_rel);
                grids += 1;
                for &w in &east {
                    for (from, to) in [(0, w), (w, 0)] {
                        let path = st.graph.shortest_path(from, to).unwrap_or_else(|| {
                            panic!("t+{:.1}: A* finds no path {from} → {to}", st.grid.t_rel)
                        });
                        assert!(
                            path.iter()
                                .any(|&id| in_east_doorway_r1(&seq, st.graph.pos_of(id))),
                            "t+{:.1}: A* path {from} → {to} skips the doorway: {path:?}",
                            st.grid.t_rel
                        );
                        for leg in path.windows(2) {
                            let (pa, pb) = (st.graph.pos_of(leg[0]), st.graph.pos_of(leg[1]));
                            assert!(
                                st.vg.corridor_clear(pa, pb, r2k2()),
                                "t+{:.1}: A* leg {} → {} of {path:?} fails the pilot's rule",
                                st.grid.t_rel,
                                leg[0],
                                leg[1]
                            );
                            legs += 1;
                        }
                        paths += 1;
                    }
                }
            },
        );
        let formed = formed.expect("an EAST node was minted");
        println!(
            "S3-1-H3: parent n0–n2 refused on {refused} grids; child link formed t+{formed:.1}; {grids} grids; {paths} A* paths, {legs} legs pilot-clear; {} nodes ({} crumbs)",
            graph.len(),
            graph.crumb_count()
        );
        assert!(grids >= 600, "every grid from the crossing to the end");
        assert_eq!(chain_max_run, 0, "no flown edge is ever evidenced-blocked");
    }

    const S32_TOLERANCE_M: f32 = 0.1;

    fn s32_tolerant(g: &TopologicalGraph, vg: &VoxelGrid, w: &[NodeId]) -> bool {
        let (pa, pb, pc) = (g.pos_of(w[0]), g.pos_of(w[1]), g.pos_of(w[2]));
        let d = dist(pa, pb);
        let q = [0, 1, 2].map(|i| pb[i] + S32_TOLERANCE_M * (pa[i] - pb[i]) / d);
        vg.corridor_clear(q, pc, r2k2())
    }

    fn s32_tolerance_census(
        track: &Fixture,
        seq: &Fixture,
        far: impl Fn(&Fixture, [f32; 3]) -> bool,
        t_max: f64,
    ) -> [usize; 6] {
        let mut out = [0_usize; 6];
        replay_on(
            track,
            seq,
            EvidencePolicy::AllSolid,
            CRUMB_MARGIN_CELLS,
            |st| {
                if st.grid.t_rel > t_max {
                    return;
                }
                let g = st.graph;
                let mut far_nodes: Vec<NodeId> =
                    g.node_ids().filter(|&id| far(seq, g.pos_of(id))).collect();
                far_nodes.sort_unstable();
                if far_nodes.is_empty() {
                    return;
                }
                out[0] += 1;
                let mut memo: HashMap<(NodeId, NodeId, NodeId), bool> = HashMap::new();
                let mut tolerant = |w: &[NodeId]| {
                    *memo
                        .entry((w[0], w[1], w[2]))
                        .or_insert_with(|| s32_tolerant(g, st.vg, w))
                };
                for &w in &far_nodes {
                    for (from, to) in [(0, w), (w, 0)] {
                        let sp = g.shortest_path(from, to);
                        let rp = g.route_path(from, to);
                        assert_eq!(
                            sp.is_some(),
                            rp.is_some(),
                            "t+{:.1}: the preference never changes reachability ({from} → {to})",
                            st.grid.t_rel
                        );
                        let (Some(sp), Some(rp)) = (sp, rp) else {
                            continue;
                        };
                        out[1] += 1;
                        for leg in rp.windows(2) {
                            assert!(
                                g.edge_admissible(leg[0], leg[1])
                                    && st.vg.corridor_clear(
                                        g.pos_of(leg[0]),
                                        g.pos_of(leg[1]),
                                        r2k2()
                                    ),
                                "t+{:.1}: route leg {} → {} of {rp:?} fails the pilot's rule",
                                st.grid.t_rel,
                                leg[0],
                                leg[1]
                            );
                        }
                        out[4] += sp.windows(3).filter(|w| !tolerant(w)).count();
                        if g.preferred_path(from, to).is_some() {
                            assert!(
                                rp.windows(2).all(|e| g.edge_preferred(e[0], e[1])),
                                "t+{:.1}: a preferred path exists but {rp:?} flies a marginal edge",
                                st.grid.t_rel
                            );
                            out[2] += 1;
                            out[5] += rp.windows(3).filter(|w| !tolerant(w)).count();
                        } else {
                            out[3] += 1;
                            assert_eq!(
                                rp, sp,
                                "the tier-2 fallback is the shortest admissible path"
                            );
                        }
                    }
                }
            },
        );
        out
    }

    #[test]
    fn test_s32_route_path_keeps_approach_tolerance_run2_hub_west() {
        let (track, seq) = (load("r2_n0_track"), load("r2_hub_west_seq"));
        let geo = geometry(&track);
        let [grids, transits, preferred, fallback, sp_short, rp_short] =
            s32_tolerance_census(&track, &seq, |_, p| geo.is_west(p), 300.0);
        println!(
            "S3-2-T1 run 2: {grids} grids, {transits} HUB<->WEST transits; preferred {preferred}, \
             tier-2 fallback {fallback}; interior nodes below {S32_TOLERANCE_M} m tolerance: \
             shortest_path {sp_short}, route_path {rp_short}"
        );
        assert!(grids >= 690 && transits >= 10_000, "every grid to t+300");
        assert_eq!(fallback, 0, "a preferred path on every transit");
        assert_eq!(
            rp_short, 0,
            "every routed interior node keeps its tolerance"
        );
        assert!(sp_short >= 100, "RED on the reviewed tree's A*: {sp_short}");
    }

    #[test]
    fn test_s32_route_path_keeps_approach_tolerance_run1_hub_east() {
        let seq = load("r1_hub_east_seq");
        let [grids, transits, preferred, fallback, sp_short, rp_short] =
            s32_tolerance_census(&seq, &seq, is_east_r1, f64::INFINITY);
        println!(
            "S3-2-T2 run 1: {grids} grids, {transits} HUB<->EAST transits; preferred {preferred}, \
             tier-2 fallback {fallback}; interior nodes below {S32_TOLERANCE_M} m tolerance: \
             shortest_path {sp_short}, route_path {rp_short} (where preferred)"
        );
        assert!(grids >= 600 && transits >= 7_000, "every grid");
        assert!(
            fallback >= 1,
            "non-vacuous: the knife edge is sometimes the only way"
        );
        assert!(preferred > fallback);
        assert_eq!(rp_short, 0, "every preferred route keeps its tolerance");
        assert!(sp_short >= 100, "RED on the reviewed tree's A*: {sp_short}");
    }

    #[test]
    fn test_s35_h1_remembered_admissibility_keeps_the_doorway_link_and_never_flips_on_recenter() {
        let (track, seq) = (load("r2_n0_track"), load("r2_hub_west_seq"));
        let geo = geometry(&track);
        let mut by_grid: Vec<Vec<&FixtureCycle>> = vec![Vec::new(); seq.grids.len()];
        for c in &track.cycles {
            let Some(published) = c.pub_rel else {
                continue;
            };
            if let Some(k) = seq.grids.iter().position(|g| g.t_rel > published) {
                by_grid[k].push(c);
            }
        }
        let routing = r2k2().remembered();
        let mut parent = TopologicalGraph::new(5.0, 15.0, Some(H1_BAND));
        let mut child = TopologicalGraph::new(5.0, 15.0, Some(H1_BAND));
        let (mut grids, mut recenters, mut parent_flips, mut child_flips) = (0, 0, 0, 0);
        let (mut child_severed, mut chain_max_run, mut formed) = (0, 0, None);
        let mut prev_parent: HashMap<(NodeId, NodeId), bool> = HashMap::new();
        let mut prev_child: HashMap<(NodeId, NodeId), bool> = HashMap::new();
        let admissibility = |g: &TopologicalGraph| -> HashMap<(NodeId, NodeId), bool> {
            g.edge_watch
                .keys()
                .map(|&(a, b)| ((a, b), g.edge_admissible(a, b)))
                .collect()
        };
        let flips = |prev: &HashMap<(NodeId, NodeId), bool>,
                     now: &HashMap<(NodeId, NodeId), bool>| {
            now.iter()
                .filter(|(e, v)| prev.get(e).is_some_and(|p| p != *v))
                .count()
        };
        seq.for_each_remembered_grid(EvidencePolicy::AllSolid, |k, g, vg, recentered| {
            for c in &by_grid[k] {
                parent.track_pose(c.pos, vg, r2k2());
                child.track_pose(c.pos, vg, r2k2());
            }
            assert_eq!(
                parent.len(),
                child.len(),
                "edge creation never reads memory"
            );
            parent.observe_edges(vg, r2k2(), None, true);
            let changes = child.observe_edges(vg, routing, None, true);
            child_severed += changes.iter().filter(|c| c.severed && c.chain).count();
            for w in child.edge_watch.values().filter(|w| w.chain) {
                chain_max_run = chain_max_run.max(w.run);
            }
            let (pa, ca) = (admissibility(&parent), admissibility(&child));
            if recentered {
                recenters += 1;
                parent_flips += flips(&prev_parent, &pa);
                child_flips += flips(&prev_child, &ca);
            }
            prev_parent = pa;
            prev_child = ca;
            let west = west_nodes(&child, &geo);
            if west.is_empty() || g.t_rel > 300.0 {
                return;
            }
            formed.get_or_insert(g.t_rel);
            grids += 1;
            let reach0 = reach(&child, 0, |a, b| child.edge_admissible(a, b));
            for &w in &west {
                assert!(
                    reach0.contains(&w),
                    "t+{:.1}: HUB↔WEST link severed under the routing walk (WEST node {w})",
                    g.t_rel
                );
            }
        });
        println!(
            "S3-5-G1: {grids} grids from the link's formation (t+{:.1}) to t+300; {recenters} \
             recenter grids; admissibility flips on recenter grids — parent {parent_flips}, child \
             {child_flips}; child flown severs {child_severed}, flown max evidenced run {chain_max_run}",
            formed.unwrap_or(f64::NAN)
        );
        assert!(grids >= 690, "every grid from the crossing to t+300");
        assert!(
            recenters >= 20,
            "the sequence carries the flight's recenters"
        );
        assert_eq!(child_severed, 0, "no flown edge is ever severed");
        assert!(parent_flips >= 1, "RED on the parent: window-move flips");
        assert_eq!(
            child_flips, 0,
            "the routing walk never flips on a recenter alone"
        );
    }
}

#[cfg(test)]
mod grefb_tests {
    use super::*;
    use crate::voxel_grid::OCCUPIED;

    #[test]
    fn test_grefb_join_walked_records_the_s7_verdicts_now() {
        let mut grid = VoxelGrid::new(150, 150, 20, 0.2);
        grid.set_origin(-15.0, -15.0, -2.0);
        let (dx, dy, dz) = grid.dims();
        for ix in 0..dx {
            for iy in 0..dy {
                for iz in 0..dz {
                    grid.set_voxel(ix, iy, iz, FREE);
                }
            }
        }
        let set = |g: &mut VoxelGrid, p: [f32; 3], v: u8| {
            let (ix, iy, iz) = g.world_to_grid(p[0], p[1], p[2]).expect("in window");
            g.set_voxel(ix, iy, iz, v);
        };
        set(&mut grid, [1.5, 0.7, 0.1], OCCUPIED);
        let policy = CorridorPolicy::dilated(2, 2.0);
        let mut g = TopologicalGraph::new(5.0, 15.0, None);
        let a = g.add_replacement_node([0.1, 0.1, 0.1]);
        let b = g.add_replacement_node([3.1, 0.1, 0.1]);
        let c = g.add_replacement_node([0.7, 0.1, 0.1]);
        assert_eq!(g.len(), 3, "no spacing test: c mints 0.6 m beside a");
        assert!(g.edges(a).is_empty() && g.edges(c).is_empty());
        let (pa, pb) = ([0.1_f32, 0.1, 0.1], [3.1_f32, 0.1, 0.1]);
        assert!(
            grid.corridor_clear(pa, pb, policy)
                && !grid.corridor_clear(pa, pb, g.margin_policy(policy)),
            "fixture: a → b clears R only"
        );
        assert!(g.join_walked(a, b, &grid, policy));
        assert!(g.edge_admissible(a, b), "admissible at once");
        assert!(
            !g.edge_preferred(a, b),
            "marginal at once — never a fresh 'preferred'"
        );
        assert!(
            !g.join_walked(b, a, &grid, policy),
            "a no-op for an existing pair"
        );
        assert!(!g.join_walked(a, a, &grid, policy), "never a self edge");
        assert!(
            g.observe_edges(&grid, policy, None, true).is_empty(),
            "the walk agrees"
        );
        assert!(g.edge_admissible(a, b) && !g.edge_preferred(a, b));
        set(&mut grid, [1.5, 0.1, 0.1], OCCUPIED);
        let changes = g.observe_edges(&grid, policy, None, true);
        assert_eq!(
            changes,
            vec![EdgeChange {
                a,
                b,
                severed: true,
                chain: false
            }],
            "an S7 edge: one blocked grid takes it out of routing"
        );
        assert!(!g.edge_admissible(a, b));
    }

    #[test]
    fn test_grefb_stranded_replacement_reads_admissible_edges() {
        let mut grid = VoxelGrid::new(150, 150, 20, 0.2);
        grid.set_origin(-15.0, -15.0, -2.0);
        let (dx, dy, dz) = grid.dims();
        for ix in 0..dx {
            for iy in 0..dy {
                for iz in 0..dz {
                    grid.set_voxel(ix, iy, iz, FREE);
                }
            }
        }
        let policy = CorridorPolicy::dilated(2, 2.0);
        let mut g = TopologicalGraph::new(5.0, 15.0, None);
        let a = g.add_node([0.1_f32, 0.1, 0.1].into());
        assert!(!g.stranded_replacement(a), "a 5 m node: the parent's rule");
        let w = g.add_replacement_node([3.1, 0.1, 0.1]);
        assert!(g.stranded_replacement(w), "no edge");
        assert!(g.join_walked(w, a, &grid, policy));
        assert!(!g.stranded_replacement(w), "joined");
        let (ix, iy, iz) = grid.world_to_grid(1.5, 0.1, 0.1).expect("in window");
        grid.set_voxel(ix, iy, iz, OCCUPIED);
        g.observe_edges(&grid, policy, None, true);
        assert!(!g.edge_admissible(w, a) && !g.edges(w).is_empty());
        assert!(g.stranded_replacement(w), "its only join blocked");
        assert!(!g.stranded_replacement(a), "never a 5 m node");
        grid.set_voxel(ix, iy, iz, FREE);
        g.observe_edges(&grid, policy, None, true);
        assert!(!g.stranded_replacement(w), "re-admitted");
    }
}

#[cfg(test)]
mod chain_bridge_tests {
    use super::*;
    use crate::voxel_grid::{OCCUPIED, UNKNOWN};

    const BAND: Option<(f32, f32)> = Some((1.0, 3.5));

    fn r2k2() -> CorridorPolicy {
        CorridorPolicy::dilated(2, 2.0)
    }

    fn routing() -> CorridorPolicy {
        r2k2().remembered()
    }

    fn world(dims: [usize; 3], fill: u8) -> VoxelGrid {
        let mut g = VoxelGrid::new(dims[0], dims[1], dims[2], 0.2);
        g.set_origin(0.0, 0.0, 0.0);
        for x in 0..dims[0] {
            for y in 0..dims[1] {
                for z in 0..dims[2] {
                    g.set_voxel(x, y, z, fill);
                }
            }
        }
        g
    }

    fn boxed(g: &mut VoxelGrid, x: [usize; 2], y: [usize; 2], s: u8) {
        let (_, _, dz) = g.dims();
        for xx in x[0]..=x[1] {
            for yy in y[0]..=y[1] {
                for z in 0..dz {
                    g.set_voxel(xx, yy, z, s);
                }
            }
        }
    }

    fn c(x: usize, y: usize, z: usize) -> [f32; 3] {
        [
            (x as f32 + 0.5) * 0.2,
            (y as f32 + 0.5) * 0.2,
            (z as f32 + 0.5) * 0.2,
        ]
    }

    fn l_corridor(w: usize) -> (VoxelGrid, [f32; 3], [f32; 3]) {
        let mut g = world([70, 70, 20], OCCUPIED);
        boxed(&mut g, [3, 49 + w], [2, 1 + w], FREE);
        boxed(&mut g, [50, 49 + w], [2, 65], FREE);
        (g, c(6, 2 + w / 2, 11), c(50 + w / 2, 50, 11))
    }

    fn after_jump(grid: &VoxelGrid, a: [f32; 3], n: [f32; 3]) -> TopologicalGraph {
        let mut g = TopologicalGraph::new(5.0, 15.0, BAND);
        assert_eq!(g.track_pose(a, grid, r2k2()).len(), 1, "node 0 at A");
        g.track_pose(n, grid, r2k2());
        g
    }

    fn reach(g: &TopologicalGraph, from: NodeId) -> HashSet<NodeId> {
        let mut seen = HashSet::from([from]);
        let mut queue = vec![from];
        while let Some(u) = queue.pop() {
            for e in g.admissible_edges(u) {
                if seen.insert(e.to) {
                    queue.push(e.to);
                }
            }
        }
        seen
    }

    #[test]
    fn test_chain_bridge_joins_a_hidden_mint_round_the_corner() {
        let (grid, a, n) = l_corridor(16);
        let mut g = after_jump(&grid, a, n);
        assert!(
            !TopologicalGraph::leg_verified(&grid, n, a, r2k2()),
            "premise"
        );
        assert_eq!(g.len(), 2);
        assert_eq!(g.attached_node(), Some(1));
        assert_eq!(
            g.chain_gap(),
            Some(ChainGap {
                node: 1,
                attached: 0
            })
        );
        let Some(ChainBridge::Bridged {
            gap,
            nodes,
            margin,
            metres,
        }) = g.bridge_chain_gap(&grid, r2k2(), routing())
        else {
            panic!("bridged");
        };
        assert_eq!(
            gap,
            ChainGap {
                node: 1,
                attached: 0
            }
        );
        assert!(margin, "the wide L: R + 1");
        assert!((1..=gridpath::GRIDPATH_VIA_MAX).contains(&nodes.len()));
        assert_eq!(nodes, (2..2 + nodes.len() as NodeId).collect::<Vec<_>>());
        assert_eq!(g.len(), 2 + nodes.len());
        let chain: Vec<NodeId> = std::iter::once(0)
            .chain(nodes.iter().copied())
            .chain(std::iter::once(1))
            .collect();
        let mut sum = 0.0;
        for w in chain.windows(2) {
            let (p, q) = (g.pos_of(w[0]), g.pos_of(w[1]));
            assert!(g.has_edge(w[0], w[1]), "{w:?} joined");
            assert!(!g.is_chain_edge(w[0], w[1]), "{w:?}: an S7-kind join");
            assert!(g.edge_admissible(w[0], w[1]) && g.edge_preferred(w[0], w[1]));
            assert!(TopologicalGraph::leg_verified(&grid, p, q, r2k2()), "{w:?}");
            sum += dist(p, q);
        }
        assert!((sum - metres).abs() < 1e-3);
        for &w in &nodes {
            assert!(g.is_chain_bridge(w) && !g.is_crumb(w));
            assert!(g.pose_admits(g.pos_of(w), &grid));
        }
        assert!(!g.is_chain_bridge(0) && !g.is_chain_bridge(1));
        assert!(reach(&g, 1).contains(&0));
        assert_eq!(g.chain_gap(), None, "consumed");
        assert_eq!(g.bridge_chain_gap(&grid, r2k2(), routing()), None);
        assert_eq!(g.attached_node(), Some(1));
        assert!(
            g.observe_edges(&grid, routing(), None, true).is_empty(),
            "the walk agrees"
        );

        let mut parent = after_jump(&grid, a, n);
        parent.set_chain_bridge_off(true);
        assert_eq!(parent.bridge_chain_gap(&grid, r2k2(), routing()), None);
        assert_eq!(parent.len(), 2);
        assert_eq!(reach(&parent, 1), HashSet::from([1]));
    }

    #[test]
    fn test_chain_bridge_joins_are_walked_at_once() {
        let (grid, a, n) = l_corridor(5);
        let mut g = after_jump(&grid, a, n);
        let Some(ChainBridge::Bridged { nodes, margin, .. }) =
            g.bridge_chain_gap(&grid, r2k2(), routing())
        else {
            panic!("bridged");
        };
        assert!(!margin, "the narrow L: R only");
        let first = nodes[0];
        assert!(g.edge_admissible(0, first) && !g.edge_preferred(0, first));
        assert!(g.observe_edges(&grid, routing(), None, true).is_empty());
        assert!(g.edge_admissible(0, first) && !g.edge_preferred(0, first));
    }

    #[test]
    fn test_chain_bridge_a_visible_mint_keeps_its_flown_edge_and_searches_nothing() {
        let grid = world([60, 60, 20], FREE);
        let (a, n) = (c(10, 10, 11), c(10, 45, 11));
        let mut g = after_jump(&grid, a, n);
        assert_eq!(g.len(), 2);
        assert!(g.is_chain_edge(0, 1), "the flown edge");
        assert_eq!(g.chain_gap(), None);
        assert_eq!(g.bridge_chain_gap(&grid, r2k2(), routing()), None);
        assert_eq!(g.len(), 2);
    }

    #[test]
    fn test_chain_bridge_waits_ended_by_a_crumb_or_a_reattachment_are_no_gap() {
        let mut grid = world([70, 70, 20], FREE);
        boxed(&mut grid, [34, 35], [0, 44], OCCUPIED);
        let corners = [
            c(30, 36, 11),
            c(30, 50, 11),
            c(40, 50, 11),
            c(40, 10, 11),
            c(40, 50, 11),
            c(30, 50, 11),
            c(30, 36, 11),
        ];
        let mut path: Vec<[f32; 3]> = Vec::new();
        for w in corners.windows(2) {
            let k = (dist(w[0], w[1]) / 0.2).round() as usize;
            path.extend((0..k).map(|i| {
                let t = i as f32 / k as f32;
                [0, 1, 2].map(|j| w[0][j] + (w[1][j] - w[0][j]) * t)
            }));
        }
        path.push(corners[6]);
        let run = |off: bool| {
            let mut g = TopologicalGraph::new(5.0, 15.0, BAND);
            g.set_chain_bridge_off(off);
            let (mut crumbs, mut mints, mut reattached) = (0, 0, 0);
            for &p in &path {
                let before = g.attached_node();
                let minted = g.track_pose(p, &grid, r2k2());
                for m in &minted {
                    if m.crumb {
                        crumbs += 1;
                    } else {
                        mints += 1;
                    }
                }
                if minted.is_empty() && before.is_some() && g.attached_node() != before {
                    reattached += 1;
                }
                assert_eq!(g.chain_gap(), None, "no gap at {p:?}");
                assert_eq!(g.bridge_chain_gap(&grid, r2k2(), routing()), None);
                g.observe_edges(&grid, routing(), None, true);
            }
            (g, crumbs, mints, reattached)
        };
        let ((child, crumbs, mints, reattached), (parent, ..)) = (run(false), run(true));
        assert!(
            crumbs >= 1 && mints >= 2 && reattached >= 1,
            "premise: {crumbs} crumbs, {mints} 5 m mints, {reattached} re-attachments"
        );
        let mut ids: Vec<NodeId> = child.node_ids().collect();
        ids.sort_unstable();
        assert_eq!(ids.len(), parent.len());
        for id in ids {
            assert_eq!(child.position(id), parent.position(id));
            let mut ce: Vec<NodeId> = child.edges(id).iter().map(|e| e.to).collect();
            let mut pe: Vec<NodeId> = parent.edges(id).iter().map(|e| e.to).collect();
            ce.sort_unstable();
            pe.sort_unstable();
            assert_eq!(ce, pe, "node {id}");
        }
    }

    #[test]
    fn test_chain_bridge_a_sealed_or_unseen_door_is_broken() {
        for door in [FREE, OCCUPIED, UNKNOWN] {
            let mut grid = world([70, 70, 20], FREE);
            boxed(&mut grid, [0, 69], [34, 36], OCCUPIED);
            boxed(&mut grid, [3, 18], [34, 36], door);
            let (a, n) = (c(10, 15, 11), c(60, 55, 11));
            let mut g = after_jump(&grid, a, n);
            assert_eq!(
                g.chain_gap(),
                Some(ChainGap {
                    node: 1,
                    attached: 0
                }),
                "door {door}"
            );
            let out = g.bridge_chain_gap(&grid, r2k2(), routing());
            if door == FREE {
                assert!(matches!(out, Some(ChainBridge::Bridged { .. })), "{out:?}");
                assert!(reach(&g, 1).contains(&0));
            } else {
                assert_eq!(
                    out,
                    Some(ChainBridge::Broken {
                        gap: ChainGap {
                            node: 1,
                            attached: 0
                        }
                    }),
                    "door {door}"
                );
                assert_eq!(g.len(), 2);
                assert_eq!(reach(&g, 1), HashSet::from([1]));
            }
            assert_eq!(g.chain_gap(), None);
        }
    }

    #[test]
    fn test_chain_bridge_a_gap_never_outlives_its_cycle() {
        let (grid, a, n) = l_corridor(16);
        let mut g = after_jump(&grid, a, n);
        assert!(g.chain_gap().is_some());
        g.track_pose([n[0], n[1] + 0.2, n[2]], &grid, r2k2());
        assert_eq!(g.chain_gap(), None);
        assert_eq!(g.bridge_chain_gap(&grid, r2k2(), routing()), None);
        assert_eq!(g.len(), 2);
    }

    #[test]
    fn test_chain_bridge_a_bridge_node_whose_joins_are_blocked_is_stranded() {
        let (mut grid, a, n) = l_corridor(16);
        let mut g = after_jump(&grid, a, n);
        let Some(ChainBridge::Bridged { nodes, .. }) = g.bridge_chain_gap(&grid, r2k2(), routing())
        else {
            panic!("bridged");
        };
        let w = nodes[0];
        assert!(!g.stranded_replacement(w));
        let cw = g.pos_of(w).map(|v| (v / 0.2).floor() as usize);
        grid.set_voxel(cw[0] + 1, cw[1], cw[2], OCCUPIED);
        g.observe_edges(&grid, routing(), None, true);
        assert!(g.admissible_edges(w).next().is_none(), "every join blocked");
        assert!(g.stranded_replacement(w));
    }

    #[test]
    fn test_chain_bridge_joins_its_nodes_in_order_from_the_attachment() {
        let mut grid = world([60, 60, 20], OCCUPIED);
        boxed(&mut grid, [5, 19], [5, 54], FREE);
        boxed(&mut grid, [5, 54], [40, 54], FREE);
        boxed(&mut grid, [40, 54], [5, 54], FREE);
        let (a, n) = (c(12, 8, 11), c(47, 8, 11));
        let mut g = after_jump(&grid, a, n);
        let Some(ChainBridge::Bridged { nodes, .. }) = g.bridge_chain_gap(&grid, r2k2(), routing())
        else {
            panic!("bridged");
        };
        assert_eq!(nodes, vec![2, 3], "two turns");
        for (p, q) in [(0, 2), (2, 3), (3, 1)] {
            assert!(g.has_edge(p, q), "{p}-{q}");
            assert!(TopologicalGraph::leg_verified(
                &grid,
                g.pos_of(p),
                g.pos_of(q),
                r2k2()
            ));
        }
        assert!(!g.has_edge(0, 3) && !g.has_edge(2, 1) && !g.has_edge(0, 1));
        assert!(reach(&g, 1).contains(&0));
    }

    #[test]
    fn test_chain_bridge_a_hidden_mint_without_a_wait_is_a_gap_too() {
        let (grid, a, n) = l_corridor(16);
        let p1 = c(30, 10, 11);
        let mut g = TopologicalGraph::new(5.0, 15.0, BAND);
        g.track_pose(a, &grid, r2k2());
        assert!(
            g.track_pose(p1, &grid, r2k2()).is_empty(),
            "P1: A visible, < 5 m"
        );
        let minted = g.track_pose(n, &grid, r2k2());
        assert_eq!(minted.len(), 2, "a crumb and N: {minted:?}");
        assert!(minted[0].crumb && minted[0].joined_to == Some(0));
        assert_eq!(g.wait_cycles(), 0, "no wait");
        assert_eq!(
            g.chain_gap(),
            Some(ChainGap {
                node: 2,
                attached: 1
            })
        );
        assert!(matches!(
            g.bridge_chain_gap(&grid, r2k2(), routing()),
            Some(ChainBridge::Bridged { .. })
        ));
        assert!(reach(&g, 2).contains(&0));
    }

    #[test]
    fn test_chain_bridge_never_places_a_node_inside_a_banned_nodes_keep_out() {
        let (grid, a, n) = l_corridor(16);
        let mut free = after_jump(&grid, a, n);
        let Some(ChainBridge::Bridged { nodes, .. }) =
            free.bridge_chain_gap(&grid, r2k2(), routing())
        else {
            panic!("bridged");
        };
        let at = free.pos_of(nodes[0]);
        let mut g = TopologicalGraph::new(5.0, 15.0, BAND);
        g.track_pose(a, &grid, r2k2());
        let e = g.add_replacement_node(at);
        assert!(g.exempt_from_spacing(e, 3));
        g.track_pose(n, &grid, r2k2());
        assert!(g.chain_gap().is_some(), "the same gap");
        let out = g.bridge_chain_gap(&grid, r2k2(), routing());
        let placed: Vec<NodeId> = match &out {
            Some(ChainBridge::Bridged { nodes, .. }) => nodes.clone(),
            _ => Vec::new(),
        };
        for w in placed {
            assert!(!g.in_exempt_keep_out(g.pos_of(w), 0.2), "{out:?}");
        }
    }

    #[test]
    fn test_sever_bridge_one_search_per_flown_edge() {
        use crate::voxel_grid::EVIDENCE_SOLID;
        let pillar = |grid: &mut VoxelGrid, s: u8| {
            boxed(grid, [29, 33], [31, 39], s);
            for (x, y, z) in
                (29..=33).flat_map(|x| (31..=39).flat_map(move |y| (0..20).map(move |z| (x, y, z))))
            {
                grid.set_evidence(x, y, z, EVIDENCE_SOLID);
            }
        };
        let sever = |g: &mut TopologicalGraph, grid: &VoxelGrid| {
            for k in 1..=EDGE_SEVER_GRIDS {
                let changes = g.observe_edges(grid, routing(), None, true);
                let want = (k == EDGE_SEVER_GRIDS).then_some(EdgeChange {
                    a: 0,
                    b: 1,
                    severed: true,
                    chain: true,
                });
                assert_eq!(changes, Vec::from_iter(want), "grid {k}");
            }
        };
        let mut grid = world([70, 70, 20], FREE);
        let (a, n) = (c(10, 35, 11), c(50, 35, 11));
        let mut g = after_jump(&grid, a, n);
        assert!(g.is_chain_edge(0, 1), "premise: the flown edge");
        pillar(&mut grid, OCCUPIED);
        sever(&mut g, &grid);
        let Some(SeverBridge {
            a: 0,
            b: 1,
            bridge: Some((nodes, _)),
        }) = g.bridge_severed_edge(0, 1, &grid, r2k2(), routing())
        else {
            panic!("bridged round the pillar");
        };
        assert!(!nodes.is_empty());
        for &w in &nodes {
            assert!(g.is_chain_bridge(w) && !g.is_crumb(w));
        }
        assert!(!g.is_chain_edge(0, nodes[0]), "an S7-kind join");
        assert_eq!(
            g.bridge_severed_edge(0, nodes[0], &grid, r2k2(), routing()),
            None,
            "a join is never searched"
        );
        assert!(!g.edge_admissible(0, 1), "0-1 stays severed");
        assert!(reach(&g, 1).contains(&0));
        let len = g.len();

        pillar(&mut grid, FREE);
        assert_eq!(
            g.observe_edges(&grid, routing(), None, true),
            vec![EdgeChange {
                a: 0,
                b: 1,
                severed: false,
                chain: true
            }]
        );
        pillar(&mut grid, OCCUPIED);
        sever(&mut g, &grid);
        assert_eq!(
            g.bridge_severed_edge(0, 1, &grid, r2k2(), routing()),
            None,
            "one search per edge"
        );
        assert_eq!(g.len(), len);

        let mut parent = after_jump(&world([70, 70, 20], FREE), a, n);
        parent.set_chain_bridge_off(true);
        sever(&mut parent, &grid);
        assert_eq!(
            parent.bridge_severed_edge(0, 1, &grid, r2k2(), routing()),
            None
        );
        assert_eq!(reach(&parent, 1), HashSet::from([1]));
    }

    #[test]
    fn test_sever_bridge_failed_search_runs_again_at_the_next_sever() {
        use crate::voxel_grid::EVIDENCE_SOLID;
        let block = |grid: &mut VoxelGrid, y: [usize; 2], s: u8| {
            boxed(grid, [29, 33], y, s);
            for (x, y, z) in (29..=33)
                .flat_map(|x| (y[0]..=y[1]).flat_map(move |y| (0..20).map(move |z| (x, y, z))))
            {
                grid.set_evidence(x, y, z, EVIDENCE_SOLID);
            }
        };
        let cycle = |g: &mut TopologicalGraph, grid: &VoxelGrid, severed: bool| {
            let grids = if severed { EDGE_SEVER_GRIDS } else { 1 };
            for _ in 0..grids {
                g.observe_edges(grid, routing(), None, true);
            }
            assert_eq!(g.edge_admissible(0, 1), !severed, "severed {severed}");
        };
        let mut grid = world([70, 70, 20], FREE);
        let mut g = after_jump(&grid, c(10, 35, 11), c(50, 35, 11));
        assert!(g.is_chain_edge(0, 1), "premise: the flown edge");
        let (wall, pillar) = ([0, 69], [31, 39]);

        block(&mut grid, wall, OCCUPIED);
        cycle(&mut g, &grid, true);
        let s = g.bridge_severed_edge(0, 1, &grid, r2k2(), routing());
        assert_eq!(
            s.map(|s| s.bridge.is_none()),
            Some(true),
            "searched, failed"
        );
        assert_eq!(g.len(), 2, "a failed search mints nothing");

        block(&mut grid, wall, FREE);
        cycle(&mut g, &grid, false);
        block(&mut grid, pillar, OCCUPIED);
        cycle(&mut g, &grid, true);
        let Some(SeverBridge {
            bridge: Some((nodes, _)),
            ..
        }) = g.bridge_severed_edge(0, 1, &grid, r2k2(), routing())
        else {
            panic!("searched again, bridged round the pillar");
        };
        assert!(!nodes.is_empty() && reach(&g, 1).contains(&0));
        let len = g.len();

        block(&mut grid, pillar, FREE);
        cycle(&mut g, &grid, false);
        block(&mut grid, pillar, OCCUPIED);
        cycle(&mut g, &grid, true);
        assert_eq!(
            g.bridge_severed_edge(0, 1, &grid, r2k2(), routing()),
            None,
            "bridged once: no further search"
        );
        assert_eq!(g.len(), len);
    }
}
