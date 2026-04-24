// SPDX-License-Identifier: Apache-2.0

#![allow(dead_code)]

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::sync::OnceLock;

use crate::voxel_grid::{VoxelGrid, FREE, UNKNOWN};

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
    next_id: NodeId,
    positions: HashMap<NodeId, Position>,
    edges: HashMap<NodeId, Vec<Edge>>,
}

impl TopologicalGraph {
    pub fn new(node_spacing: f32, edge_max_length: f32) -> Self {
        Self {
            node_spacing,
            edge_max_length,
            next_id: 0,
            positions: HashMap::new(),
            edges: HashMap::new(),
        }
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

        let probe: Position = pos.into();
        let too_close = self
            .positions
            .values()
            .any(|existing| probe.distance(*existing) <= self.node_spacing);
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
                if !grid.line_of_sight([probe.x, probe.y, probe.z], [npos.x, npos.y, npos.z]) {
                    return None;
                }
                Some((*nid, dist))
            })
            .collect();

        let id = self.next_id;
        self.next_id += 1;
        self.positions.insert(id, probe);
        let mut outgoing = Vec::with_capacity(neighbors.len());
        for (neighbor_id, cost) in &neighbors {
            outgoing.push(Edge {
                to: *neighbor_id,
                cost: *cost,
            });
            self.edges.entry(*neighbor_id).or_default().push(Edge {
                to: id,
                cost: *cost,
            });
        }
        self.edges.insert(id, outgoing);
        Some(id)
    }

    pub fn shortest_path(&self, from: NodeId, to: NodeId) -> Option<Vec<NodeId>> {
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

            for edge in self.edges(current) {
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

    pub fn is_frontier(&self, id: NodeId, grid: &VoxelGrid) -> bool {
        let Some(pos) = self.positions.get(&id).copied() else {
            return false;
        };
        let res = grid.resolution();
        let radius = 1.0_f32;
        let steps = (radius / res).ceil() as i32;
        for dz in -steps..=steps {
            for dy in -steps..=steps {
                for dx in -steps..=steps {
                    let wx = pos.x + dx as f32 * res;
                    let wy = pos.y + dy as f32 * res;
                    let wz = pos.z + dz as f32 * res;
                    if let Some((ix, iy, iz)) = grid.world_to_grid(wx, wy, wz) {
                        if grid.get_voxel(ix, iy, iz) == UNKNOWN {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    pub fn nearest_frontier(&self, from: NodeId, grid: &VoxelGrid) -> Option<NodeId> {
        let from_pos = *self.positions.get(&from)?;
        self.positions
            .iter()
            .filter(|(id, _)| **id != from)
            .filter(|(id, _)| self.is_frontier(**id, grid))
            .map(|(id, pos)| (*id, pos.distance(from_pos)))
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal))
            .map(|(id, _)| id)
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

        let mut graph = TopologicalGraph::new(5.0, 15.0);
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

        let mut graph = TopologicalGraph::new(5.0, 15.0);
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

        let mut graph = TopologicalGraph::new(5.0, 15.0);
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
        let mut graph = TopologicalGraph::new(5.0, 15.0);
        assert!(graph
            .insert_node_if_needed([3.0, 0.0, 0.0], &grid)
            .is_none());
        assert_eq!(graph.len(), 0);

        let fresh = test_grid();
        let mut g2 = TopologicalGraph::new(5.0, 15.0);
        assert!(g2.insert_node_if_needed([0.0, 0.0, 0.0], &fresh).is_none());
        assert_eq!(g2.len(), 0);

        let fresh2 = test_grid();
        let mut g3 = TopologicalGraph::new(5.0, 15.0);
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

        let mut graph = TopologicalGraph::new(5.0, 15.0);
        let a = graph.insert_node_if_needed([0.0, 0.0, 0.0], &grid).unwrap();
        let b = graph
            .insert_node_if_needed([10.0, 0.0, 0.0], &grid)
            .unwrap();

        assert_eq!(graph.nearest_node([4.0, 0.0, 0.0]), Some(a));
        assert_eq!(graph.nearest_node([7.0, 0.0, 0.0]), Some(b));

        let empty = TopologicalGraph::new(5.0, 15.0);
        assert!(empty.is_empty());
        assert_eq!(empty.nearest_node([0.0, 0.0, 0.0]), None);
    }

    #[test]
    fn test_edges_created_bidirectionally_within_range_with_los() {
        let mut grid = test_grid();
        mark_free(&mut grid, [0.0, 0.0, 0.0]);
        mark_free(&mut grid, [6.0, 0.0, 0.0]);
        mark_free(&mut grid, [12.0, 0.0, 0.0]);

        let mut graph = TopologicalGraph::new(5.0, 15.0);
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

        let mut graph = TopologicalGraph::new(5.0, 15.0);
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

        let mut graph = TopologicalGraph::new(5.0, 15.0);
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
        let mut graph = TopologicalGraph::new(5.0, 15.0);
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

    fn fill_neighborhood(grid: &mut VoxelGrid, pos: [f32; 3], radius: f32, state: u8) {
        let res = grid.resolution();
        let steps = (radius / res).ceil() as i32;
        for dz in -steps..=steps {
            for dy in -steps..=steps {
                for dx in -steps..=steps {
                    let wx = pos[0] + dx as f32 * res;
                    let wy = pos[1] + dy as f32 * res;
                    let wz = pos[2] + dz as f32 * res;
                    if let Some((ix, iy, iz)) = grid.world_to_grid(wx, wy, wz) {
                        grid.set_voxel(ix, iy, iz, state);
                    }
                }
            }
        }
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

    #[test]
    fn test_is_frontier_true_when_unknown_nearby() {
        let mut grid = test_grid();
        mark_free(&mut grid, [0.0, 0.0, 0.0]);
        let mut graph = TopologicalGraph::new(5.0, 15.0);
        let a = graph.insert_node_if_needed([0.0, 0.0, 0.0], &grid).unwrap();
        assert!(
            graph.is_frontier(a, &grid),
            "a node whose 1m neighborhood is all UNKNOWN must be a frontier"
        );
    }

    #[test]
    fn test_is_frontier_false_when_all_known() {
        let mut grid = test_grid();
        fill_neighborhood(&mut grid, [0.0, 0.0, 0.0], 1.2, FREE);
        let mut graph = TopologicalGraph::new(5.0, 15.0);
        let a = graph.insert_node_if_needed([0.0, 0.0, 0.0], &grid).unwrap();
        assert!(
            !graph.is_frontier(a, &grid),
            "a node with zero UNKNOWN voxels in its 1m neighborhood is NOT a frontier"
        );
    }

    #[test]
    fn test_nearest_frontier_returns_closest_other_frontier() {
        let mut grid = test_grid();
        mark_free(&mut grid, [0.0, 0.0, 0.0]);
        mark_free(&mut grid, [6.0, 0.0, 0.0]);
        mark_free(&mut grid, [12.0, 0.0, 0.0]);

        let mut graph = TopologicalGraph::new(5.0, 15.0);
        let a = graph.insert_node_if_needed([0.0, 0.0, 0.0], &grid).unwrap();
        let b = graph.insert_node_if_needed([6.0, 0.0, 0.0], &grid).unwrap();
        let c = graph
            .insert_node_if_needed([12.0, 0.0, 0.0], &grid)
            .unwrap();

        assert!(graph.is_frontier(a, &grid));
        assert!(graph.is_frontier(b, &grid));
        assert!(graph.is_frontier(c, &grid));

        assert_eq!(graph.nearest_frontier(a, &grid), Some(b));
        assert_eq!(graph.nearest_frontier(c, &grid), Some(b));
    }

    #[test]
    fn test_nearest_frontier_excludes_source() {
        let mut grid = test_grid();
        mark_free(&mut grid, [0.0, 0.0, 0.0]);
        fill_neighborhood(&mut grid, [6.0, 0.0, 0.0], 1.2, FREE);

        let mut graph = TopologicalGraph::new(5.0, 15.0);
        let a = graph.insert_node_if_needed([0.0, 0.0, 0.0], &grid).unwrap();
        let b = graph.insert_node_if_needed([6.0, 0.0, 0.0], &grid).unwrap();

        assert!(
            graph.is_frontier(a, &grid),
            "A must be a frontier (UNKNOWN surroundings)"
        );
        assert!(
            !graph.is_frontier(b, &grid),
            "B must NOT be a frontier (FREE surroundings)"
        );

        assert_eq!(
            graph.nearest_frontier(a, &grid),
            None,
            "source node must be excluded — no other frontier exists, return None"
        );
    }
}
