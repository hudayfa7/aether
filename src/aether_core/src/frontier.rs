// SPDX-License-Identifier: Apache-2.0
// Frontier clusters: FREE cells next to unknown space, grouped in world coordinates.
// Only the sensor dirty box changes clusters, so they survive window recenters.
// Also holds the region ledger of arrivals, stalls and unseen marks.

use std::collections::{HashSet, VecDeque};

use crate::voxel_grid::{DirtyBox, VoxelGrid, FREE, UNKNOWN};

/// Ledger region radius in metres, 3D and inclusive, around an entry's anchor.
pub(crate) const LEDGER_MATCH_M: f32 = 1.5;

pub(crate) const LEDGER_CAP: usize = 256;

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct LedgerEntry {
    /// World position of the region's last arrival (a cluster's approach).
    pub anchor: [f32; 3],
    pub visits: u8,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct StallEntry {
    pub anchor: [f32; 3],
    pub stalls: u8,
    /// Rankings that skipped the region's clusters while it was capped.
    pub ranks: u8,
}

/// World-anchored voxel coordinate: floor(world / res) per axis.
pub type GVox = [i32; 3];

/// A 26-connected set of frontier cells; any membership change mints a new id.
#[derive(Clone, PartialEq, Debug)]
pub struct FrontierCluster {
    pub id: u64,
    pub cells: Vec<GVox>,
    pub centroid: [f32; 3],
    pub aabb: ([f32; 3], [f32; 3]),
    /// Member-cell center nearest the centroid; the goal for GLOBAL routing.
    pub approach: [f32; 3],
    pub visits: u8,
}

pub struct FrontierSet {
    clusters: Vec<FrontierCluster>,
    residue: Vec<FrontierCluster>,
    /// Union of live and residue cluster cells; never iterated, so hashing cannot affect order.
    flag: HashSet<GVox>,
    next_id: u64,
    cluster_min: usize,
    /// Split a cluster when a member center is farther than this (metres, xy) from its xy mean.
    split_xy: f32,
    flight_band: Option<(f32, f32)>,
    gain_band: Option<(f32, f32)>,
    ledger: VecDeque<LedgerEntry>,
    stall_ledger: VecDeque<StallEntry>,
    unseen: VecDeque<[f32; 3]>,
}

fn cell_in_box(c: GVox, lo: GVox, hi: GVox) -> bool {
    (0..3).all(|axis| c[axis] >= lo[axis] && c[axis] <= hi[axis])
}

fn cell_center(c: GVox, res: f32) -> [f32; 3] {
    [
        (c[0] as f32 + 0.5) * res,
        (c[1] as f32 + 0.5) * res,
        (c[2] as f32 + 0.5) * res,
    ]
}

impl FrontierSet {
    pub fn new(
        cluster_min: usize,
        split_xy: f32,
        flight_band: Option<(f32, f32)>,
        gain_band: Option<(f32, f32)>,
    ) -> Self {
        Self {
            clusters: Vec::new(),
            residue: Vec::new(),
            flag: HashSet::new(),
            next_id: 0,
            cluster_min,
            split_xy,
            flight_band,
            gain_band,
            ledger: VecDeque::new(),
            stall_ledger: VecDeque::new(),
            unseen: VecDeque::new(),
        }
    }

    #[cfg(test)]
    pub fn ledger(&self) -> &VecDeque<LedgerEntry> {
        &self.ledger
    }

    pub fn stall_ledger(&self) -> &VecDeque<StallEntry> {
        &self.stall_ledger
    }

    pub fn region_visits(&self, p: [f32; 3]) -> u8 {
        self.ledger
            .iter()
            .filter(|e| dist3(e.anchor, p) <= LEDGER_MATCH_M)
            .map(|e| e.visits)
            .max()
            .unwrap_or(0)
    }

    fn stall_region(&self, p: [f32; 3]) -> impl Iterator<Item = &StallEntry> + '_ {
        self.stall_ledger
            .iter()
            .filter(move |e| dist3(e.anchor, p) <= LEDGER_MATCH_M)
    }

    pub fn region_stalls(&self, p: [f32; 3]) -> u8 {
        self.stall_region(p).map(|e| e.stalls).max().unwrap_or(0)
    }

    pub fn region_stall_ranks(&self, p: [f32; 3]) -> u8 {
        self.stall_region(p).map(|e| e.ranks).max().unwrap_or(0)
    }

    fn record_region(&mut self, p: [f32; 3], visits: u8) {
        let entry = LedgerEntry { anchor: p, visits };
        match nearest_within(self.ledger.iter().map(|e| e.anchor), p) {
            Some(k) => self.ledger[k] = entry,
            None => push_capped(&mut self.ledger, entry),
        }
        for c in &mut self.clusters {
            if dist3(c.approach, p) <= LEDGER_MATCH_M {
                c.visits = c.visits.max(visits);
            }
        }
    }

    pub fn record_stall(&mut self, p: [f32; 3]) -> u8 {
        let stalls = self.region_stalls(p).saturating_add(1);
        match nearest_within(self.stall_ledger.iter().map(|e| e.anchor), p) {
            Some(k) => {
                let e = &mut self.stall_ledger[k];
                e.anchor = p;
                e.stalls = stalls;
            }
            None => push_capped(
                &mut self.stall_ledger,
                StallEntry {
                    anchor: p,
                    stalls,
                    ranks: 0,
                },
            ),
        }
        stalls
    }

    pub fn clear_stalls(&mut self, p: [f32; 3], cap: u8) -> usize {
        let before = self.stall_ledger.len();
        self.stall_ledger
            .retain(|e| e.stalls >= cap || dist3(e.anchor, p) > LEDGER_MATCH_M);
        before - self.stall_ledger.len()
    }

    pub fn rank_stall_regions(&mut self, points: &[[f32; 3]], cap: u8) -> Vec<StallEntry> {
        let mut out = Vec::new();
        for e in self.stall_ledger.iter_mut() {
            if e.stalls >= cap && points.iter().any(|&p| dist3(e.anchor, p) <= LEDGER_MATCH_M) {
                e.ranks = e.ranks.saturating_add(1);
                out.push(*e);
            }
        }
        out
    }

    pub fn record_unseen(&mut self, p: [f32; 3]) -> bool {
        match nearest_within(self.unseen.iter().copied(), p) {
            Some(k) => self.unseen[k] = p,
            None => push_capped(&mut self.unseen, p),
        }
        true
    }

    pub fn clear_unseen(&mut self, p: [f32; 3]) -> usize {
        let before = self.unseen.len();
        self.unseen.retain(|&a| dist3(a, p) > LEDGER_MATCH_M);
        before - self.unseen.len()
    }

    pub fn region_unseen(&self, p: [f32; 3]) -> bool {
        self.unseen.iter().any(|&a| dist3(a, p) <= LEDGER_MATCH_M)
    }

    #[cfg(test)]
    pub fn unseen_ledger(&self) -> &VecDeque<[f32; 3]> {
        &self.unseen
    }

    pub fn clusters(&self) -> &[FrontierCluster] {
        &self.clusters
    }

    pub fn residue(&self) -> &[FrontierCluster] {
        &self.residue
    }

    pub fn is_residue(&self, id: u64) -> bool {
        self.residue.iter().any(|c| c.id == id)
    }

    pub fn mark_residue(&mut self, id: u64) -> bool {
        match self.clusters.iter().position(|c| c.id == id) {
            Some(k) => {
                let c = self.clusters.remove(k);
                self.residue.push(c);
                true
            }
            None => false,
        }
    }

    pub fn release_residue(&mut self, id: u64) -> bool {
        match self.residue.iter().position(|c| c.id == id) {
            Some(k) => {
                let mut c = self.residue.remove(k);
                c.visits = c.visits.max(self.region_visits(c.approach));
                let at = self.clusters.partition_point(|l| l.id < c.id);
                self.clusters.insert(at, c);
                true
            }
            None => false,
        }
    }

    pub fn is_alive(&self, id: u64) -> bool {
        self.clusters.iter().any(|c| c.id == id)
    }

    pub fn record_arrival(&mut self, id: u64) -> bool {
        let Some(k) = self.clusters.iter().position(|c| c.id == id) else {
            return false;
        };
        let approach = self.clusters[k].approach;
        let visits = self.clusters[k]
            .visits
            .max(self.region_visits(approach))
            .saturating_add(1);
        self.record_region(approach, visits);
        true
    }

    /// A FREE cell in the flight band with an unknown 6-face neighbour in the gain band.
    fn is_frontier(&self, grid: &VoxelGrid, cell: GVox) -> bool {
        if grid.get_voxel_world(cell) != Some(FREE) {
            return false;
        }
        let res = grid.resolution();
        if let Some((lo, hi)) = self.flight_band {
            let cz = (cell[2] as f32 + 0.5) * res;
            if !(lo..=hi).contains(&cz) {
                return false;
            }
        }
        const FACES: [[i32; 3]; 6] = [
            [-1, 0, 0],
            [1, 0, 0],
            [0, -1, 0],
            [0, 1, 0],
            [0, 0, -1],
            [0, 0, 1],
        ];
        FACES.iter().any(|d| {
            let n = [cell[0] + d[0], cell[1] + d[1], cell[2] + d[2]];
            let unknown = match grid.get_voxel_world(n) {
                Some(state) => state == UNKNOWN,
                None => grid.beyond_window_unobserved(n),
            };
            if !unknown {
                return false;
            }
            match self.gain_band {
                None => true,
                Some((lo, hi)) => {
                    let nz = (n[2] as f32 + 0.5) * res;
                    (lo..=hi).contains(&nz)
                }
            }
        })
    }

    /// Update clusters inside the sensor dirty box; recenters alone never change a cluster.
    pub fn integrate(&mut self, grid: &VoxelGrid, dirty: Option<DirtyBox>) {
        let Some((raw_lo, raw_hi)) = dirty else {
            return;
        };
        let res = grid.resolution();
        let origin_voxel = grid.origin_voxel();
        let (dim_x, dim_y, dim_z) = grid.dims();
        let win_hi = [
            origin_voxel[0] + dim_x as i32 - 1,
            origin_voxel[1] + dim_y as i32 - 1,
            origin_voxel[2] + dim_z as i32 - 1,
        ];
        let mut lo = [0_i32; 3];
        let mut hi = [0_i32; 3];
        for axis in 0..3 {
            lo[axis] = raw_lo[axis].saturating_sub(1).max(origin_voxel[axis]);
            hi[axis] = raw_hi[axis].saturating_add(1).min(win_hi[axis]);
            if lo[axis] > hi[axis] {
                return;
            }
        }

        let mut seeds: VecDeque<GVox> = VecDeque::new();
        let prior = std::mem::take(&mut self.clusters);
        let prior_residue = std::mem::take(&mut self.residue);
        let n_live = prior.len();
        let mut kept: Vec<FrontierCluster> = Vec::with_capacity(prior.len());
        let mut kept_residue: Vec<FrontierCluster> = Vec::with_capacity(prior_residue.len());
        let mut remnants: Vec<Vec<GVox>> = Vec::new();
        for (k, cluster) in prior.into_iter().chain(prior_residue).enumerate() {
            let any_failed = cluster
                .cells
                .iter()
                .any(|&c| cell_in_box(c, lo, hi) && !self.is_frontier(grid, c));
            if !any_failed {
                if k < n_live {
                    kept.push(cluster);
                } else {
                    kept_residue.push(cluster);
                }
                continue;
            }
            let mut remnant_cells: Vec<GVox> = Vec::new();
            for c in cluster.cells {
                if grid.get_voxel_world(c).is_none() {
                    // Out-of-window member cannot be judged: kept as a remnant, flag kept.
                    remnant_cells.push(c);
                } else {
                    self.flag.remove(&c);
                    let falsified = cell_in_box(c, lo, hi) && !self.is_frontier(grid, c);
                    if !falsified {
                        seeds.push_back(c);
                    }
                }
            }
            if !remnant_cells.is_empty() {
                remnants.push(remnant_cells);
            }
        }
        self.clusters = kept;
        self.residue = kept_residue;
        for cells in remnants {
            self.mint_with_split(cells, res);
        }

        for gz in lo[2]..=hi[2] {
            for gy in lo[1]..=hi[1] {
                for gx in lo[0]..=hi[0] {
                    let c = [gx, gy, gz];
                    if !self.flag.contains(&c) && self.is_frontier(grid, c) {
                        seeds.push_back(c);
                    }
                }
            }
        }

        while let Some(seed) = seeds.pop_front() {
            if self.flag.contains(&seed) {
                continue;
            }
            if !self.is_frontier(grid, seed) {
                continue;
            }
            let mut component: Vec<GVox> = Vec::new();
            let mut queue: VecDeque<GVox> = VecDeque::new();
            self.flag.insert(seed);
            component.push(seed);
            queue.push_back(seed);
            while let Some(cur) = queue.pop_front() {
                for dz in -1..=1_i32 {
                    for dy in -1..=1_i32 {
                        for dx in -1..=1_i32 {
                            if dx == 0 && dy == 0 && dz == 0 {
                                continue;
                            }
                            let n = [cur[0] + dx, cur[1] + dy, cur[2] + dz];
                            if self.flag.contains(&n) || !self.is_frontier(grid, n) {
                                continue;
                            }
                            self.flag.insert(n);
                            component.push(n);
                            queue.push_back(n);
                        }
                    }
                }
            }
            if component.len() >= self.cluster_min {
                self.mint_with_split(component, res);
            } else {
                // A leaked flag would hide this surface from every later region-grow.
                for c in &component {
                    self.flag.remove(c);
                }
            }
        }
    }

    fn mint_with_split(&mut self, cells: Vec<GVox>, res: f32) {
        match split_partition(&cells, self.split_xy, res) {
            Some((negative, non_negative)) => {
                self.mint_with_split(negative, res);
                self.mint_with_split(non_negative, res);
            }
            None => self.mint_leaf(cells, res),
        }
    }

    /// Mint one cluster; `visits` comes from the ledger so a re-mint cannot reset it.
    fn mint_leaf(&mut self, cells: Vec<GVox>, res: f32) {
        debug_assert!(!cells.is_empty(), "mint_leaf on an empty cell set");
        let n = cells.len() as f32;
        let mut sum = [0.0_f32; 3];
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for &c in &cells {
            let ctr = cell_center(c, res);
            for axis in 0..3 {
                sum[axis] += ctr[axis];
                lo[axis] = lo[axis].min(ctr[axis]);
                hi[axis] = hi[axis].max(ctr[axis]);
            }
        }
        let centroid = [sum[0] / n, sum[1] / n, sum[2] / n];
        let mut best: Option<(f32, GVox)> = None;
        for &c in &cells {
            let ctr = cell_center(c, res);
            let d2 = (ctr[0] - centroid[0]).powi(2)
                + (ctr[1] - centroid[1]).powi(2)
                + (ctr[2] - centroid[2]).powi(2);
            best = Some(match best {
                None => (d2, c),
                Some((bd, bc)) => {
                    if d2 < bd || (d2 == bd && c < bc) {
                        (d2, c)
                    } else {
                        (bd, bc)
                    }
                }
            });
        }
        let approach = cell_center(best.expect("non-empty cells").1, res);
        let id = self.next_id;
        self.next_id += 1;
        let visits = self.region_visits(approach);
        self.clusters.push(FrontierCluster {
            id,
            cells,
            centroid,
            aabb: (lo, hi),
            approach,
            visits,
        });
    }
}

fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Nearest anchor within LEDGER_MATCH_M of `p` (inclusive), ties to the lowest index.
fn nearest_within(anchors: impl Iterator<Item = [f32; 3]>, p: [f32; 3]) -> Option<usize> {
    anchors
        .enumerate()
        .map(|(k, a)| (dist3(a, p), k))
        .filter(|&(d, _)| d <= LEDGER_MATCH_M)
        .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
        .map(|(_, k)| k)
}

fn push_capped<T>(store: &mut VecDeque<T>, entry: T) {
    store.push_back(entry);
    while store.len() > LEDGER_CAP {
        store.pop_front();
    }
}

/// None unless a center is > `split_xy` from the xy-mean; else split by PCA projection sign.
fn split_partition(cells: &[GVox], split_xy: f32, res: f32) -> Option<(Vec<GVox>, Vec<GVox>)> {
    let n = cells.len() as f32;
    let mut mean_x = 0.0_f32;
    let mut mean_y = 0.0_f32;
    for &c in cells {
        let ctr = cell_center(c, res);
        mean_x += ctr[0];
        mean_y += ctr[1];
    }
    mean_x /= n;
    mean_y /= n;

    let triggered = cells.iter().any(|&c| {
        let ctr = cell_center(c, res);
        let ex = ctr[0] - mean_x;
        let ey = ctr[1] - mean_y;
        (ex * ex + ey * ey).sqrt() > split_xy
    });
    if !triggered {
        return None;
    }

    // 2×2 xy covariance (unnormalized — scale does not move eigenvectors).
    let mut var_x = 0.0_f32;
    let mut var_y = 0.0_f32;
    let mut cov = 0.0_f32;
    for &c in cells {
        let ctr = cell_center(c, res);
        let ex = ctr[0] - mean_x;
        let ey = ctr[1] - mean_y;
        var_x += ex * ex;
        var_y += ey * ey;
        cov += ex * ey;
    }
    // Major eigenvector [λ1 − var_y, cov]; if cov is 0, the larger-variance axis, x on ties.
    let (e_x, e_y) = if cov == 0.0 {
        if var_x >= var_y {
            (1.0_f32, 0.0_f32)
        } else {
            (0.0_f32, 1.0_f32)
        }
    } else {
        let half_trace = (var_x + var_y) * 0.5;
        let half_diff = (var_x - var_y) * 0.5;
        let lambda_1 = half_trace + (half_diff * half_diff + cov * cov).sqrt();
        (lambda_1 - var_y, cov)
    };

    let mut negative: Vec<GVox> = Vec::new();
    let mut non_negative: Vec<GVox> = Vec::new();
    for &c in cells {
        let ctr = cell_center(c, res);
        let proj = (ctr[0] - mean_x) * e_x + (ctr[1] - mean_y) * e_y;
        if proj < 0.0 {
            negative.push(c);
        } else {
            non_negative.push(c);
        }
    }
    if negative.is_empty() || non_negative.is_empty() {
        return None; // unreachable except by f32 underflow
    }
    Some((negative, non_negative))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel_grid::OCCUPIED;

    fn mem_grid() -> VoxelGrid {
        let mut g = VoxelGrid::new(100, 100, 50, 0.2);
        g.enable_world_memory();
        g
    }

    /// Steps stay below the window size, or the odom-jump guard captures nothing.
    fn scroll_away_and_back_x(grid: &mut VoxelGrid) {
        grid.recenter(22.0, 10.0, 5.0);
        grid.recenter(34.0, 10.0, 5.0);
        grid.recenter(22.0, 10.0, 5.0);
        grid.recenter(10.0, 10.0, 5.0);
    }

    fn full_window_box(grid: &VoxelGrid) -> DirtyBox {
        let ov = grid.origin_voxel();
        let (dx, dy, dz) = grid.dims();
        (
            ov,
            [
                ov[0] + dx as i32 - 1,
                ov[1] + dy as i32 - 1,
                ov[2] + dz as i32 - 1,
            ],
        )
    }

    fn fill(grid: &mut VoxelGrid, lo: [usize; 3], hi: [usize; 3], state: u8) {
        for iz in lo[2]..=hi[2] {
            for iy in lo[1]..=hi[1] {
                for ix in lo[0]..=hi[0] {
                    grid.set_voxel(ix, iy, iz, state);
                }
            }
        }
    }

    fn sorted_cells(cluster: &FrontierCluster) -> Vec<GVox> {
        let mut v = cluster.cells.clone();
        v.sort_unstable();
        v
    }

    fn assert_flag_is_union(set: &FrontierSet) {
        let mut union: Vec<GVox> = Vec::new();
        for cluster in set.clusters.iter().chain(&set.residue) {
            union.extend_from_slice(&cluster.cells);
        }
        let union_len = union.len();
        let union_set: HashSet<GVox> = union.into_iter().collect();
        assert_eq!(
            union_len,
            union_set.len(),
            "a cell belongs to more than one live cluster"
        );
        assert_eq!(
            union_set, set.flag,
            "flag set != union of live clusters' cells"
        );
    }

    #[test]
    fn test_frontier_slab_mints_single_boundary_plane_cluster() {
        let mut grid = VoxelGrid::new(20, 10, 6, 0.2);
        fill(&mut grid, [0, 0, 0], [9, 9, 5], FREE);
        let mut set = FrontierSet::new(25, 3.0, None, None);
        set.integrate(&grid, Some(full_window_box(&grid)));

        assert_eq!(set.clusters().len(), 1, "expected exactly one cluster");
        let cluster = &set.clusters()[0];

        let mut expected: Vec<GVox> = Vec::new();
        for iz in 0..6 {
            for iy in 0..10 {
                expected.push([9, iy, iz]);
            }
        }
        expected.sort_unstable();
        assert_eq!(sorted_cells(cluster), expected, "membership drifted");

        let eps = 1e-5_f32;
        let expect3 = |got: [f32; 3], want: [f32; 3], what: &str| {
            for axis in 0..3 {
                assert!(
                    (got[axis] - want[axis]).abs() < eps,
                    "{what}[{axis}]: got {}, want {}",
                    got[axis],
                    want[axis]
                );
            }
        };
        expect3(cluster.centroid, [1.9, 1.0, 0.6], "centroid");
        expect3(cluster.aabb.0, [1.9, 0.1, 0.1], "aabb.min");
        expect3(cluster.aabb.1, [1.9, 1.9, 1.1], "aabb.max");

        let d2 = |p: [f32; 3]| {
            (p[0] - cluster.centroid[0]).powi(2)
                + (p[1] - cluster.centroid[1]).powi(2)
                + (p[2] - cluster.centroid[2]).powi(2)
        };
        let is_member_center = cluster
            .cells
            .iter()
            .any(|&c| cell_center(c, 0.2) == cluster.approach);
        assert!(is_member_center, "approach is not a member-cell center");
        let min_d2 = cluster
            .cells
            .iter()
            .map(|&c| d2(cell_center(c, 0.2)))
            .fold(f32::INFINITY, f32::min);
        assert_eq!(
            d2(cluster.approach),
            min_d2,
            "approach is not a nearest-to-centroid member center"
        );

        assert_eq!(cluster.visits, 0, "visits must be 0 at mint");
        assert_flag_is_union(&set);
    }

    #[test]
    fn test_frontier_enclosed_free_room_has_zero_clusters() {
        let mut grid = VoxelGrid::new(12, 12, 8, 0.2);
        fill(&mut grid, [2, 2, 1], [8, 8, 6], OCCUPIED);
        fill(&mut grid, [3, 3, 2], [7, 7, 5], FREE);
        let mut set = FrontierSet::new(1, 3.0, None, None);
        set.integrate(&grid, Some(full_window_box(&grid)));

        assert!(
            set.clusters().is_empty(),
            "sealed room minted clusters — OCCUPIED or the shell leaked as evidence"
        );
        assert!(set.flag.is_empty(), "zero clusters must mean zero flags");
    }

    #[test]
    fn test_frontier_out_of_window_neighbors_are_not_evidence() {
        let mut grid = VoxelGrid::new(10, 10, 6, 0.2);
        fill(&mut grid, [0, 0, 0], [9, 9, 5], FREE);
        let mut set = FrontierSet::new(1, 3.0, None, None);
        set.integrate(&grid, Some(full_window_box(&grid)));

        assert!(
            set.clusters().is_empty(),
            "all-FREE window minted clusters — out-of-window None was taken as UNKNOWN"
        );
        assert!(set.flag.is_empty());
    }

    #[test]
    fn test_frontier_two_pockets_mint_independent_clusters() {
        let mut grid = VoxelGrid::new(24, 10, 6, 0.2);
        fill(&mut grid, [0, 0, 0], [23, 9, 5], FREE);
        fill(&mut grid, [3, 3, 2], [4, 4, 3], UNKNOWN);
        fill(&mut grid, [18, 6, 2], [19, 7, 3], UNKNOWN);
        let mut set = FrontierSet::new(5, 10.0, None, None);
        set.integrate(&grid, Some(full_window_box(&grid)));

        assert_eq!(set.clusters().len(), 2, "expected exactly two clusters");
        let a = set.clusters()[0].clone();
        let b = set.clusters()[1].clone();
        assert_ne!(a.id, b.id, "cluster ids must be distinct");
        let cells_a: HashSet<GVox> = a.cells.iter().copied().collect();
        let cells_b: HashSet<GVox> = b.cells.iter().copied().collect();
        assert!(cells_a.is_disjoint(&cells_b), "clusters share cells");
        assert!(cells_a.iter().all(|c| c[0] <= 5), "A spilled toward B");
        assert!(cells_b.iter().all(|c| c[0] >= 17), "B spilled toward A");
        assert_flag_is_union(&set);

        fill(&mut grid, [3, 3, 2], [4, 4, 3], FREE);
        set.integrate(&grid, Some(([3, 3, 2], [4, 4, 3])));

        assert!(!set.is_alive(a.id), "carved pocket A's cluster survived");
        assert!(
            set.is_alive(b.id),
            "pocket B's cluster was collaterally killed"
        );
        assert_eq!(
            set.clusters(),
            &[b],
            "pocket B must be bit-identical (id, cells, metadata) after A's dissolution"
        );
        assert_flag_is_union(&set);
    }

    #[test]
    fn test_frontier_undersized_component_rejected_with_no_flag_leak() {
        let mut grid = VoxelGrid::new(20, 8, 4, 0.2);
        fill(&mut grid, [2, 3, 1], [5, 3, 1], FREE);
        fill(&mut grid, [12, 3, 1], [14, 3, 1], FREE);
        let mut set = FrontierSet::new(4, 10.0, None, None);
        set.integrate(&grid, Some(full_window_box(&grid)));

        assert_eq!(
            set.clusters().len(),
            1,
            "exactly the size-4 bar must mint (>= cluster_min is inclusive)"
        );
        let expected: Vec<GVox> = (2..=5).map(|x| [x, 3, 1]).collect();
        assert_eq!(sorted_cells(&set.clusters()[0]), expected);
        let expected_flags: HashSet<GVox> = expected.iter().copied().collect();
        assert_eq!(
            set.flag, expected_flags,
            "rejected component leaked flags (or minted cells are unflagged)"
        );
        assert_flag_is_union(&set);
    }

    #[test]
    fn test_frontier_bands_none_equals_wide_bands() {
        let build_grid = || {
            let mut g = VoxelGrid::new(20, 10, 6, 0.2);
            fill(&mut g, [0, 0, 0], [9, 9, 5], FREE);
            g
        };
        let mut grid = build_grid();
        let mut set_none = FrontierSet::new(25, 3.0, None, None);
        let wide = Some((-50.0_f32, 50.0_f32)); // window z spans [0, 1.2] m
        let mut set_wide = FrontierSet::new(25, 3.0, wide, wide);

        let compare = |a: &FrontierSet, b: &FrontierSet, step: &str| {
            assert_eq!(
                a.clusters(),
                b.clusters(),
                "cluster states diverged at {step}"
            );
            assert_eq!(a.next_id, b.next_id, "next_id diverged at {step}");
            assert_eq!(a.flag, b.flag, "flag sets diverged at {step}");
        };

        let box1 = Some(full_window_box(&grid));
        set_none.integrate(&grid, box1);
        set_wide.integrate(&grid, box1);
        compare(&set_none, &set_wide, "initial mint");
        assert!(!set_none.clusters().is_empty(), "fixture minted nothing");

        grid.set_voxel(9, 5, 3, OCCUPIED);
        let box2 = Some(([9, 5, 3], [9, 5, 3]));
        set_none.integrate(&grid, box2);
        set_wide.integrate(&grid, box2);
        compare(&set_none, &set_wide, "dissolve + re-grow");
        assert_flag_is_union(&set_none);
    }

    #[test]
    fn test_frontier_gain_band_gates_unknown_neighbor() {
        let mut grid = VoxelGrid::new(6, 6, 30, 0.2);
        grid.set_voxel(2, 2, 22, FREE);
        grid.set_voxel(1, 2, 22, FREE);
        grid.set_voxel(3, 2, 22, FREE);
        grid.set_voxel(2, 1, 22, FREE);
        grid.set_voxel(2, 3, 22, FREE);
        grid.set_voxel(2, 2, 21, FREE);
        let set = FrontierSet::new(1, 3.0, None, Some((0.0, 4.5)));

        assert!(
            !set.is_frontier(&grid, [2, 2, 22]),
            "out-of-gain overhead UNKNOWN (z 4.7) was accepted as evidence"
        );

        grid.set_voxel(2, 2, 21, UNKNOWN);
        assert!(
            set.is_frontier(&grid, [2, 2, 22]),
            "one in-gain UNKNOWN neighbor must suffice (existential gate) \
             even with an out-of-gain neighbor present"
        );
    }

    #[test]
    fn test_frontier_flight_band_gates_cell_z() {
        let mut grid = VoxelGrid::new(6, 6, 30, 0.2);
        let set = FrontierSet::new(1, 3.0, Some((0.0, 3.5)), Some((0.0, 4.5)));

        grid.set_voxel(2, 2, 20, FREE);
        assert!(
            !set.is_frontier(&grid, [2, 2, 20]),
            "cell above the flight band minted — the A3 livelock gate is missing"
        );

        grid.set_voxel(4, 4, 15, FREE);
        assert!(
            set.is_frontier(&grid, [4, 4, 15]),
            "in-flight cell with in-gain UNKNOWN neighbor must be frontier"
        );

        grid.set_voxel(1, 4, 17, FREE);
        grid.set_voxel(0, 4, 17, FREE);
        grid.set_voxel(2, 4, 17, FREE);
        grid.set_voxel(1, 3, 17, FREE);
        grid.set_voxel(1, 5, 17, FREE);
        grid.set_voxel(1, 4, 16, FREE);
        assert!(
            set.is_frontier(&grid, [1, 4, 17]),
            "cell at exactly the flight top must pass (closed interval), with \
             its evidencing neighbor gated by the GAIN band only"
        );
    }

    #[test]
    fn test_frontier_scrolled_in_neighbor_is_not_phantom_frontier_evidence() {
        let mut grid = mem_grid();
        fill(&mut grid, [34, 49, 24], [36, 51, 26], FREE);
        let set = FrontierSet::new(1, 3.0, None, None);

        let mut probes: Vec<GVox> = Vec::new();
        for iz in 24..=26 {
            for iy in 49..=51 {
                for ix in 33..=37 {
                    probes.push([ix, iy, iz]);
                }
            }
        }
        let interior = [35, 50, 25];
        let boundary = [36, 50, 25];

        let before: Vec<bool> = probes.iter().map(|&c| set.is_frontier(&grid, c)).collect();
        assert!(
            !set.is_frontier(&grid, interior),
            "fixture: interior must not be frontier pre-scroll"
        );
        assert!(
            set.is_frontier(&grid, boundary),
            "fixture: never-observed boundary must be frontier pre-scroll"
        );

        scroll_away_and_back_x(&mut grid);

        assert!(
            !set.is_frontier(&grid, interior),
            "explored-interior FREE became frontier after the round trip — \
             restored neighbors read as phantom UNKNOWN (EX3b fill or G4/G5 \
             accessor regression)"
        );
        assert!(
            set.is_frontier(&grid, boundary),
            "genuinely never-observed boundary lost frontier status after \
             the round trip"
        );
        let after: Vec<bool> = probes.iter().map(|&c| set.is_frontier(&grid, c)).collect();
        assert_eq!(
            before, after,
            "some probed frontier judgment changed across the scroll round \
             trip — the substrate or predicate grew scroll dependence"
        );
    }

    #[test]
    fn test_frontier_cluster_dissolves_when_reobservation_falsifies_member() {
        let mut grid = VoxelGrid::new(30, 12, 8, 0.2);
        let sensor = [0.5_f32, 1.1, 0.7];
        let box1 = grid.insert_cloud(&[2.1, 1.1, 0.7], &sensor);
        assert!(box1.is_some(), "fixture: first insert must return a box");
        let mut set = FrontierSet::new(3, 10.0, None, None);
        set.integrate(&grid, box1);

        assert_eq!(set.clusters().len(), 1);
        let old = set.clusters()[0].clone();
        let expected_old: Vec<GVox> = (2..=9).map(|x| [x, 5, 3]).collect();
        assert_eq!(sorted_cells(&old), expected_old, "phase-1 fixture drifted");

        let box2 = grid.insert_cloud(&[1.1, 1.1, 0.7], &sensor);
        assert!(box2.is_some(), "fixture: second insert must return a box");
        set.integrate(&grid, box2);

        assert!(
            !set.is_alive(old.id),
            "cluster survived a falsifying re-observation (immortal cluster)"
        );
        assert!(
            !set.flag.contains(&[5, 5, 3]),
            "falsified member left a flag behind"
        );
        assert_eq!(set.clusters().len(), 2);
        let left: Vec<GVox> = (2..=4).map(|x| [x, 5, 3]).collect();
        let right: Vec<GVox> = (6..=9).map(|x| [x, 5, 3]).collect();
        assert_eq!(sorted_cells(&set.clusters()[0]), left);
        assert_eq!(sorted_cells(&set.clusters()[1]), right);
        assert!(set.clusters().iter().all(|c| c.id != old.id));
        assert_flag_is_union(&set);

        let mut grid2 = VoxelGrid::new(30, 12, 8, 0.2);
        fill(&mut grid2, [2, 5, 3], [9, 5, 3], FREE);
        let mut set2 = FrontierSet::new(3, 10.0, None, None);
        set2.integrate(&grid2, Some(full_window_box(&grid2)));
        assert_eq!(set2.clusters().len(), 1);
        let old2 = set2.clusters()[0].clone();

        grid2.set_voxel(5, 5, 3, OCCUPIED);
        set2.integrate(&grid2, Some(([6, 5, 3], [7, 5, 3])));
        assert!(
            !set2.is_alive(old2.id),
            "falsified member one voxel outside the raw box did not \
             dissolve — validation is not running over the INFLATED box"
        );
        assert!(!set2.flag.contains(&[5, 5, 3]));
        assert!(set2
            .clusters()
            .iter()
            .all(|c| !c.cells.contains(&[5, 5, 3])));
        assert_flag_is_union(&set2);
    }

    #[test]
    fn test_frontier_partial_dissolve_conserves_survivors_and_remnant() {
        let mut grid = mem_grid();
        fill(&mut grid, [43, 50, 25], [56, 50, 25], FREE);
        let mut set = FrontierSet::new(3, 10.0, None, None);
        set.integrate(&grid, Some(full_window_box(&grid)));
        assert_eq!(set.clusters().len(), 1);
        let old = set.clusters()[0].clone();
        assert_eq!(old.cells.len(), 14, "fixture drifted");

        grid.recenter(19.0, 10.0, 5.0);
        assert_eq!(grid.origin_voxel(), [45, 0, 0], "scroll fixture drifted");
        assert_eq!(set.clusters()[0], old, "scroll alone mutated the cluster");

        // Falsify in-window member GVox [50,50,25] (window index [5,50,25]).
        grid.set_voxel(5, 50, 25, OCCUPIED);
        set.integrate(&grid, Some(([50, 50, 25], [50, 50, 25])));

        assert!(!set.is_alive(old.id), "old id must die on partial dissolve");
        assert_eq!(set.clusters().len(), 3, "remnant + two survivor clusters");

        let remnant = &set.clusters()[0];
        assert_eq!(
            sorted_cells(remnant),
            vec![[43, 50, 25], [44, 50, 25]],
            "remnant must hold exactly the out-of-window members"
        );
        assert!(
            remnant.cells.len() < 3,
            "fixture: remnant must be under cluster_min to observe the exemption"
        );
        assert_eq!(
            remnant.visits, 0,
            "remnant visits: no arrival recorded, no ledger region — 0"
        );
        // Centroid x 8.8: mean of the GVox 43/44 centres 8.7 and 8.9.
        assert!((remnant.centroid[0] - 8.8).abs() < 1e-5);
        assert!((remnant.centroid[1] - 10.1).abs() < 1e-5);
        assert!((remnant.centroid[2] - 5.1).abs() < 1e-5);
        let remnant_centers: Vec<[f32; 3]> =
            remnant.cells.iter().map(|&c| cell_center(c, 0.2)).collect();
        assert!(
            remnant_centers.contains(&remnant.approach),
            "remnant approach must be one of ITS member centers (stale metadata)"
        );

        let s1: Vec<GVox> = (45..=49).map(|x| [x, 50, 25]).collect();
        let s2: Vec<GVox> = (51..=56).map(|x| [x, 50, 25]).collect();
        assert_eq!(sorted_cells(&set.clusters()[1]), s1);
        assert_eq!(sorted_cells(&set.clusters()[2]), s2);
        let mut ids: Vec<u64> = set.clusters().iter().map(|c| c.id).collect();
        ids.push(old.id);
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 4, "ids must be fresh and distinct from the old");

        let mut reunion: Vec<GVox> = set
            .clusters()
            .iter()
            .flat_map(|c| c.cells.iter().copied())
            .collect();
        reunion.push([50, 50, 25]);
        reunion.sort_unstable();
        assert_eq!(
            reunion,
            sorted_cells(&old),
            "partial dissolve lost or duplicated managed cells"
        );
        assert_flag_is_union(&set);
    }

    #[test]
    fn test_frontier_clusters_persist_bit_identical_across_scroll_roundtrip() {
        let mut grid = mem_grid();
        fill(&mut grid, [30, 50, 25], [40, 50, 25], FREE);
        let mut set = FrontierSet::new(5, 10.0, None, None);
        set.integrate(&grid, Some(full_window_box(&grid)));
        assert_eq!(set.clusters().len(), 1);
        let snapshot = set.clusters().to_vec();
        let id = snapshot[0].id;

        set.integrate(&grid, None);
        assert_eq!(
            set.clusters(),
            &snapshot[..],
            "integrate(None) mutated state"
        );

        grid.recenter(22.0, 10.0, 5.0);
        grid.recenter(34.0, 10.0, 5.0);
        set.integrate(&grid, Some(([130, 50, 25], [132, 50, 25])));
        assert_eq!(
            set.clusters(),
            &snapshot[..],
            "a far box while scrolled away mutated the cluster \
             (out-of-window members were failed)"
        );
        assert!(set.is_alive(id));

        grid.recenter(22.0, 10.0, 5.0);
        grid.recenter(10.0, 10.0, 5.0);
        set.integrate(&grid, Some(([60, 60, 30], [62, 62, 32])));
        assert_eq!(
            set.clusters(),
            &snapshot[..],
            "a non-overlapping box after scroll-back mutated the cluster"
        );

        set.integrate(&grid, Some(([29, 49, 24], [41, 51, 26])));
        assert_eq!(
            set.clusters(),
            &snapshot[..],
            "a covering box dissolved or re-minted a still-true cluster \
             (phantom-evidence dissolution)"
        );
        assert!(set.is_alive(id), "the original id must survive validation");
        assert_flag_is_union(&set);
    }

    #[test]
    fn test_frontier_pca_split_bounds_xy_extent_and_conserves_cells() {
        let mut grid = VoxelGrid::new(40, 20, 8, 0.2);
        fill(&mut grid, [10, 10, 3], [20, 14, 3], FREE);
        fill(&mut grid, [21, 12, 3], [30, 12, 3], FREE);
        let split_xy = 1.0_f32;
        // cluster_min 60: the 65-cell component mints; its smaller split parts are min-exempt.
        let mut set = FrontierSet::new(60, split_xy, None, None);
        set.integrate(&grid, Some(full_window_box(&grid)));

        assert!(
            set.clusters().len() >= 2,
            "oversized dumbbell did not split (split_xy trigger dead)"
        );

        for cluster in set.clusters() {
            assert!(!cluster.cells.is_empty(), "empty split part");
            let n = cluster.cells.len() as f32;
            let (mut mx, mut my) = (0.0_f32, 0.0_f32);
            for &c in &cluster.cells {
                let ctr = cell_center(c, 0.2);
                mx += ctr[0];
                my += ctr[1];
            }
            mx /= n;
            my /= n;
            for &c in &cluster.cells {
                let ctr = cell_center(c, 0.2);
                let d = ((ctr[0] - mx).powi(2) + (ctr[1] - my).powi(2)).sqrt();
                assert!(
                    d <= split_xy,
                    "cluster {} still exceeds split_xy after splitting \
                     (xy-distance {d})",
                    cluster.id
                );
            }
        }

        let mut union: Vec<GVox> = set
            .clusters()
            .iter()
            .flat_map(|c| c.cells.iter().copied())
            .collect();
        union.sort_unstable();
        let mut expected: Vec<GVox> = Vec::new();
        for iy in 10..=14 {
            for ix in 10..=20 {
                expected.push([ix, iy, 3]);
            }
        }
        for ix in 21..=30 {
            expected.push([ix, 12, 3]);
        }
        expected.sort_unstable();
        assert_eq!(
            union, expected,
            "splitting lost or duplicated cells (frontier vaporization)"
        );

        let mut ids: Vec<u64> = set.clusters().iter().map(|c| c.id).collect();
        let n_parts = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), n_parts, "split parts share an id");
        assert_flag_is_union(&set);
    }

    #[test]
    fn test_frontier_integrate_is_deterministic_across_instances() {
        let mut grid = VoxelGrid::new(30, 14, 8, 0.2);
        fill(&mut grid, [3, 4, 3], [10, 4, 3], FREE);
        fill(&mut grid, [14, 8, 4], [27, 11, 4], FREE);
        let mut set_a = FrontierSet::new(4, 1.0, None, None);
        let mut set_b = FrontierSet::new(4, 1.0, None, None);

        let compare = |a: &FrontierSet, b: &FrontierSet, step: &str| {
            assert_eq!(
                a.clusters(),
                b.clusters(),
                "cluster states diverged at {step} — HashSet iteration \
                 order leaked into behavior"
            );
            assert_eq!(a.next_id, b.next_id, "next_id diverged at {step}");
            assert_eq!(a.flag, b.flag, "flag sets diverged at {step}");
        };

        let box1 = Some(full_window_box(&grid));
        set_a.integrate(&grid, box1);
        set_b.integrate(&grid, box1);
        compare(&set_a, &set_b, "step 1 (mint + split)");
        assert!(
            set_a.clusters().len() >= 3,
            "fixture: want several clusters"
        );

        set_a.integrate(&grid, None);
        set_b.integrate(&grid, None);
        compare(&set_a, &set_b, "step 2 (None)");

        grid.set_voxel(6, 4, 3, OCCUPIED);
        let box3 = Some(([6, 4, 3], [6, 4, 3]));
        set_a.integrate(&grid, box3);
        set_b.integrate(&grid, box3);
        compare(&set_a, &set_b, "step 3 (dissolution)");

        let box4 = Some(([16, 9, 4], [18, 10, 4]));
        set_a.integrate(&grid, box4);
        set_b.integrate(&grid, box4);
        compare(&set_a, &set_b, "step 4 (re-validate)");
        assert_flag_is_union(&set_a);
    }

    /// Sealed FREE slab whose only frontier evidence lies beyond the +x window edge.
    fn s35_edge_slab(grid: &mut VoxelGrid) {
        fill(grid, [88, 38, 18], [99, 51, 26], OCCUPIED);
        fill(grid, [90, 40, 20], [99, 49, 24], FREE);
    }

    #[test]
    fn test_s35_horizon_frontier_needs_never_observed_space_beyond_the_edge() {
        let mut grid = mem_grid();
        s35_edge_slab(&mut grid);
        let mut set = FrontierSet::new(25, 100.0, None, None);
        set.integrate(&grid, Some(full_window_box(&grid)));
        assert_eq!(set.clusters().len(), 1, "one horizon cluster");
        let mut want: Vec<GVox> = Vec::new();
        for iz in 20..=24 {
            for iy in 40..=49 {
                want.push([99, iy, iz]);
            }
        }
        want.sort_unstable();
        assert_eq!(
            sorted_cells(&set.clusters()[0]),
            want,
            "exactly the edge layer"
        );
        assert_flag_is_union(&set);

        let mut plain = VoxelGrid::new(100, 100, 50, 0.2);
        s35_edge_slab(&mut plain);
        let mut parent = FrontierSet::new(25, 100.0, None, None);
        parent.integrate(&plain, Some(full_window_box(&plain)));
        assert!(parent.clusters().is_empty(), "parent: no horizon evidence");

        // Slab centres z 4.1..4.9 lie outside the (0, 3) gain band.
        let mut banded = FrontierSet::new(25, 100.0, None, Some((0.0, 3.0)));
        banded.integrate(&grid, Some(full_window_box(&grid)));
        assert!(
            banded.clusters().is_empty(),
            "the gain gate binds beyond the edge"
        );

        grid.recenter(12.0, 10.0, 5.0);
        assert_eq!(grid.origin_voxel(), [10, 0, 0]);
        fill(&mut grid, [90, 40, 20], [98, 49, 24], FREE); // GVox x 100..=108
        fill(&mut grid, [99, 38, 18], [99, 51, 26], OCCUPIED); // GVox x 109
        grid.recenter(10.0, 10.0, 5.0);
        assert_eq!(grid.origin_voxel(), [0, 0, 0]);
        assert_eq!(grid.remembered_state([100, 45, 22]), Some(FREE));
        let mut after = FrontierSet::new(25, 100.0, None, None);
        after.integrate(&grid, Some(full_window_box(&grid)));
        assert!(
            after.clusters().is_empty(),
            "remembered (observed) space beyond the edge is not evidence"
        );
        set.integrate(&grid, Some(([99, 40, 20], [99, 49, 24])));
        assert!(set.clusters().is_empty(), "the horizon cluster dissolves");
        assert_flag_is_union(&set);
    }

    #[test]
    fn test_s35_horizon_cluster_persists_and_dissolves_only_under_observation() {
        let mut grid = mem_grid();
        s35_edge_slab(&mut grid);
        let mut set = FrontierSet::new(25, 100.0, None, None);
        set.integrate(&grid, Some(full_window_box(&grid)));
        let snapshot = set.clusters().to_vec();
        assert_eq!(snapshot.len(), 1);
        let id = snapshot[0].id;
        grid.recenter(-2.0, 10.0, 5.0);
        grid.recenter(-14.0, 10.0, 5.0);
        set.integrate(&grid, Some(([-110, 40, 20], [-108, 42, 22])));
        assert_eq!(set.clusters(), &snapshot[..], "scrolled away: untouched");
        grid.recenter(-2.0, 10.0, 5.0);
        grid.recenter(10.0, 10.0, 5.0);
        assert_eq!(grid.origin_voxel(), [0, 0, 0]);
        set.integrate(&grid, Some(([98, 39, 19], [99, 50, 25])));
        assert_eq!(set.clusters(), &snapshot[..], "still horizon: same id");
        grid.recenter(12.0, 10.0, 5.0);
        assert_eq!(grid.get_voxel_world([100, 45, 22]), Some(UNKNOWN));
        set.integrate(&grid, Some(([98, 39, 19], [100, 50, 25])));
        assert_eq!(
            set.clusters(),
            &snapshot[..],
            "now ordinary evidence: same id"
        );
        assert!(set.is_alive(id));
        fill(&mut grid, [90, 40, 20], [98, 49, 24], FREE);
        fill(&mut grid, [99, 38, 18], [99, 51, 26], OCCUPIED);
        set.integrate(&grid, Some(([99, 39, 19], [108, 50, 25])));
        assert!(
            !set.is_alive(id),
            "observation dissolves the horizon cluster"
        );
        assert_flag_is_union(&set);
    }

    fn two_columns() -> (VoxelGrid, FrontierSet) {
        let mut grid = VoxelGrid::new(30, 12, 8, 0.2);
        fill(&mut grid, [3, 5, 0], [3, 5, 7], FREE);
        fill(&mut grid, [20, 5, 0], [20, 5, 7], FREE);
        let mut set = FrontierSet::new(3, 10.0, None, None);
        set.integrate(&grid, Some(full_window_box(&grid)));
        assert_eq!(
            set.clusters().iter().map(|c| c.id).collect::<Vec<_>>(),
            vec![0, 1]
        );
        (grid, set)
    }

    #[test]
    fn test_unobs_residue_partition_leaves_the_live_set_and_keeps_its_flags() {
        let (_, mut set) = two_columns();
        let c0 = set.clusters()[0].clone();
        assert!(set.record_arrival(0));
        assert!(set.mark_residue(0));
        assert!(!set.mark_residue(0), "already residue");
        assert!(!set.mark_residue(99), "no such id");
        assert_eq!(
            set.clusters().iter().map(|c| c.id).collect::<Vec<_>>(),
            vec![1]
        );
        assert!(!set.is_alive(0) && set.is_residue(0) && !set.is_residue(1));
        assert!(!set.record_arrival(0), "no arrival at residue");
        let r = &set.residue()[0];
        assert_eq!((r.id, &r.cells, r.visits), (c0.id, &c0.cells, 1));
        assert!(c0.cells.iter().all(|c| set.flag.contains(c)), "flags kept");
        assert_flag_is_union(&set);
        assert!(!set.release_residue(1), "1 is live, not residue");
        assert!(set.release_residue(0));
        assert_eq!(
            set.clusters().iter().map(|c| c.id).collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert!(set.residue().is_empty() && set.is_alive(0));
        assert_flag_is_union(&set);
    }

    #[test]
    fn test_unobs_residue_cluster_is_validated_and_dissolves_like_a_live_one() {
        let (mut grid, mut set) = two_columns();
        assert!(set.mark_residue(0));
        set.integrate(&grid, Some(full_window_box(&grid)));
        assert!(set.is_residue(0), "unchanged: still residue");
        assert_eq!(
            set.clusters().iter().map(|c| c.id).collect::<Vec<_>>(),
            vec![1]
        );
        assert_flag_is_union(&set);
        grid.set_voxel(3, 5, 4, OCCUPIED);
        set.integrate(&grid, Some(([3, 5, 4], [3, 5, 4])));
        assert!(!set.is_residue(0) && !set.is_alive(0), "the id died");
        assert!(set.residue().is_empty());
        let live: Vec<Vec<GVox>> = set.clusters().iter().map(sorted_cells).collect();
        let low: Vec<GVox> = (0..=3).map(|z| [3, 5, z]).collect();
        let high: Vec<GVox> = (5..=7).map(|z| [3, 5, z]).collect();
        assert!(
            live.contains(&low) && live.contains(&high),
            "survivors live: {live:?}"
        );
        assert!(set.clusters().iter().all(|c| c.id >= 2 || c.id == 1));
        assert_flag_is_union(&set);
    }

    #[test]
    fn test_unobs_residue_partition_is_deterministic() {
        let run = || {
            let (mut grid, mut set) = two_columns();
            set.mark_residue(1);
            grid.set_voxel(20, 5, 2, OCCUPIED);
            set.integrate(&grid, Some(([20, 5, 2], [20, 5, 2])));
            set.mark_residue(set.clusters()[0].id);
            fill(&mut grid, [10, 5, 0], [10, 5, 7], FREE);
            set.integrate(&grid, Some(([10, 5, 0], [10, 5, 7])));
            set
        };
        let (a, b) = (run(), run());
        assert_eq!(a.clusters(), b.clusters());
        assert_eq!(a.residue(), b.residue());
        assert_eq!(a.next_id, b.next_id);
        assert_eq!(a.flag, b.flag);
        assert_eq!(a.residue().len(), 1);
        assert_flag_is_union(&a);
    }

    fn ledger_bar(x0: usize, x1: usize) -> (VoxelGrid, FrontierSet) {
        let mut grid = VoxelGrid::new(30, 12, 8, 0.2);
        fill(&mut grid, [x0, 5, 3], [x1, 5, 3], FREE);
        let mut set = FrontierSet::new(3, 100.0, None, None);
        set.integrate(&grid, Some(full_window_box(&grid)));
        assert_eq!(set.clusters().len(), 1, "fixture: one bar cluster");
        (grid, set)
    }

    /// Falsifies bar member x and returns the new id its survivors re-grow under.
    fn ledger_remint(grid: &mut VoxelGrid, set: &mut FrontierSet, x: usize) -> u64 {
        let old: Vec<u64> = set.clusters().iter().map(|c| c.id).collect();
        grid.set_voxel(x, 5, 3, OCCUPIED);
        set.integrate(grid, Some(([x as i32, 5, 3], [x as i32, 5, 3])));
        let new: Vec<u64> = set
            .clusters()
            .iter()
            .map(|c| c.id)
            .filter(|id| !old.contains(id))
            .collect();
        assert_eq!(new.len(), 1, "fixture: one re-mint");
        new[0]
    }

    #[test]
    fn test_ledger_retirement_reachable_in_3_arrivals_across_remint() {
        let (mut grid, mut set) = ledger_bar(2, 12);
        let mut id = set.clusters()[0].id;
        let mut seen = Vec::new();
        let first = set.clusters()[0].approach;
        for (k, x) in [3_usize, 4].into_iter().enumerate() {
            assert!(set.record_arrival(id));
            seen.push(set.clusters()[0].visits);
            id = ledger_remint(&mut grid, &mut set, x);
            assert_eq!(
                set.clusters()[0].visits,
                k as u8 + 1,
                "the re-mint {k} carries the region's count"
            );
        }
        assert!(set.record_arrival(id));
        seen.push(set.clusters()[0].visits);
        assert!(
            dist3(first, set.clusters()[0].approach) >= 0.19,
            "fixture: the approach moved"
        );
        assert_eq!(seen, vec![1, 2, 3], "1, 2, 3 across two re-mints");
        assert_eq!(set.ledger().len(), 1, "ONE region");
        assert_eq!(set.ledger()[0].visits, 3);
        assert_eq!(set.ledger()[0].anchor, set.clusters()[0].approach);
    }

    #[test]
    fn test_ledger_mint_inheritance_remnant_and_split_paths() {
        let mut grid = mem_grid();
        fill(&mut grid, [20, 50, 25], [70, 50, 25], FREE);
        let mut set = FrontierSet::new(3, 100.0, None, None);
        set.integrate(&grid, Some(full_window_box(&grid)));
        assert_eq!(set.clusters().len(), 1);
        let x = set.clusters()[0].clone();
        let anchor = x.approach;
        assert!((anchor[0] - 9.1).abs() < 1e-4, "fixture: {anchor:?}");
        assert!(set.record_arrival(x.id));
        grid.recenter(19.0, 10.0, 5.0);
        assert_eq!(grid.origin_voxel(), [45, 0, 0]);
        grid.set_voxel(60 - 45, 50, 25, OCCUPIED);
        set.integrate(&grid, Some(([60, 50, 25], [60, 50, 25])));
        assert!(!set.is_alive(x.id));
        let parts: Vec<(f32, u8)> = set
            .clusters()
            .iter()
            .map(|c| (c.approach[0], c.visits))
            .collect();
        assert_eq!(parts.len(), 3, "remnant + two survivors: {parts:?}");
        for &(ax, v) in &parts {
            let near = (ax - anchor[0]).abs() <= LEDGER_MATCH_M;
            assert_eq!(
                v,
                u8::from(near),
                "approach x {ax}: inherits iff within 1.5 m"
            );
        }
        let remnant = &set.clusters()[0];
        assert!(remnant.cells.iter().all(|c| c[0] < 45), "the remnant first");
        assert_eq!(remnant.visits, 0, "the remnant 2.6 m away: 0");
        assert!(
            parts.iter().any(|p| p.1 == 1),
            "a survivor carries the count"
        );
        assert_flag_is_union(&set);

        let mut grid = VoxelGrid::new(40, 12, 8, 0.2);
        fill(&mut grid, [10, 5, 3], [14, 5, 3], FREE);
        let mut set = FrontierSet::new(3, 1.0, None, None);
        set.integrate(&grid, Some(full_window_box(&grid)));
        assert_eq!(set.clusters().len(), 1);
        let c = set.clusters()[0].clone();
        assert!(set.record_arrival(c.id));
        fill(&mut grid, [15, 5, 3], [30, 5, 3], FREE);
        grid.set_voxel(10, 5, 3, OCCUPIED);
        set.integrate(&grid, Some(([10, 5, 3], [30, 5, 3])));
        assert!(!set.is_alive(c.id));
        assert!(set.clusters().len() >= 2, "the component split");
        let (mut near, mut far) = (0, 0);
        for p in set.clusters() {
            let within = dist3(p.approach, c.approach) <= LEDGER_MATCH_M;
            assert_eq!(p.visits, u8::from(within), "part at {:?}", p.approach);
            if within {
                near += 1;
            } else {
                far += 1;
            }
        }
        assert!(near >= 1 && far >= 1, "parts of both kinds: {near} / {far}");
        assert_flag_is_union(&set);
    }

    #[test]
    fn test_ledger_match_radius_1p5_m_boundary() {
        let mut set = FrontierSet::new(3, 100.0, None, None);
        set.ledger.push_back(LedgerEntry {
            anchor: [0.0, 0.0, 0.0],
            visits: 2,
        });
        set.stall_ledger.push_back(StallEntry {
            anchor: [0.0, 0.0, 0.0],
            stalls: 1,
            ranks: 4,
        });
        for p in [[1.5_f32, 0.0, 0.0], [0.0, -1.5, 0.0], [0.0, 0.0, 1.5]] {
            assert_eq!(set.region_visits(p), 2, "{p:?}: inclusive");
            assert_eq!(set.region_stalls(p), 1, "{p:?}: inclusive");
            assert_eq!(set.region_stall_ranks(p), 4, "{p:?}: inclusive");
        }
        for p in [[1.501_f32, 0.0, 0.0], [0.0, 0.0, -1.501]] {
            assert_eq!(set.region_visits(p), 0, "{p:?}: beyond");
            assert_eq!(set.region_stalls(p), 0, "{p:?}: beyond");
            assert_eq!(set.region_stall_ranks(p), 0, "{p:?}: beyond");
        }
        // Within 1.5 m in xy, beyond it in 3D.
        assert_eq!(set.region_visits([1.2, 0.0, 1.0]), 0, "3D, not xy");
        assert_eq!(set.region_stalls([1.2, 0.0, 1.0]), 0, "3D, not xy");
        let mut only_stall = FrontierSet::new(3, 100.0, None, None);
        only_stall.stall_ledger.push_back(StallEntry {
            anchor: [0.0, 0.0, 0.0],
            stalls: 3,
            ranks: 0,
        });
        assert_eq!(only_stall.region_visits([0.0, 0.0, 0.0]), 0);
        let mut only_arrival = FrontierSet::new(3, 100.0, None, None);
        only_arrival.ledger.push_back(LedgerEntry {
            anchor: [0.0, 0.0, 0.0],
            visits: 3,
        });
        assert_eq!(only_arrival.region_stalls([0.0, 0.0, 0.0]), 0);
        for (dx, want) in [(1.4_f32, 2_u8), (1.6, 0)] {
            let mut grid = VoxelGrid::new(30, 12, 8, 0.2);
            fill(&mut grid, [2, 5, 3], [12, 5, 3], FREE);
            let mut set = FrontierSet::new(3, 100.0, None, None);
            set.ledger.push_back(LedgerEntry {
                anchor: [1.5 + dx, 1.1, 0.7],
                visits: 2,
            });
            set.integrate(&grid, Some(full_window_box(&grid)));
            let c = &set.clusters()[0];
            assert!(
                (c.approach[0] - 1.5).abs() < 1e-4,
                "fixture: {:?}",
                c.approach
            );
            assert_eq!(c.visits, want, "an entry {dx} m from the approach");
        }
        let mut set = FrontierSet::new(3, 100.0, None, None);
        let at = |id: u64, approach: [f32; 3]| FrontierCluster {
            id,
            cells: vec![[id as i32, 0, 0]],
            centroid: approach,
            aabb: (approach, approach),
            approach,
            visits: 0,
        };
        set.clusters.push(at(1, [0.0, 0.0, 0.0]));
        set.clusters.push(at(2, [1.5, 0.0, 0.0]));
        set.clusters.push(at(3, [0.0, 1.501, 0.0]));
        set.clusters.push(at(4, [0.0, 0.0, -1.6]));
        for _ in 0..3 {
            assert!(set.record_arrival(1));
        }
        let visits: Vec<u8> = set.clusters().iter().map(|c| c.visits).collect();
        assert_eq!(
            visits,
            vec![3, 3, 0, 0],
            "written back at exactly 1.5 m, never at 1.501 m or 1.6 m"
        );
        assert_eq!(set.ledger().len(), 1);
    }

    #[test]
    fn test_ledger_cap_256_fifo() {
        let mut set = FrontierSet::new(3, 100.0, None, None);
        let at = |k: usize| [3.0 * k as f32, 0.0, 0.0];
        for k in 0..=LEDGER_CAP {
            set.record_region(at(k), 1);
            assert_eq!(set.record_stall(at(k)), 1);
        }
        assert_eq!(set.ledger().len(), LEDGER_CAP);
        assert_eq!(set.stall_ledger().len(), LEDGER_CAP);
        assert_eq!(set.region_visits(at(0)), 0, "the first-inserted dropped");
        assert_eq!(set.region_stalls(at(0)), 0, "the first-inserted dropped");
        assert_eq!(set.region_visits(at(1)), 1, "the second kept");
        assert_eq!(set.region_stalls(at(1)), 1, "the second kept");
        assert_eq!(set.ledger()[0].anchor, at(1));
        assert_eq!(set.stall_ledger()[0].anchor, at(1));
        let moved = [3.5_f32, 0.0, 0.0];
        set.record_region(moved, 2);
        assert_eq!(set.record_stall(moved), 2);
        assert_eq!(set.ledger().len(), LEDGER_CAP);
        assert_eq!(set.ledger()[0].anchor, moved, "updated in place");
        assert_eq!(set.ledger()[0].visits, 2);
        assert_eq!(set.stall_ledger()[0].anchor, moved, "updated in place");
        assert_eq!(set.stall_ledger()[0].stalls, 2);
        set.record_region([-50.0, 0.0, 0.0], 1);
        assert_eq!(set.record_stall([-50.0, 0.0, 0.0]), 1);
        assert_eq!(set.ledger().len(), LEDGER_CAP);
        assert_eq!(set.stall_ledger().len(), LEDGER_CAP);
        assert_eq!(set.region_visits(moved), 0, "FIFO by insertion");
        assert_eq!(set.region_stalls(moved), 0, "FIFO by insertion");
        assert_eq!(set.region_visits(at(2)), 1);
        assert_eq!(set.region_stalls(at(2)), 1);
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self, n: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 33) as usize) % n.max(1)
        }
    }

    #[test]
    fn test_ledger_write_back_parity_and_determinism() {
        let (mut carried, mut written) = (0, 0);
        let mut stalls_in_arrival_regions = 0;
        for seed in 0..40_u64 {
            let mut rng = Lcg(seed.wrapping_mul(0x9E37_79B9) ^ 0x5339);
            let mut grid = VoxelGrid::new(40, 30, 8, 0.2);
            for _ in 0..(2 + rng.next(4)) {
                let x0 = 2 + rng.next(30);
                let y0 = 2 + rng.next(22);
                let z = 2 + rng.next(4);
                let (lx, ly) = (1 + rng.next(8), rng.next(3));
                fill(
                    &mut grid,
                    [x0, y0, z],
                    [(x0 + lx).min(39), (y0 + ly).min(29), z],
                    FREE,
                );
            }
            let mut a = FrontierSet::new(3, 1.0, None, None);
            let mut b = FrontierSet::new(3, 1.0, None, None);
            a.integrate(&grid, Some(full_window_box(&grid)));
            b.integrate(&grid, Some(full_window_box(&grid)));
            let mut falsified: Vec<GVox> = Vec::new();
            for _ in 0..60 {
                if a.clusters().is_empty() {
                    break;
                }
                let before: Vec<(u64, u8)> =
                    a.clusters().iter().map(|c| (c.id, c.visits)).collect();
                let pick = rng.next(a.clusters().len());
                let c = a.clusters()[pick].clone();
                match rng.next(4) {
                    0 => {
                        assert!(a.record_arrival(c.id) && b.record_arrival(c.id));
                        let v = a.clusters()[pick].visits;
                        let e = a
                            .ledger()
                            .iter()
                            .find(|e| e.anchor == c.approach)
                            .expect("the entry at the approach");
                        assert_eq!(e.visits, v, "the arrived cluster reads the entry");
                        assert!(v > c.visits, "an arrival raises the count");
                        for o in a.clusters() {
                            if dist3(o.approach, c.approach) <= LEDGER_MATCH_M {
                                assert!(o.visits >= v, "the region written back");
                                if o.id != c.id && before.iter().any(|&(i, w)| i == o.id && w < v) {
                                    written += 1;
                                }
                            }
                        }
                    }
                    1 | 2 => {
                        let cell = if falsified.is_empty() || rng.next(2) == 0 {
                            let cell = c.cells[rng.next(c.cells.len())];
                            grid.set_voxel(
                                cell[0] as usize,
                                cell[1] as usize,
                                cell[2] as usize,
                                OCCUPIED,
                            );
                            falsified.push(cell);
                            cell
                        } else {
                            let cell = falsified.swap_remove(rng.next(falsified.len()));
                            grid.set_voxel(
                                cell[0] as usize,
                                cell[1] as usize,
                                cell[2] as usize,
                                FREE,
                            );
                            cell
                        };
                        a.integrate(&grid, Some((cell, cell)));
                        b.integrate(&grid, Some((cell, cell)));
                        carried += a
                            .clusters()
                            .iter()
                            .filter(|n| n.visits > 0 && !before.iter().any(|&(i, _)| i == n.id))
                            .count();
                    }
                    _ => {
                        let arrivals = a.ledger().clone();
                        if a.region_visits(c.approach) > 0 {
                            stalls_in_arrival_regions += 1;
                        }
                        let n = a.record_stall(c.approach);
                        assert_eq!(b.record_stall(c.approach), n);
                        assert!(n >= 1);
                        let after: Vec<(u64, u8)> =
                            a.clusters().iter().map(|c| (c.id, c.visits)).collect();
                        assert_eq!(after, before, "a stall changes no visits");
                        assert_eq!(a.ledger(), &arrivals, "nor any arrival entry");
                    }
                }
                for o in a.clusters() {
                    assert!(
                        o.visits >= a.region_visits(o.approach),
                        "seed {seed}: cluster {} reads {} < the ledger's {}",
                        o.id,
                        o.visits,
                        a.region_visits(o.approach)
                    );
                }
                assert!(a.ledger().len() <= LEDGER_CAP);
                assert!(a.stall_ledger().len() <= LEDGER_CAP);
                assert_eq!(a.clusters(), b.clusters(), "seed {seed}: deterministic");
                assert_eq!(a.ledger(), b.ledger(), "seed {seed}: deterministic");
                assert_eq!(
                    a.stall_ledger(),
                    b.stall_ledger(),
                    "seed {seed}: deterministic"
                );
                assert_flag_is_union(&a);
            }
        }
        assert!(carried > 0, "non-vacuous: a re-mint carried a count");
        assert!(written > 0, "non-vacuous: a neighbour was written back");
        assert!(
            stalls_in_arrival_regions > 0,
            "non-vacuous: a stall inside an arrival region"
        );
    }

    #[test]
    fn test_ledger_region_stalls_count_across_remints_and_clear() {
        let (mut grid, mut set) = ledger_bar(2, 12);
        let a = set.clusters()[0].approach;
        assert!(set.record_arrival(set.clusters()[0].id));
        assert_eq!(set.record_stall(a), 1);
        let _ = ledger_remint(&mut grid, &mut set, 3);
        let a2 = set.clusters()[0].approach;
        assert_ne!(a, a2, "fixture: the approach moved");
        assert_eq!(set.record_stall(a2), 2, "counted across the re-mint");
        assert_eq!(set.region_stalls(a), 2);
        assert_eq!(set.stall_ledger().len(), 1, "one stall region");
        assert_eq!(set.stall_ledger()[0].anchor, a2, "the anchor follows");
        assert_eq!(set.clusters()[0].visits, 1, "a stall is no arrival");
        assert_eq!(set.region_visits(a2), 1);
        assert_eq!(set.ledger()[0].anchor, a, "the arrival anchor stays");
        assert_eq!(set.clear_stalls(a2, 3), 1, "an arrival clears the stalls");
        assert_eq!(set.region_stalls(a2), 0);
        let left = [a2[0] - 1.0, a2[1], a2[2]];
        let right = [a2[0] + 1.0, a2[1], a2[2]];
        let far = [a2[0] + 3.0, a2[1], a2[2]];
        assert_eq!(set.record_stall(left), 1);
        assert_eq!(set.record_stall(right), 1, "a second entry (2.0 m away)");
        assert_eq!(set.record_stall(far), 1);
        assert_eq!(set.stall_ledger().len(), 3);
        assert_eq!(set.region_stalls(a2), 1);
        assert_eq!(set.clear_stalls(a2, 3), 2, "every entry of the region");
        assert_eq!(set.region_stalls(far), 1, "never one beyond 1.5 m");
        let mut cap = FrontierSet::new(3, 100.0, None, None);
        let p = [5.0_f32, 0.0, 0.0];
        for k in 1..=3 {
            assert_eq!(cap.record_stall(p), k);
        }
        let q = [p[0] + 3.0, 0.0, 0.0];
        assert_eq!(cap.record_stall(q), 1, "an uncapped region");
        assert_eq!(cap.clear_stalls(p, 3), 0, "a capped region is kept");
        assert_eq!(cap.region_stalls(p), 3);
        let near = [p[0] + 0.4, 0.0, 0.0];
        let ranked = cap.rank_stall_regions(&[p, near, q], 3);
        assert_eq!(ranked.len(), 1, "the capped entry only, once: {ranked:?}");
        assert_eq!((ranked[0].anchor, ranked[0].ranks), (p, 1));
        assert!(cap
            .rank_stall_regions(&[[p[0] - 1.6, 0.0, 0.0]], 3)
            .is_empty());
        assert_eq!(cap.region_stall_ranks(p), 1);
        assert_eq!(cap.region_stall_ranks(q), 0);
        assert_eq!(cap.record_stall(near), 4);
        assert_eq!(
            cap.region_stall_ranks(near),
            1,
            "a stall keeps the ranks counted"
        );
        assert!(
            cap.ledger().is_empty(),
            "stalls never make an arrival region"
        );
    }

    #[test]
    fn test_ledger_a_stall_never_moves_an_arrival_region() {
        let mut grid = VoxelGrid::new(60, 12, 8, 0.2);
        fill(&mut grid, [9, 5, 3], [13, 5, 3], FREE);
        fill(&mut grid, [17, 5, 3], [19, 5, 3], FREE);
        fill(&mut grid, [24, 5, 3], [26, 5, 3], FREE);
        let mut set = FrontierSet::new(3, 100.0, None, None);
        set.integrate(&grid, Some(full_window_box(&grid)));
        let c: Vec<FrontierCluster> = set.clusters().to_vec();
        assert_eq!(c.len(), 3, "fixture: three bars");
        let (a, y, z) = (&c[0], &c[1], &c[2]);
        assert!((dist3(a.approach, y.approach) - 1.4).abs() < 1e-4);
        assert!((dist3(a.approach, z.approach) - 2.8).abs() < 1e-4);
        assert!(set.record_arrival(a.id));
        assert!(set.record_arrival(a.id));
        let counts =
            |s: &FrontierSet| -> Vec<u8> { s.clusters().iter().map(|k| k.visits).collect() };
        assert_eq!(counts(&set), vec![2, 2, 0], "A 2, Y written back, Z 0");
        assert_eq!(set.record_stall(y.approach), 1);
        assert_eq!(counts(&set), vec![2, 2, 0], "a stall writes no count");
        assert_eq!(
            set.ledger().iter().copied().collect::<Vec<_>>(),
            vec![LedgerEntry {
                anchor: a.approach,
                visits: 2
            }],
            "the arrival region stays at A"
        );
        assert_eq!(set.stall_ledger()[0].anchor, y.approach);
        grid.set_voxel(13, 5, 3, OCCUPIED);
        set.integrate(&grid, Some(([13, 5, 3], [13, 5, 3])));
        let a2 = set
            .clusters()
            .iter()
            .find(|k| k.cells.iter().any(|g| g[0] == 10))
            .expect("A re-minted")
            .clone();
        assert_ne!(a2.id, a.id);
        assert!(dist3(a2.approach, y.approach) > 1.5, "{:?}", a2.approach);
        assert_eq!(a2.visits, 2, "the re-mint keeps its region's 2");
        assert_eq!(
            set.clusters()
                .iter()
                .find(|k| k.id == z.id)
                .expect("Z")
                .visits,
            0
        );
    }

    #[test]
    fn test_ledger_a_residue_cluster_is_not_a_ledger_region() {
        let mut grid = VoxelGrid::new(30, 12, 8, 0.2);
        fill(&mut grid, [3, 5, 0], [3, 5, 7], FREE);
        fill(&mut grid, [8, 5, 0], [8, 5, 7], FREE);
        let mut set = FrontierSet::new(3, 10.0, None, None);
        set.integrate(&grid, Some(full_window_box(&grid)));
        let ids: Vec<u64> = set.clusters().iter().map(|c| c.id).collect();
        assert_eq!(ids.len(), 2);
        let (a, b) = (ids[0], ids[1]);
        assert!(dist3(set.clusters()[0].approach, set.clusters()[1].approach) <= LEDGER_MATCH_M);
        assert!(set.mark_residue(a));
        assert!(!set.record_arrival(a), "no arrival on residue");
        assert!(set.ledger().is_empty(), "no region from residue");
        assert!(set.record_arrival(b));
        assert_eq!(set.ledger().len(), 1);
        assert_eq!(set.residue()[0].visits, 0, "residue is never written back");
        assert!(set.release_residue(a));
        let ra = set
            .clusters()
            .iter()
            .find(|c| c.id == a)
            .expect("live again");
        assert_eq!(ra.visits, 1, "released into its region's count");
        assert_flag_is_union(&set);
    }

    #[test]
    fn test_skin_v_unseen_marks_ride_re_mints_and_clear_on_an_arrival_there_only() {
        let (mut grid, mut set) = ledger_bar(2, 12);
        let a = set.clusters()[0].approach;
        assert!(!set.region_unseen(a), "nothing marked");
        assert_eq!(set.record_stall(a), 1);
        assert!(set.record_arrival(set.clusters()[0].id));
        assert!(!set.region_unseen(a), "a stall or an arrival is no mark");
        assert!(set.record_unseen(a));
        assert!(set.region_unseen(a));
        for d in [[1.5_f32, 0.0, 0.0], [0.0, -1.5, 0.0], [0.0, 0.0, 1.5]] {
            assert!(
                set.region_unseen([a[0] + d[0], a[1] + d[1], a[2] + d[2]]),
                "{d:?}: inclusive"
            );
        }
        for d in [[1.501_f32, 0.0, 0.0], [0.0, 0.0, -1.501], [1.2, 0.0, 1.0]] {
            assert!(
                !set.region_unseen([a[0] + d[0], a[1] + d[1], a[2] + d[2]]),
                "{d:?}: beyond (3D)"
            );
        }
        assert_eq!(set.region_stalls(a), 1, "a mark is no stall");
        assert_eq!(set.region_visits(a), 1, "a mark is no arrival");
        let _ = ledger_remint(&mut grid, &mut set, 3);
        let a2 = set.clusters()[0].approach;
        assert_ne!(a, a2, "fixture: the approach moved");
        assert!(set.region_unseen(a2), "the re-mint is marked: one region");
        assert!(set.record_unseen(a2));
        assert_eq!(set.unseen_ledger().len(), 1, "one unseen region");
        assert_eq!(set.unseen_ledger()[0], a2, "the anchor follows");
        assert_eq!(set.clear_unseen(a2), 1, "an arrival there clears it");
        assert!(!set.region_unseen(a2) && !set.region_unseen(a));
        let left = [a2[0] - 1.0, a2[1], a2[2]];
        let right = [a2[0] + 1.0, a2[1], a2[2]];
        let far = [a2[0] + 3.0, a2[1], a2[2]];
        for p in [left, right, far] {
            assert!(set.record_unseen(p));
        }
        assert_eq!(set.unseen_ledger().len(), 3);
        assert_eq!(
            set.clear_unseen([a2[0], a2[1] + 2.0, a2[2]]),
            0,
            "beyond 1.5 m of each"
        );
        assert_eq!(set.clear_unseen(a2), 2, "every entry of the region");
        assert!(set.region_unseen(far), "never one beyond 1.5 m");
        assert_eq!(set.unseen_ledger().len(), 1);
    }

    #[test]
    fn test_skin_v_a_chain_of_unseen_dwells_moves_one_mark_to_the_latest() {
        let (_, mut set) = ledger_bar(2, 12);
        let a = set.clusters()[0].approach;
        let at = |dx: f32| [a[0] + dx, a[1], a[2]];
        for dx in [0.0, 1.4, 2.8] {
            assert!(set.record_unseen(at(dx)));
        }
        assert_eq!(set.unseen_ledger().len(), 1, "one entry");
        assert_eq!(set.unseen_ledger()[0], at(2.8), "anchored at the last");
        assert!(set.region_unseen(at(2.8)) && set.region_unseen(at(1.4)));
        assert!(
            !set.region_unseen(at(0.0)),
            "the first dwell's region: unmarked, no arrival recorded there"
        );
        assert!(set.record_unseen(at(4.31)), "beyond 1.5 m of the anchor");
        assert_eq!(set.unseen_ledger().len(), 2, "its own entry");
        assert!(set.region_unseen(at(2.8)) && set.region_unseen(at(4.31)));
    }
}
