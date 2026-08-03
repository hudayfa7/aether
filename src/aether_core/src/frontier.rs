// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashSet, VecDeque};

use crate::voxel_grid::{DirtyBox, VoxelGrid, FREE, UNKNOWN};

pub type GVox = [i32; 3];

#[derive(Clone, PartialEq, Debug)]
pub struct FrontierCluster {
    pub id: u64,
    pub cells: Vec<GVox>,
    pub centroid: [f32; 3],
    pub aabb: ([f32; 3], [f32; 3]),
    pub approach: [f32; 3],
    pub visits: u8,
}

pub struct FrontierSet {
    clusters: Vec<FrontierCluster>,
    flag: HashSet<GVox>,
    next_id: u64,
    cluster_min: usize,
    split_xy: f32,
    flight_band: Option<(f32, f32)>,
    gain_band: Option<(f32, f32)>,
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
            flag: HashSet::new(),
            next_id: 0,
            cluster_min,
            split_xy,
            flight_band,
            gain_band,
        }
    }

    pub fn clusters(&self) -> &[FrontierCluster] {
        &self.clusters
    }

    pub fn is_alive(&self, id: u64) -> bool {
        self.clusters.iter().any(|c| c.id == id)
    }

    pub fn record_arrival(&mut self, id: u64) -> bool {
        match self.clusters.iter_mut().find(|c| c.id == id) {
            Some(cluster) => {
                cluster.visits = cluster.visits.saturating_add(1);
                true
            }
            None => false,
        }
    }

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
            if grid.get_voxel_world(n) != Some(UNKNOWN) {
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
        let mut kept: Vec<FrontierCluster> = Vec::with_capacity(prior.len());
        let mut remnants: Vec<Vec<GVox>> = Vec::new();
        for cluster in prior {
            let any_failed = cluster
                .cells
                .iter()
                .any(|&c| cell_in_box(c, lo, hi) && !self.is_frontier(grid, c));
            if !any_failed {
                kept.push(cluster);
                continue;
            }
            let mut remnant_cells: Vec<GVox> = Vec::new();
            for c in cluster.cells {
                if grid.get_voxel_world(c).is_none() {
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
        self.clusters.push(FrontierCluster {
            id,
            cells,
            centroid,
            aabb: (lo, hi),
            approach,
            visits: 0,
        });
    }
}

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
        return None;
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
        for cluster in &set.clusters {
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
        let wide = Some((-50.0_f32, 50.0_f32));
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
        assert_eq!(remnant.visits, 0, "remnant visits must reset to 0");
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
}
