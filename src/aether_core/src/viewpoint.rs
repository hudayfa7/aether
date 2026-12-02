// SPDX-License-Identifier: Apache-2.0
// Viewpoint ranking for a frontier cluster whose approach point is unreachable.
// A viewpoint is a free, shell-clear cell 1-4 m from the centroid seeing half the members.

use crate::frontier::GVox;
use crate::voxel_grid::{CorridorReach, VoxelGrid, FREE};

/// Annulus a viewpoint is sampled in: horizontal metres from the centroid, inclusive.
pub(crate) const VIEW_MIN_M: f32 = 1.0;
pub(crate) const VIEW_MAX_M: f32 = 4.0;
pub(crate) const VIEW_STEP_CELLS: i32 = 2;
pub(crate) const VIEW_POINTS_MAX: usize = 32;
pub(crate) const VIEW_SAMPLE_MEMBERS: usize = 16;
pub(crate) const VIEW_MAX_RANGE_M: f32 = 6.0;
/// Half vertical field of view, degrees; the vehicle's pitch is not credited.
#[cfg(test)]
pub(crate) const VIEW_VFOV_HALF_DEG: f32 = 29.0;
/// tan(VIEW_VFOV_HALF_DEG), so the FOV test needs no per-ray atan2; a test pins it.
const VIEW_VFOV_TAN: f32 = 0.554_309_05;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Viewpoint {
    pub(crate) pos: [f32; 3],
    pub(crate) cell: GVox,
    pub(crate) seen: u32,
    pub(crate) sampled: u32,
    /// Horizontal distance from the centroid, metres.
    pub(crate) dist: f32,
    pub(crate) index: usize,
}

impl Viewpoint {
    pub(crate) fn high(&self) -> bool {
        4 * self.seen >= 3 * self.sampled
    }

    #[cfg(test)]
    pub(crate) fn kept(&self) -> bool {
        self.sampled > 0 && 2 * self.seen >= self.sampled
    }
}

fn cell_of(p: [f32; 3], res: f32) -> GVox {
    [0, 1, 2].map(|k| (p[k] / res).floor() as i32)
}

fn centre_of(c: GVox, res: f32) -> [f32; 3] {
    [0, 1, 2].map(|k| (c[k] as f32 + 0.5) * res)
}

pub(crate) fn sample_members(cells: &[GVox]) -> Vec<GVox> {
    let n = cells.len();
    if n <= VIEW_SAMPLE_MEMBERS {
        return cells.to_vec();
    }
    (0..VIEW_SAMPLE_MEMBERS)
        .map(|i| cells[i * n / VIEW_SAMPLE_MEMBERS])
        .collect()
}

pub(crate) fn member_visible(grid: &VoxelGrid, from: GVox, to: GVox, reach: CorridorReach) -> bool {
    member_in_view(grid.resolution(), from, to) && grid.view_ray_clear(from, to, reach)
}

fn member_in_view(res: f32, from: GVox, to: GVox) -> bool {
    let (a, b) = (centre_of(from, res), centre_of(to, res));
    let (dx, dy, dz) = (b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    let horiz2 = dx * dx + dy * dy;
    if horiz2 + dz * dz > VIEW_MAX_RANGE_M * VIEW_MAX_RANGE_M {
        return false;
    }
    // Squared tan comparison avoids dividing by horiz; a purely vertical offset is outside.
    dz * dz <= VIEW_VFOV_TAN * VIEW_VFOV_TAN * horiz2
}

pub(crate) fn view_score_by(
    res: f32,
    cell: GVox,
    members: &[GVox],
    mut occupied: impl FnMut(GVox) -> bool,
) -> u32 {
    members
        .iter()
        .filter(|&&m| {
            member_in_view(res, cell, m)
                && crate::voxel_grid::view_ray_clear_by(cell, m, &mut occupied)
        })
        .count() as u32
}

/// Members a pose must see to pass the visibility bar: at least half.
pub(crate) fn bar_need(n: usize) -> usize {
    n.div_ceil(2)
}

pub(crate) fn view_score(
    grid: &VoxelGrid,
    cell: GVox,
    members: &[GVox],
    reach: CorridorReach,
) -> u32 {
    members
        .iter()
        .filter(|&&m| member_visible(grid, cell, m, reach))
        .count() as u32
}

#[cfg(test)]
fn kept_score(grid: &VoxelGrid, cell: GVox, members: &[GVox], reach: CorridorReach) -> Option<u32> {
    score_at_least(grid, cell, members, reach, bar_need(members.len()))
}

pub(crate) fn goal_sees(
    grid: &VoxelGrid,
    cell: GVox,
    members: &[GVox],
    reach: CorridorReach,
) -> Option<u32> {
    if members.is_empty() {
        return None;
    }
    score_at_least(grid, cell, members, reach, bar_need(members.len()))
}

/// `facing` is (yaw, half horizontal FOV) in radians; `None` skips the horizontal gate.
pub(crate) fn sees_any(
    grid: &VoxelGrid,
    cell: GVox,
    members: &[GVox],
    reach: CorridorReach,
    facing: Option<(f32, f32)>,
) -> bool {
    let res = grid.resolution();
    let from = centre_of(cell, res);
    members.iter().any(|&m| {
        facing.is_none_or(|(yaw, half)| {
            let to = centre_of(m, res);
            let bearing = (to[1] - from[1]).atan2(to[0] - from[0]);
            let off = (bearing - yaw).rem_euclid(std::f32::consts::TAU);
            off.min(std::f32::consts::TAU - off) <= half
        }) && member_visible(grid, cell, m, reach)
    })
}

fn score_at_least(
    grid: &VoxelGrid,
    cell: GVox,
    members: &[GVox],
    reach: CorridorReach,
    need: usize,
) -> Option<u32> {
    let n = members.len();
    let max_misses = n.saturating_sub(need);
    let mut misses = 0;
    for &m in members {
        if !member_visible(grid, cell, m, reach) {
            misses += 1;
            if misses > max_misses {
                return None;
            }
        }
    }
    Some((n - misses) as u32)
}

struct Candidate {
    cell: GVox,
    pos: [f32; 3],
    dist: f32,
    index: usize,
}

fn candidates(
    centroid: [f32; 3],
    grid: &VoxelGrid,
    clearance_cells: u32,
    reach: CorridorReach,
    flight_band: Option<(f32, f32)>,
) -> Vec<Candidate> {
    let res = grid.resolution();
    let c = cell_of(centroid, res);
    let span = (VIEW_MAX_M / res).ceil() as i32 + 1;
    let mut out = Vec::new();
    let mut index = 0;
    for dy in (-span..=span).step_by(VIEW_STEP_CELLS as usize) {
        for dx in (-span..=span).step_by(VIEW_STEP_CELLS as usize) {
            let cell = [c[0] + dx, c[1] + dy, c[2]];
            let pos = centre_of(cell, res);
            let dist = (pos[0] - centroid[0]).hypot(pos[1] - centroid[1]);
            if !(VIEW_MIN_M..=VIEW_MAX_M).contains(&dist) {
                continue;
            }
            index += 1;
            if let Some((lo, hi)) = flight_band {
                if !(lo..=hi).contains(&pos[2]) {
                    continue;
                }
            }
            let state = match reach {
                CorridorReach::Window => grid.get_voxel_world(cell),
                CorridorReach::Remembered => grid.remembered_state(cell),
            };
            if state != Some(FREE) || grid.occupied_within(cell, clearance_cells, reach) {
                continue;
            }
            out.push(Candidate {
                cell,
                pos,
                dist,
                index,
            });
        }
    }
    out
}

pub(crate) fn candidate_positions(
    centroid: [f32; 3],
    grid: &VoxelGrid,
    clearance_cells: u32,
    reach: CorridorReach,
    flight_band: Option<(f32, f32)>,
) -> Vec<[f32; 3]> {
    if !centroid.iter().all(|v| v.is_finite()) {
        return Vec::new();
    }
    candidates(centroid, grid, clearance_cells, reach, flight_band)
        .into_iter()
        .map(|k| k.pos)
        .collect()
}

#[cfg(test)]
pub(crate) fn viewpoints(
    centroid: [f32; 3],
    cells: &[GVox],
    grid: &VoxelGrid,
    clearance_cells: u32,
    reach: CorridorReach,
    flight_band: Option<(f32, f32)>,
) -> Vec<Viewpoint> {
    let members = sample_members(cells);
    let sampled = members.len() as u32;
    if sampled == 0 || !centroid.iter().all(|v| v.is_finite()) {
        return Vec::new();
    }
    let mut out: Vec<Viewpoint> = candidates(centroid, grid, clearance_cells, reach, flight_band)
        .into_iter()
        .filter_map(|k| {
            kept_score(grid, k.cell, &members, reach).map(|seen| Viewpoint {
                pos: k.pos,
                cell: k.cell,
                seen,
                sampled,
                dist: k.dist,
                index: k.index,
            })
        })
        .collect();
    out.sort_by(|a, b| {
        b.seen
            .cmp(&a.seen)
            .then(a.dist.total_cmp(&b.dist))
            .then(a.index.cmp(&b.index))
    });
    out
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tried_viewpoints(
    centroid: [f32; 3],
    cells: &[GVox],
    grid: &VoxelGrid,
    clearance_cells: u32,
    reach: CorridorReach,
    flight_band: Option<(f32, f32)>,
    near: impl Fn([f32; 3]) -> f32,
    accept: impl Fn([f32; 3]) -> bool,
    max: usize,
) -> Vec<Viewpoint> {
    let members = sample_members(cells);
    let sampled = members.len() as u32;
    if sampled == 0 || max == 0 || !centroid.iter().all(|v| v.is_finite()) {
        return Vec::new();
    }
    let mut keyed: Vec<(f32, Candidate)> =
        candidates(centroid, grid, clearance_cells, reach, flight_band)
            .into_iter()
            .filter(|k| accept(k.pos))
            .map(|k| (near(k.pos), k))
            .collect();
    keyed.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.index.cmp(&b.1.index)));
    let (mut high, mut low): (Vec<Viewpoint>, Vec<Viewpoint>) = (Vec::new(), Vec::new());
    // With the low band full, only a high-band candidate can still be tried.
    let need_high = (3 * members.len()).div_ceil(4);
    for (_, k) in keyed {
        let need = if low.len() < max {
            bar_need(members.len())
        } else {
            need_high
        };
        let Some(seen) = score_at_least(grid, k.cell, &members, reach, need) else {
            continue;
        };
        let v = Viewpoint {
            pos: k.pos,
            cell: k.cell,
            seen,
            sampled,
            dist: k.dist,
            index: k.index,
        };
        if v.high() {
            high.push(v);
            if high.len() == max {
                break;
            }
        } else if low.len() < max {
            low.push(v);
        }
    }
    high.extend(low);
    high.truncate(max);
    high
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel_grid::{OCCUPIED, UNKNOWN};

    fn free_world(dims: [usize; 3]) -> VoxelGrid {
        let mut g = VoxelGrid::new(dims[0], dims[1], dims[2], 0.2);
        g.set_origin(0.0, 0.0, 0.0);
        for x in 0..dims[0] {
            for y in 0..dims[1] {
                for z in 0..dims[2] {
                    g.set_voxel(x, y, z, FREE);
                }
            }
        }
        g
    }

    fn set_box(g: &mut VoxelGrid, lo: [usize; 3], hi: [usize; 3], s: u8) {
        for x in lo[0]..=hi[0] {
            for y in lo[1]..=hi[1] {
                for z in lo[2]..=hi[2] {
                    g.set_voxel(x, y, z, s);
                }
            }
        }
    }

    fn sheet(x: i32, y0: i32, y1: i32, z0: i32, z1: i32) -> Vec<GVox> {
        let mut v = Vec::new();
        for z in z0..=z1 {
            for y in y0..=y1 {
                v.push([x, y, z]);
            }
        }
        v
    }

    fn centroid(cells: &[GVox]) -> [f32; 3] {
        let n = cells.len() as f32;
        let mut c = [0.0_f32; 3];
        for cell in cells {
            for k in 0..3 {
                c[k] += (cell[k] as f32 + 0.5) * 0.2 / n;
            }
        }
        c
    }

    #[test]
    fn test_view_sample_members_spreads_over_the_cluster() {
        let small: Vec<GVox> = (0..10).map(|i| [i, 0, 0]).collect();
        assert_eq!(sample_members(&small), small);
        let big: Vec<GVox> = (0..100).map(|i| [i, 0, 0]).collect();
        let s = sample_members(&big);
        assert_eq!(s.len(), VIEW_SAMPLE_MEMBERS);
        assert_eq!(s[0], [0, 0, 0]);
        assert_eq!(s[15], [93, 0, 0], "cells[15 · 100 / 16]");
        assert_eq!(s, sample_members(&big), "deterministic");
    }

    #[test]
    fn test_view_member_visible_range_fov_and_occlusion() {
        let mut g = free_world([60, 20, 30]);
        let w = CorridorReach::Window;
        let from = [5, 10, 10];
        assert!(member_visible(&g, from, [25, 10, 10], w), "4 m level");
        assert!(member_visible(&g, from, [34, 10, 10], w), "5.8 m");
        assert!(
            !member_visible(&g, from, [36, 10, 10], w),
            "6.2 m: beyond range"
        );
        assert!(member_visible(&g, from, [15, 10, 15], w));
        assert!(!member_visible(&g, from, [15, 10, 17], w));
        assert!(!member_visible(&g, from, [5, 10, 6], w));
        assert!(
            (VIEW_VFOV_TAN - VIEW_VFOV_HALF_DEG.to_radians().tan()).abs() < 1e-6,
            "the FOV test's tangent is the half-angle's"
        );
        assert!(
            !member_visible(&g, from, [5 + 14, 10 + 3, 18], w),
            "29.19°: out"
        );
        assert!(member_visible(&g, from, [5 + 15, 10, 18], w), "28.07°: in");
        set_box(&mut g, [12, 0, 0], [12, 19, 29], UNKNOWN);
        assert!(
            member_visible(&g, from, [25, 10, 10], w),
            "UNKNOWN transparent"
        );
        g.set_voxel(12, 10, 10, OCCUPIED);
        assert!(
            !member_visible(&g, from, [25, 10, 10], w),
            "OCCUPIED occludes"
        );
        g.set_voxel(5, 10, 10, OCCUPIED);
        g.set_voxel(25, 10, 10, OCCUPIED);
        assert!(member_visible(&g, from, [8, 10, 10], w));
    }

    #[test]
    fn test_view_viewpoints_rank_and_keep_only_half_seen() {
        let mut g = free_world([60, 40, 20]);
        set_box(&mut g, [30, 0, 0], [30, 17, 19], OCCUPIED);
        set_box(&mut g, [30, 25, 0], [30, 39, 19], OCCUPIED);
        let cells = sheet(31, 18, 24, 6, 14);
        let c = centroid(&cells);
        let vps = viewpoints(c, &cells, &g, 2, CorridorReach::Window, Some((1.0, 3.5)));
        assert!(!vps.is_empty(), "the doorway is visible from the west");
        assert!(vps.iter().any(|v| v.pos[0] < 6.0), "… through the doorway");
        for v in &vps {
            assert!(v.kept());
            assert_eq!(g.get_voxel_world(v.cell), Some(FREE));
            assert!(!g.occupied_within(v.cell, 2, CorridorReach::Window));
            assert!((1.0..=3.5).contains(&v.pos[2]));
            let d = (v.pos[0] - c[0]).hypot(v.pos[1] - c[1]);
            assert!(
                (VIEW_MIN_M..=VIEW_MAX_M).contains(&d),
                "in the annulus: {d}"
            );
            assert!((d - v.dist).abs() < 1e-6);
        }
        for w in vps.windows(2) {
            assert!(w[0].seen >= w[1].seen);
        }
        assert_eq!(
            vps,
            viewpoints(c, &cells, &g, 2, CorridorReach::Window, Some((1.0, 3.5)))
        );
        assert!(vps.iter().all(|v| (v.cell[0] - 30).abs() > 2));
        set_box(&mut g, [30, 18, 0], [30, 24, 19], OCCUPIED);
        let vps = viewpoints(c, &cells, &g, 2, CorridorReach::Window, Some((1.0, 3.5)));
        assert!(vps.iter().all(|v| v.pos[0] > 6.2));
        assert!(!vps.is_empty());
    }

    #[test]
    fn test_view_kept_only_at_half_or_more() {
        let mut g = free_world([60, 60, 20]);
        set_box(&mut g, [30, 30, 8], [34, 34, 12], OCCUPIED);
        set_box(&mut g, [31, 31, 9], [33, 33, 11], FREE);
        let sealed: Vec<GVox> = (0..9).map(|i| [31 + i % 3, 31 + i / 3, 10]).collect();
        for (open_n, sealed_n) in [(7_i32, 9_usize), (8, 8)] {
            let mut cells: Vec<GVox> = (0..open_n).map(|i| [28 + i, 20, 10]).collect();
            cells.extend(sealed.iter().take(sealed_n));
            assert_eq!(
                cells.len(),
                VIEW_SAMPLE_MEMBERS,
                "fixture: every member sampled"
            );
            let c = centroid(&cells);
            let kept = viewpoints(c, &cells, &g, 2, CorridorReach::Window, None);
            if open_n == 7 {
                assert!(kept.is_empty(), "7 of 16 is below half: {kept:?}");
            } else {
                assert!(!kept.is_empty(), "8 of 16 is half: kept");
                assert!(
                    kept.iter().all(|v| v.seen == 8),
                    "the sealed half is never seen"
                );
            }
        }
    }

    #[test]
    fn test_view_remembered_reach_reads_beyond_the_window() {
        let mut g = VoxelGrid::new(40, 40, 20, 0.2);
        g.set_origin(0.0, 0.0, 0.0);
        g.enable_world_memory();
        for x in 0..40 {
            for y in 0..40 {
                for z in 0..20 {
                    g.set_voxel(x, y, z, FREE);
                }
            }
        }
        g.recenter(10.0, 4.0, 2.0);
        for x in 0..40 {
            for y in 0..40 {
                for z in 0..20 {
                    let wx = 30 + x as i32;
                    g.set_voxel(x, y, z, if wx == 50 { OCCUPIED } else { FREE });
                }
            }
        }
        g.recenter(4.0, 4.0, 2.0);
        assert_eq!(g.origin_voxel(), [0, 0, 0]);
        let beyond = [45, 20, 10];
        assert_eq!(g.get_voxel_world(beyond), None);
        assert_eq!(g.remembered_state(beyond), Some(FREE));
        // A member at x 11 m behind the remembered wall at x 10 m.
        let member = [55, 20, 10];
        assert!(member_visible(&g, beyond, member, CorridorReach::Window));
        assert!(!member_visible(
            &g,
            beyond,
            member,
            CorridorReach::Remembered
        ));
        let cells = sheet(30, 17, 23, 8, 12);
        let c = centroid(&cells);
        let w = viewpoints(c, &cells, &g, 2, CorridorReach::Window, None);
        let r = viewpoints(c, &cells, &g, 2, CorridorReach::Remembered, None);
        assert!(w.iter().all(|v| g.get_voxel_world(v.cell).is_some()));
        assert!(r.iter().any(|v| g.get_voxel_world(v.cell).is_none()));
    }
    #[test]
    fn test_view_tried_viewpoints_is_the_census_in_pass_c_order() {
        use crate::sampler::Pcg32;
        let mut rng = Pcg32::new(0x5338_0001);
        let mut r = |lo: i32, hi: i32| lo + (rng.next_u32() % (hi - lo + 1) as u32) as i32;
        let mut nonempty = 0;
        for _ in 0..60 {
            let mut g = free_world([70, 70, 20]);
            for _ in 0..r(2, 6) {
                let (x, y) = (r(5, 64), r(5, 64));
                if r(0, 1) == 0 {
                    let len = r(5, 30);
                    set_box(
                        &mut g,
                        [x as usize, y as usize, 0],
                        [(x + len).min(69) as usize, y as usize, 19],
                        OCCUPIED,
                    );
                } else {
                    set_box(
                        &mut g,
                        [x as usize, y as usize, 0],
                        [(x + 1) as usize, (y + 1) as usize, 19],
                        OCCUPIED,
                    );
                }
            }
            let (sx, sy) = (r(20, 50), r(20, 50));
            let cells = sheet(sx, sy, sy + r(3, 8), 7, 12);
            for &c in &cells {
                g.set_voxel(c[0] as usize, c[1] as usize, c[2] as usize, FREE);
            }
            let c = centroid(&cells);
            let nodes: Vec<[f32; 3]> = (0..r(1, 6))
                .map(|_| [r(0, 69) as f32 * 0.2, r(0, 69) as f32 * 0.2, 2.1])
                .collect();
            let near = |p: [f32; 3]| {
                nodes
                    .iter()
                    .map(|q| {
                        ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2))
                            .sqrt()
                    })
                    .fold(f32::INFINITY, f32::min)
            };
            let ban = [
                c[0] + r(-20, 20) as f32 * 0.2,
                c[1] + r(-20, 20) as f32 * 0.2,
            ];
            let accept = |p: [f32; 3]| (p[0] - ban[0]).hypot(p[1] - ban[1]) > 1.0;
            let mut census: Vec<Viewpoint> =
                viewpoints(c, &cells, &g, 2, CorridorReach::Window, None)
                    .into_iter()
                    .filter(|v| accept(v.pos))
                    .collect();
            census.sort_by(|a, b| {
                b.high()
                    .cmp(&a.high())
                    .then(near(a.pos).total_cmp(&near(b.pos)))
                    .then(a.index.cmp(&b.index))
            });
            nonempty += usize::from(!census.is_empty());
            for max in [1, 5, VIEW_POINTS_MAX] {
                let lazy = tried_viewpoints(
                    c,
                    &cells,
                    &g,
                    2,
                    CorridorReach::Window,
                    None,
                    near,
                    accept,
                    max,
                );
                let want: Vec<Viewpoint> = census.iter().take(max).copied().collect();
                assert_eq!(lazy, want, "max {max}");
            }
        }
        assert!(
            nonempty >= 30,
            "fixture: most worlds have viewpoints ({nonempty})"
        );
    }

    #[test]
    fn test_vis_goal_sees_is_the_half_bar_and_sees_any_one_member() {
        let mut g = free_world([60, 60, 20]);
        set_box(&mut g, [30, 30, 8], [34, 34, 12], OCCUPIED);
        set_box(&mut g, [31, 31, 9], [33, 33, 11], FREE);
        let sealed: Vec<GVox> = (0..9).map(|i| [31 + i % 3, 31 + i / 3, 10]).collect();
        let w = CorridorReach::Window;
        let from = [20, 12, 10];
        for (open_n, want) in [(8_i32, Some(8_u32)), (7, None)] {
            let mut cells: Vec<GVox> = (0..open_n).map(|i| [24 + i, 14, 10]).collect();
            cells.extend(sealed.iter().take(16 - open_n as usize));
            assert_eq!(cells.len(), VIEW_SAMPLE_MEMBERS);
            let m = sample_members(&cells);
            assert_eq!(goal_sees(&g, from, &m, w), want, "{open_n} of 16 open");
            assert_eq!(
                goal_sees(&g, from, &m, w).is_some(),
                2 * view_score(&g, from, &m, w) >= 16
            );
        }
        assert_eq!(
            goal_sees(&g, from, &[], w),
            None,
            "no members: nothing to see"
        );
        assert!(!sees_any(&g, from, &sealed, w, None), "every member sealed");
        let mut one = sealed.clone();
        one.push([24, 14, 10]);
        assert!(sees_any(&g, from, &one, w, None), "one open member");
        // Straight below the cell: outside the vertical field of view.
        assert!(!sees_any(&g, [24, 14, 16], &[[24, 14, 10]], w, None));
    }

    #[test]
    fn test_vis_sees_any_reads_the_horizontal_field_of_view_about_the_yaw() {
        let g = free_world([60, 60, 20]);
        let w = CorridorReach::Window;
        let from = [20, 12, 10];
        let m = [[24, 14, 10]];
        let half = 36.0_f32.to_radians();
        let bearing = 2.0_f32.atan2(4.0);
        assert!(
            member_visible(&g, from, m[0], w),
            "fixture: the bar sees it"
        );
        for (yaw_deg, want) in [
            (0.0_f32, true),
            (60.0, true),
            (70.0, false),
            (180.0, false),
            (-20.0, false),
        ] {
            let yaw = yaw_deg.to_radians();
            assert_eq!(
                sees_any(&g, from, &m, w, Some((yaw, half))),
                want,
                "facing {yaw_deg} deg"
            );
        }
        let tau = std::f32::consts::TAU;
        for yaw in [bearing + tau, bearing - tau] {
            assert!(sees_any(&g, from, &m, w, Some((yaw, half))), "wrap");
        }
        let two = [[16, 10, 10], [24, 14, 10]];
        assert!(member_visible(&g, from, two[0], w), "fixture: behind, seen");
        assert!(sees_any(&g, from, &two, w, Some((bearing, half))));
        assert!(!sees_any(&g, from, &two[..1], w, Some((bearing, half))));
    }

    #[test]
    fn test_skin_v_view_score_by_is_view_score() {
        use crate::sampler::Pcg32;
        let mut rng = Pcg32::new(0x5c1a_0b5f);
        let mut r = |lo: i32, hi: i32| lo + (rng.next_u32() % (hi - lo + 1) as u32) as i32;
        let (mut pass, mut fail, mut differ) = (0, 0, 0);
        for _ in 0..40 {
            let mut g = VoxelGrid::new(40, 40, 20, 0.2);
            g.set_origin(0.0, 0.0, 0.0);
            g.enable_world_memory();
            g.recenter(10.0, 4.0, 2.0);
            for x in 0..40 {
                for y in 0..40 {
                    for z in 0..20 {
                        g.set_voxel(x, y, z, FREE);
                    }
                }
            }
            for _ in 0..r(2, 6) {
                let (x, y) = (r(0, 38), r(0, 38));
                set_box(
                    &mut g,
                    [x as usize, y as usize, 0],
                    [(x + 1) as usize, (y + r(0, 12)).min(39) as usize, 19],
                    OCCUPIED,
                );
            }
            g.recenter(4.0, 4.0, 2.0);
            assert_eq!(g.origin_voxel(), [0, 0, 0]);
            for _ in 0..r(2, 6) {
                let (x, y) = (r(0, 38), r(0, 38));
                set_box(
                    &mut g,
                    [x as usize, y as usize, r(0, 10) as usize],
                    [
                        (x + r(0, 2)).min(39) as usize,
                        (y + r(0, 2)).min(39) as usize,
                        19,
                    ],
                    if r(0, 3) == 0 { UNKNOWN } else { OCCUPIED },
                );
            }
            for _ in 0..400 {
                let cell = [r(0, 39), r(0, 39), r(3, 16)];
                let members: Vec<GVox> = (0..r(1, 40))
                    .map(|_| [r(-5, 75), r(-5, 44), r(0, 19)])
                    .collect();
                for reach in [CorridorReach::Remembered, CorridorReach::Window] {
                    let by = view_score_by(0.2, cell, &members, |c| match reach {
                        CorridorReach::Remembered => g.remembered_state(c) == Some(OCCUPIED),
                        CorridorReach::Window => g.get_voxel_world(c) == Some(OCCUPIED),
                    });
                    let vs = view_score(&g, cell, &members, reach);
                    assert_eq!(by, vs, "cell {cell:?} reach {reach:?}");
                    let bar = goal_sees(&g, cell, &members, reach);
                    assert_eq!(bar.is_some(), vs as usize >= bar_need(members.len()));
                    if bar.is_some() {
                        pass += 1;
                    } else {
                        fail += 1;
                    }
                }
                differ += usize::from(
                    view_score(&g, cell, &members, CorridorReach::Remembered)
                        != view_score(&g, cell, &members, CorridorReach::Window),
                );
            }
        }
        assert_eq!(bar_need(16), 8);
        assert_eq!(bar_need(1), 1);
        assert_eq!(bar_need(9), 5);
        let (a, m) = ([10, 10, 10], [20, 10, 10]);
        assert_eq!(view_score_by(0.2, a, &[m], |c| c == m || c == a), 1);
        assert_eq!(view_score_by(0.2, a, &[m], |c| c == [15, 10, 10]), 0);
        assert!(
            pass > 100 && fail > 100 && differ > 10,
            "{pass} / {fail} / {differ}"
        );
    }
}
