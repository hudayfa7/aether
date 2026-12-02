// SPDX-License-Identifier: Apache-2.0
// Unobservable-residue rule: a frontier cluster whose UNKNOWN faces no reachable,
// flyable pose can image at >= MIN_INCIDENCE_DEG is residue, not a cluster.
// Every doubt keeps the cluster a cluster.

use std::collections::VecDeque;

use crate::frontier::GVox;
use crate::viewpoint::{bar_need, goal_sees, sample_members, view_score_by, VIEW_MAX_RANGE_M};
use crate::voxel_grid::{CorridorPolicy, CorridorReach, VoxelGrid, FREE, OCCUPIED, UNKNOWN};

/// Search range, metres: the depth camera's far clip, as insert_cloud has no range gate.
pub(crate) const RESIDUE_RANGE_M: f32 = 19.1;
pub(crate) const RESIDUE_NEAR_TIER_M: f32 = 8.0;
/// Depth camera offset from base_link, metres (forward, up).
pub(crate) const CAM_FWD_M: f64 = 0.13233;
pub(crate) const CAM_UP_M: f64 = 0.26078;
const ELEV_MAX_TAN: f64 = 0.810_555_88;
pub(crate) const NEAR_M: f64 = 0.2;
pub(crate) const CLEARANCE_M: f64 = 0.02;
pub(crate) const MIN_INCIDENCE_DEG: f64 = 10.0;
const SIN_MIN_INCIDENCE: f64 = 0.173_648_178;
/// Ray tests one search may run; once spent the verdict is a doubt.
pub(crate) const RESIDUE_RAY_BUDGET: u64 = 8_000_000;
const QUICK_TARGETS: usize = 16;
const BLOCKER_CACHE: usize = 8;
/// Quick-pass flood bound, cells; a larger flyable component is presumed reachable.
const QUICK_FLOOD_CELLS: usize = 600;
const CUBOID_MAX: i32 = 24;
const QUICK_DISTANCES_M: [f64; 4] = [0.8, 1.6, 2.6, 4.0];
const QUICK_BEARINGS_DEG: [f64; 5] = [0.0, -35.0, 35.0, -70.0, 70.0];

const FACES: [[i32; 3]; 6] = [
    [-1, 0, 0],
    [1, 0, 0],
    [0, -1, 0],
    [0, 1, 0],
    [0, 0, -1],
    [0, 0, 1],
];

/// Face between FREE cluster member `f` and its UNKNOWN 6-neighbour `u`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Target {
    pub(crate) f: GVox,
    pub(crate) u: GVox,
    pub(crate) axis: usize,
    pub(crate) sign: i32,
    pub(crate) q: [f64; 3],
}

impl Target {
    pub(crate) fn front(&self) -> GVox {
        [0, 1, 2].map(|k| 2 * self.f[k] - self.u[k])
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DoubtReason {
    NoBand,
    MemberOutOfWindow,
    HorizonTarget,
    NoTarget,
    Unreadable,
    Budget,
    MemberChanged,
}

impl DoubtReason {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            DoubtReason::NoBand => "no flight band",
            DoubtReason::MemberOutOfWindow => "a member outside the window",
            DoubtReason::HorizonTarget => "a horizon target beyond the window",
            DoubtReason::NoTarget => "no UNKNOWN target",
            DoubtReason::Unreadable => "a search cell the reach cannot read",
            DoubtReason::Budget => "the ray budget spent",
            DoubtReason::MemberChanged => "a member changed state",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Witness {
    pub(crate) pose: GVox,
    pub(crate) target: Target,
    pub(crate) quick: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ProofBox {
    pub(crate) lo: GVox,
    pub(crate) hi: GVox,
    pub(crate) states: Vec<u8>,
}

impl ProofBox {
    fn dims(&self) -> [usize; 3] {
        [0, 1, 2].map(|k| (self.hi[k] - self.lo[k] + 1) as usize)
    }

    pub(crate) fn state(&self, gv: GVox) -> Option<u8> {
        if (0..3).any(|k| gv[k] < self.lo[k] || gv[k] > self.hi[k]) {
            return None;
        }
        let d = self.dims();
        let x = (gv[0] - self.lo[0]) as usize;
        let y = (gv[1] - self.lo[1]) as usize;
        let z = (gv[2] - self.lo[2]) as usize;
        Some(self.states[(z * d[1] + y) * d[0] + x])
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ResidueProof {
    pub(crate) targets: Vec<Target>,
    pub(crate) poses: usize,
    pub(crate) rays: u64,
    pub(crate) bounds: ProofBox,
    pub(crate) range_m: f32,
    pub(crate) bar: Option<BarReading>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BarReading {
    pub(crate) sampled: u32,
    pub(crate) best: u32,
    pub(crate) passing: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ResidueVerdict {
    Observable(Witness),
    Residue(ResidueProof),
    Doubt(DoubtReason),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ResiduePolicy {
    pub(crate) corridor: CorridorPolicy,
    /// Pose centre z band, closed; `None` makes every search a doubt.
    pub(crate) flight_band: Option<(f32, f32)>,
    pub(crate) gain_band: Option<(f32, f32)>,
    pub(crate) ray_budget: u64,
    pub(crate) range_m: f32,
    /// Farthest an in-window cell lies from the insertion origin along x or y, metres.
    pub(crate) window_reach_m: f32,
    pub(crate) vis_bar: bool,
}

impl ResiduePolicy {
    fn reach(&self) -> CorridorReach {
        self.corridor.reach
    }

    fn shell(&self) -> u32 {
        self.corridor.clearance_cells
    }
}

fn read(grid: &VoxelGrid, gv: GVox, reach: CorridorReach) -> Option<u8> {
    match reach {
        CorridorReach::Window => grid.get_voxel_world(gv),
        CorridorReach::Remembered => grid.remembered_state(gv),
    }
}

fn in_band(z: f32, band: Option<(f32, f32)>) -> bool {
    band.is_none_or(|(lo, hi)| (lo..=hi).contains(&z))
}

fn centre(c: GVox, res: f64) -> [f64; 3] {
    [0, 1, 2].map(|k| (f64::from(c[k]) + 0.5) * res)
}

pub(crate) fn targets(
    cells: &[GVox],
    grid: &VoxelGrid,
    gain_band: Option<(f32, f32)>,
) -> Result<Vec<Target>, DoubtReason> {
    let res = f64::from(grid.resolution());
    let mut out = Vec::new();
    for &f in cells {
        if grid.get_voxel_world(f).is_none() {
            return Err(DoubtReason::MemberOutOfWindow);
        }
        for (k, d) in FACES.iter().enumerate() {
            let u = [f[0] + d[0], f[1] + d[1], f[2] + d[2]];
            let uz = (u[2] as f32 + 0.5) * grid.resolution();
            if !in_band(uz, gain_band) {
                continue;
            }
            match grid.get_voxel_world(u) {
                Some(UNKNOWN) => {}
                Some(_) => continue,
                None => {
                    if grid.beyond_window_unobserved(u) {
                        return Err(DoubtReason::HorizonTarget);
                    }
                    continue;
                }
            }
            let axis = k / 2;
            let sign = d[axis];
            let mut q = centre(f, res);
            q[axis] = (f64::from(f[axis]) + if sign > 0 { 1.0 } else { 0.0 }) * res;
            out.push(Target {
                f,
                u,
                axis,
                sign,
                q,
            });
        }
    }
    if out.is_empty() {
        return Err(DoubtReason::NoTarget);
    }
    Ok(out)
}

/// `targets` read through the reach, so a window move never releases a standing label.
pub(crate) fn held_targets(
    cells: &[GVox],
    grid: &VoxelGrid,
    gain_band: Option<(f32, f32)>,
    reach: CorridorReach,
) -> Result<Vec<Target>, DoubtReason> {
    let res = f64::from(grid.resolution());
    let mut out = Vec::new();
    for &f in cells {
        match read(grid, f, reach) {
            Some(FREE) => {}
            Some(_) => return Err(DoubtReason::MemberChanged),
            None => return Err(DoubtReason::Unreadable),
        }
        for (k, d) in FACES.iter().enumerate() {
            let u = [f[0] + d[0], f[1] + d[1], f[2] + d[2]];
            let uz = (u[2] as f32 + 0.5) * grid.resolution();
            if !in_band(uz, gain_band) {
                continue;
            }
            match read(grid, u, reach) {
                Some(UNKNOWN) => {}
                Some(_) => continue,
                None => return Err(DoubtReason::Unreadable),
            }
            let axis = k / 2;
            let sign = d[axis];
            let mut q = centre(f, res);
            q[axis] = (f64::from(f[axis]) + if sign > 0 { 1.0 } else { 0.0 }) * res;
            out.push(Target {
                f,
                u,
                axis,
                sign,
                q,
            });
        }
    }
    if out.is_empty() {
        return Err(DoubtReason::NoTarget);
    }
    Ok(out)
}

pub(crate) fn camera_at(p: [f64; 3], q: [f64; 3]) -> [f64; 3] {
    let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
    let n = dx.hypot(dy);
    let (ux, uy) = if n > 1e-9 {
        (dx / n, dy / n)
    } else {
        (0.0, 0.0)
    };
    [
        p[0] + CAM_FWD_M * ux,
        p[1] + CAM_FWD_M * uy,
        p[2] + CAM_UP_M,
    ]
}

fn geometry_admits(cam: [f64; 3], t: &Target, range_m: f64) -> bool {
    let v = [t.q[0] - cam[0], t.q[1] - cam[1], t.q[2] - cam[2]];
    let horiz2 = v[0] * v[0] + v[1] * v[1];
    let d2 = horiz2 + v[2] * v[2];
    if d2 < NEAR_M * NEAR_M || d2 > range_m * range_m {
        return false;
    }
    if v[2] * v[2] > ELEV_MAX_TAN * ELEV_MAX_TAN * horiz2 {
        return false;
    }
    let into = v[t.axis] * f64::from(t.sign);
    into > 0.0 && into * into >= SIN_MIN_INCIDENCE * SIN_MIN_INCIDENCE * d2
}

/// Cheap necessary conditions of `geometry_admits`; never rejects a pair it admits.
fn may_admit(pc: [f64; 3], t: &Target, range: f64) -> bool {
    let v0 = [t.q[0] - pc[0], t.q[1] - pc[1], t.q[2] - pc[2] - CAM_UP_M];
    let reach = range + CAM_FWD_M;
    if v0[0] * v0[0] + v0[1] * v0[1] + v0[2] * v0[2] > reach * reach {
        return false;
    }
    let slack = if t.axis == 2 { 0.0 } else { CAM_FWD_M };
    v0[t.axis] * f64::from(t.sign) + slack > 0.0
}

fn segment_meets_box(p0: [f64; 3], p1: [f64; 3], lo: [f64; 3], hi: [f64; 3], eps: f64) -> bool {
    let (mut t0, mut t1) = (0.0_f64, 1.0_f64);
    for k in 0..3 {
        let (a, b) = (lo[k] - eps, hi[k] + eps);
        let d = p1[k] - p0[k];
        if d.abs() < 1e-15 {
            if p0[k] < a || p0[k] > b {
                return false;
            }
            continue;
        }
        let (mut s0, mut s1) = ((a - p0[k]) / d, (b - p0[k]) / d);
        if s0 > s1 {
            std::mem::swap(&mut s0, &mut s1);
        }
        t0 = t0.max(s0);
        t1 = t1.min(s1);
        if t0 > t1 {
            return false;
        }
    }
    true
}

/// True if the ray clears all OCCUPIED voxels by CLEARANCE_M, the face's own surface excepted.
pub(crate) fn ray_clear(
    cam: [f64; 3],
    t: &Target,
    res: f64,
    occupied: impl FnMut(GVox) -> bool,
) -> bool {
    ray_blocker(cam, t, res, occupied).is_none()
}

fn ray_blocker(
    cam: [f64; 3],
    t: &Target,
    res: f64,
    occupied: impl FnMut(GVox) -> bool,
) -> Option<GVox> {
    ray_walk::<true>(cam, t, res, occupied)
}

fn ray_walk<const FRONT_EXEMPT: bool>(
    cam: [f64; 3],
    t: &Target,
    res: f64,
    mut occupied: impl FnMut(GVox) -> bool,
) -> Option<GVox> {
    let b = t.q;
    let d = [cam[0] - b[0], cam[1] - b[1], cam[2] - b[2]];
    let front = t.front();
    let own = |w: GVox| w[t.axis] == t.u[t.axis] || (FRONT_EXEMPT && w == front);
    let mut c = t.f;
    let mut step = [0_i32; 3];
    let mut t_max = [f64::INFINITY; 3];
    let mut t_delta = [f64::INFINITY; 3];
    for k in 0..3 {
        if d[k] > 0.0 {
            step[k] = 1;
            t_max[k] = ((f64::from(c[k]) + 1.0) * res - b[k]) / d[k];
            t_delta[k] = res / d[k];
        } else if d[k] < 0.0 {
            step[k] = -1;
            t_max[k] = (f64::from(c[k]) * res - b[k]) / d[k];
            t_delta[k] = -res / d[k];
        }
    }
    let at = |s: f64| [b[0] + s * d[0], b[1] + s * d[1], b[2] + s * d[2]];
    let mut t_in = 0.0_f64;
    for _ in 0..512 {
        let t_out = t_max[0].min(t_max[1]).min(t_max[2]).min(1.0);
        let (p0, p1) = (at(t_in), at(t_out.max(t_in)));
        if !own(c) && occupied(c) {
            return Some(c);
        }
        let mut opts = [[0_i32; 3]; 3];
        let mut n_opts = [1_usize; 3];
        for k in 0..3 {
            let lo = f64::from(c[k]) * res;
            let hi = lo + res;
            let (a, z) = (p0[k].min(p1[k]), p0[k].max(p1[k]));
            if a - lo < CLEARANCE_M {
                opts[k][n_opts[k]] = -1;
                n_opts[k] += 1;
            }
            if hi - z < CLEARANCE_M {
                opts[k][n_opts[k]] = 1;
                n_opts[k] += 1;
            }
        }
        for &ox in &opts[0][..n_opts[0]] {
            for &oy in &opts[1][..n_opts[1]] {
                for &oz in &opts[2][..n_opts[2]] {
                    if ox == 0 && oy == 0 && oz == 0 {
                        continue;
                    }
                    let w = [c[0] + ox, c[1] + oy, c[2] + oz];
                    if own(w) || !occupied(w) {
                        continue;
                    }
                    let lo = [0, 1, 2].map(|k| f64::from(w[k]) * res);
                    let hi = [0, 1, 2].map(|k| lo[k] + res);
                    if segment_meets_box(p0, p1, lo, hi, CLEARANCE_M) {
                        return Some(w);
                    }
                }
            }
        }
        if t_out >= 1.0 {
            return None;
        }
        let k = if t_max[0] <= t_max[1] && t_max[0] <= t_max[2] {
            0
        } else if t_max[1] <= t_max[2] {
            1
        } else {
            2
        };
        t_in = t_max[k];
        c[k] += step[k];
        t_max[k] += t_delta[k];
    }
    // A non-finite input reads as blocked: it can only fail to find a witness.
    Some(t.f)
}

fn pose_images(
    p: GVox,
    t: &Target,
    res: f64,
    range_m: f64,
    occupied: impl FnMut(GVox) -> bool,
) -> bool {
    let cam = camera_at(centre(p, res), t.q);
    geometry_admits(cam, t, range_m) && ray_clear(cam, t, res, occupied)
}

pub(crate) fn flyable_on_grid(grid: &VoxelGrid, gv: GVox, policy: &ResiduePolicy) -> bool {
    flyable_counted(grid, gv, policy, &mut 0)
}

fn flyable_counted(grid: &VoxelGrid, gv: GVox, policy: &ResiduePolicy, reads: &mut u64) -> bool {
    let z = (gv[2] as f32 + 0.5) * grid.resolution();
    if policy.flight_band.is_none() || !in_band(z, policy.flight_band) {
        return false;
    }
    *reads += 1;
    if read(grid, gv, policy.reach()) != Some(FREE) {
        return false;
    }
    let (occupied, n) = grid.occupied_within_counted(gv, policy.shell(), policy.reach());
    *reads += n;
    !occupied
}

fn transit_on_grid(grid: &VoxelGrid, gv: GVox, policy: &ResiduePolicy, reads: &mut u64) -> bool {
    let z = (gv[2] as f32 + 0.5) * grid.resolution();
    if policy.flight_band.is_none() || !in_band(z, policy.flight_band) {
        return false;
    }
    *reads += 1;
    if !matches!(read(grid, gv, policy.reach()), Some(FREE) | Some(UNKNOWN)) {
        return false;
    }
    let (occupied, n) = grid.occupied_within_counted(gv, policy.shell(), policy.reach());
    *reads += n;
    !occupied
}

/// Seed start-block radius in cells (Chebyshev): the corridor's start exemption, at least 1.
fn seed_radius(policy: &ResiduePolicy) -> i32 {
    (policy.corridor.start_exempt_cells.ceil() as i32).max(1)
}

pub(crate) fn witness_holds(grid: &VoxelGrid, w: &Witness, policy: &ResiduePolicy) -> bool {
    let res = f64::from(grid.resolution());
    grid.get_voxel_world(w.target.u) == Some(UNKNOWN)
        && grid.get_voxel_world(w.target.f) == Some(FREE)
        && flyable_on_grid(grid, w.pose, policy)
        && pose_images(w.pose, &w.target, res, f64::from(policy.range_m), |c| {
            read(grid, c, policy.reach()) == Some(OCCUPIED)
        })
}

pub(crate) fn pose_passes_bar(
    grid: &VoxelGrid,
    p: GVox,
    members: &[GVox],
    reach: CorridorReach,
) -> bool {
    goal_sees(grid, p, members, reach).is_some()
}

pub(crate) fn witness_counts(
    grid: &VoxelGrid,
    w: &Witness,
    policy: &ResiduePolicy,
    cells: &[GVox],
) -> bool {
    witness_holds(grid, w, policy)
        && (!policy.vis_bar
            || pose_passes_bar(grid, w.pose, &sample_members(cells), policy.reach()))
}

/// Does the witness image its face only through its OCCUPIED front voxel? Diagnostics only.
pub(crate) fn witness_needs_front(grid: &VoxelGrid, w: &Witness, policy: &ResiduePolicy) -> bool {
    let reach = policy.reach();
    let occupied = |c: GVox| read(grid, c, reach) == Some(OCCUPIED);
    if !occupied(w.target.front()) {
        return false;
    }
    let res = f64::from(grid.resolution());
    let cam = camera_at(centre(w.pose, res), w.target.q);
    ray_walk::<true>(cam, &w.target, res, occupied).is_none()
        && ray_walk::<false>(cam, &w.target, res, occupied).is_some()
}

#[derive(Debug, Clone)]
struct QuickReach {
    pose_lo: GVox,
    pose_hi: GVox,
    seed_cells: std::collections::HashSet<GVox>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct QuickCost {
    pops: u64,
    evals: u64,
    reads: u64,
}

/// Bounded flood: a component past QUICK_FLOOD_CELLS is presumed reachable.
fn quick_reachable(
    grid: &VoxelGrid,
    p: GVox,
    policy: &ResiduePolicy,
    reach: &QuickReach,
    cost: &mut QuickCost,
) -> bool {
    let inside = |c: GVox| (0..3).all(|k| c[k] >= reach.pose_lo[k] && c[k] <= reach.pose_hi[k]);
    let mut transit: std::collections::HashMap<GVox, bool> = std::collections::HashMap::new();
    let mut seen = std::collections::HashSet::from([p]);
    let mut queue = VecDeque::from([p]);
    while let Some(c) = queue.pop_front() {
        cost.pops += 1;
        if reach.seed_cells.contains(&c)
            || c[0] == reach.pose_lo[0]
            || c[0] == reach.pose_hi[0]
            || c[1] == reach.pose_lo[1]
            || c[1] == reach.pose_hi[1]
            || seen.len() > QUICK_FLOOD_CELLS
        {
            return true;
        }
        for d in 0..27 {
            if d == 13 {
                continue;
            }
            let n = [c[0] + d % 3 - 1, c[1] + (d / 3) % 3 - 1, c[2] + d / 9 - 1];
            if !inside(n) || seen.contains(&n) {
                continue;
            }
            if *transit.entry(n).or_insert_with(|| {
                cost.evals += 1;
                transit_on_grid(grid, n, policy, &mut cost.reads)
            }) {
                seen.insert(n);
                queue.push_back(n);
            }
        }
    }
    false
}

#[cfg(test)]
fn quick_witness(
    grid: &VoxelGrid,
    targets: &[Target],
    policy: &ResiduePolicy,
    reach: &QuickReach,
    bar: Option<&[GVox]>,
) -> Option<Witness> {
    let res = f64::from(grid.resolution());
    let n = targets.len();
    let picks: Vec<usize> = if n <= QUICK_TARGETS {
        (0..n).collect()
    } else {
        (0..QUICK_TARGETS).map(|i| i * n / QUICK_TARGETS).collect()
    };
    let occ = |c: GVox| read(grid, c, policy.reach()) == Some(OCCUPIED);
    for &i in &picks {
        let t = &targets[i];
        let mut normal = [0.0_f64; 3];
        normal[t.axis] = -f64::from(t.sign);
        let bearings: &[f64] = if t.axis == 2 {
            &[0.0]
        } else {
            &QUICK_BEARINGS_DEG
        };
        for &dist in &QUICK_DISTANCES_M {
            for &deg in bearings {
                let (s, c) = deg.to_radians().sin_cos();
                let dir = [
                    normal[0] * c - normal[1] * s,
                    normal[0] * s + normal[1] * c,
                    normal[2],
                ];
                let p = [
                    t.q[0] + dir[0] * dist,
                    t.q[1] + dir[1] * dist,
                    t.q[2] + dir[2] * dist,
                ];
                let base = [0, 1, 2].map(|k| (p[k] / res).floor() as i32);
                for dz in [0, -1, 1, -2, 2] {
                    let cell = [base[0], base[1], base[2] + dz];
                    if flyable_on_grid(grid, cell, policy)
                        && pose_images(cell, t, res, f64::from(policy.range_m), occ)
                        && bar.is_none_or(|m| pose_passes_bar(grid, cell, m, policy.reach()))
                        && quick_reachable(grid, cell, policy, reach, &mut QuickCost::default())
                    {
                        return Some(Witness {
                            pose: cell,
                            target: *t,
                            quick: true,
                        });
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
pub(crate) fn weakened(
    proof: &ResidueProof,
    grid: &VoxelGrid,
    policy: &ResiduePolicy,
    region: Option<(GVox, GVox)>,
) -> bool {
    weakened_counted(proof, grid, policy, region).0
}

pub(crate) fn weakened_counted(
    proof: &ResidueProof,
    grid: &VoxelGrid,
    policy: &ResiduePolicy,
    region: Option<(GVox, GVox)>,
) -> (bool, u64) {
    let b = &proof.bounds;
    let (mut lo, mut hi) = (b.lo, b.hi);
    if let Some((rlo, rhi)) = region {
        for k in 0..3 {
            lo[k] = lo[k].max(rlo[k]);
            hi[k] = hi[k].min(rhi[k]);
            if lo[k] > hi[k] {
                return (false, 0);
            }
        }
    }
    let faces: std::collections::HashSet<GVox> = proof.targets.iter().map(|t| t.u).collect();
    let res = grid.resolution();
    let mut cells = 0_u64;
    for z in lo[2]..=hi[2] {
        let zc = (z as f32 + 0.5) * res;
        let band = in_band(zc, policy.flight_band);
        for y in lo[1]..=hi[1] {
            for x in lo[0]..=hi[0] {
                let gv = [x, y, z];
                cells += 1;
                let old = b.state(gv).expect("inside the box");
                if weakens(old, read(grid, gv, policy.reach()), band, || {
                    faces.contains(&gv)
                }) {
                    return (true, cells);
                }
            }
        }
    }
    (false, cells)
}

pub(crate) fn weakened_units(cells: u64) -> u64 {
    cells * W_SCAN
}

fn weakens(old: u8, new: Option<u8>, band: bool, face: impl FnOnce() -> bool) -> bool {
    match new {
        None => true,
        Some(new) if new == old => false,
        Some(new) => old == OCCUPIED || (new == FREE && band) || face(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WeakScan {
    lo: GVox,
    hi: GVox,
    next: usize,
}

impl WeakScan {
    /// `region` is inclusive world voxels; `None` when it misses the proof box.
    pub(crate) fn new(proof: &ResidueProof, (rlo, rhi): (GVox, GVox)) -> Option<WeakScan> {
        let b = &proof.bounds;
        let lo = [0, 1, 2].map(|k| b.lo[k].max(rlo[k]));
        let hi = [0, 1, 2].map(|k| b.hi[k].min(rhi[k]));
        (0..3)
            .all(|k| lo[k] <= hi[k])
            .then_some(WeakScan { lo, hi, next: 0 })
    }

    #[cfg(test)]
    pub(crate) fn cells(&self) -> usize {
        (0..3)
            .map(|k| (self.hi[k] - self.lo[k] + 1) as usize)
            .product()
    }

    /// `Some(true)` at a weakening cell, `Some(false)` when done, `None` when the meter runs out.
    pub(crate) fn step(
        &mut self,
        proof: &ResidueProof,
        grid: &VoxelGrid,
        policy: &ResiduePolicy,
        meter: &mut Meter,
    ) -> Option<bool> {
        let dims = [0, 1, 2].map(|k| (self.hi[k] - self.lo[k] + 1) as usize);
        let n = dims[0] * dims[1] * dims[2];
        let res = grid.resolution();
        loop {
            if self.next >= n {
                return Some(false);
            }
            if meter.exhausted() {
                return None;
            }
            let end = (self.next + CHUNK).min(n);
            for j in self.next..end {
                let gv = Tier::at(self.lo, dims, j);
                let old = proof.bounds.state(gv).expect("inside the box");
                let band = in_band((gv[2] as f32 + 0.5) * res, policy.flight_band);
                let new = read(grid, gv, policy.reach());
                if weakens(old, new, band, || proof.targets.iter().any(|t| t.u == gv)) {
                    meter.spend((j + 1 - self.next) as u64 * W_SCAN);
                    self.next = n;
                    return Some(true);
                }
            }
            meter.spend((end - self.next) as u64 * W_SCAN);
            self.next = end;
        }
    }
}

pub(crate) fn subset_of(
    proof: &ResidueProof,
    cells: &[GVox],
    proved_cells: &[GVox],
    targets: &[Target],
) -> bool {
    let members: std::collections::HashSet<GVox> = proved_cells.iter().copied().collect();
    cells.iter().all(|c| members.contains(c))
        && targets
            .iter()
            .all(|t| proof.targets.iter().any(|p| p.f == t.f && p.u == t.u))
}

/// Grows `w` into a solid OCCUPIED cuboid (inclusive bounds), never into `t`'s own surface.
fn grow_cuboid(w: GVox, t: &Target, occ: &impl Fn(GVox) -> bool) -> (GVox, GVox) {
    let (mut lo, mut hi) = (w, w);
    let own = t.u[t.axis];
    let front = t.front();
    let slab_occupied = |lo: GVox, hi: GVox| -> bool {
        for z in lo[2]..=hi[2] {
            for y in lo[1]..=hi[1] {
                for x in lo[0]..=hi[0] {
                    if !occ([x, y, z]) {
                        return false;
                    }
                }
            }
        }
        true
    };
    loop {
        let mut grew = false;
        for axis in 0..3 {
            for dir in [-1_i32, 1] {
                if hi[axis] - lo[axis] + 1 >= CUBOID_MAX {
                    continue;
                }
                let at = if dir < 0 { lo[axis] - 1 } else { hi[axis] + 1 };
                if axis == t.axis && at == own {
                    continue;
                }
                let (mut a, mut b) = (lo, hi);
                a[axis] = at;
                b[axis] = at;
                if (0..3).all(|k| front[k] >= a[k] && front[k] <= b[k]) {
                    continue;
                }
                if slab_occupied(a, b) {
                    if dir < 0 {
                        lo[axis] = at;
                    } else {
                        hi[axis] = at;
                    }
                    grew = true;
                }
            }
        }
        if !grew {
            return (lo, hi);
        }
    }
}

#[cfg(test)]
pub(crate) fn residue_search(
    cells: &[GVox],
    grid: &VoxelGrid,
    policy: &ResiduePolicy,
    seeds: &[[f32; 3]],
) -> ResidueVerdict {
    residue_search_counted(cells, grid, policy, seeds).0
}

#[cfg(test)]
pub(crate) fn residue_search_counted(
    cells: &[GVox],
    grid: &VoxelGrid,
    policy: &ResiduePolicy,
    seeds: &[[f32; 3]],
) -> (ResidueVerdict, u64) {
    ProofJob::first(cells, grid, policy, seeds).run(grid)
}

#[cfg(test)]
pub(crate) fn parent_search_counted(
    cells: &[GVox],
    grid: &VoxelGrid,
    policy: &ResiduePolicy,
    seeds: &[[f32; 3]],
) -> (ResidueVerdict, u64) {
    if policy.flight_band.is_none() {
        return (ResidueVerdict::Doubt(DoubtReason::NoBand), 0);
    }
    let bar = policy.vis_bar.then(|| sample_members(cells));
    match targets(cells, grid, policy.gain_band) {
        Ok(t) => search_targets_counted(t, grid, policy, seeds, bar.as_deref()),
        Err(why) => (ResidueVerdict::Doubt(why), 0),
    }
}

#[cfg(test)]
pub(crate) fn residue_reprove_counted(
    cells: &[GVox],
    grid: &VoxelGrid,
    policy: &ResiduePolicy,
    seeds: &[[f32; 3]],
) -> (ResidueVerdict, u64) {
    ProofJob::reprove(cells, grid, policy, seeds).run(grid)
}

#[cfg(test)]
pub(crate) fn parent_reprove_counted(
    cells: &[GVox],
    grid: &VoxelGrid,
    policy: &ResiduePolicy,
    seeds: &[[f32; 3]],
) -> (ResidueVerdict, u64) {
    if policy.flight_band.is_none() {
        return (ResidueVerdict::Doubt(DoubtReason::NoBand), 0);
    }
    let bar = policy.vis_bar.then(|| sample_members(cells));
    match held_targets(cells, grid, policy.gain_band, policy.reach()) {
        Ok(t) => search_targets_counted(t, grid, policy, seeds, bar.as_deref()),
        Err(why) => (ResidueVerdict::Doubt(why), 0),
    }
}

#[cfg(test)]
pub(crate) fn search_targets(
    targets: Vec<Target>,
    grid: &VoxelGrid,
    policy: &ResiduePolicy,
    seeds: &[[f32; 3]],
) -> ResidueVerdict {
    ProofJob::with_targets(Ok(targets), None, grid, policy, seeds)
        .run(grid)
        .0
}

#[cfg(test)]
fn search_targets_counted(
    targets: Vec<Target>,
    grid: &VoxelGrid,
    policy: &ResiduePolicy,
    seeds: &[[f32; 3]],
    bar: Option<&[GVox]>,
) -> (ResidueVerdict, u64) {
    let Some((band_lo, band_hi)) = policy.flight_band else {
        return (ResidueVerdict::Doubt(DoubtReason::NoBand), 0);
    };
    if targets.is_empty() {
        return (ResidueVerdict::Doubt(DoubtReason::NoTarget), 0);
    }
    let resf = grid.resolution();
    let res = f64::from(resf);
    let k_of = |v: f64| (v / res).floor() as i32;
    let level_in_band = |k: i32| in_band((k as f32 + 0.5) * resf, policy.flight_band);
    let (guess_lo, guess_hi) = (k_of(f64::from(band_lo)) - 1, k_of(f64::from(band_hi)) + 1);
    let (Some(z_lo), Some(z_hi)) = (
        (guess_lo..=guess_hi).find(|&k| level_in_band(k)),
        (guess_lo..=guess_hi).rev().find(|&k| level_in_band(k)),
    ) else {
        return (ResidueVerdict::Doubt(DoubtReason::NoBand), 0);
    };
    let sr = seed_radius(policy);
    let seed_block: Vec<GVox> = seeds
        .iter()
        .filter(|s| s.iter().all(|v| v.is_finite()))
        .flat_map(|s| {
            let c = s.map(|v| (v / resf).floor() as i32);
            (-sr..=sr).flat_map(move |dz| {
                (-sr..=sr)
                    .flat_map(move |dy| (-sr..=sr).map(move |dx| [c[0] + dx, c[1] + dy, c[2] + dz]))
            })
        })
        .collect();
    let full = f64::from(policy.range_m);
    let near = full.min(f64::from(RESIDUE_NEAR_TIER_M));
    let window_reach = f64::from(policy.window_reach_m);
    let (near_lo, near_hi) = pose_box(&targets, res, near, window_reach, z_lo, z_hi);
    let quick = QuickReach {
        pose_lo: near_lo,
        pose_hi: near_hi,
        seed_cells: seed_block.iter().copied().collect(),
    };
    if let Some(w) = quick_witness(grid, &targets, policy, &quick, bar) {
        return (ResidueVerdict::Observable(w), 0);
    }
    let (verdict, rays) = exhaustive(
        &targets,
        grid,
        policy,
        &seed_block,
        (near_lo, near_hi),
        (0.0, near),
        policy.ray_budget,
        bar,
    );
    if !matches!(verdict, Exhaustive::Residue { .. }) || near >= full {
        return (verdict.into_verdict(targets, rays, policy.range_m), rays);
    }
    let (full_lo, full_hi) = pose_box(&targets, res, full, window_reach, z_lo, z_hi);
    let (verdict, more) = exhaustive(
        &targets,
        grid,
        policy,
        &seed_block,
        (full_lo, full_hi),
        (near, full),
        policy.ray_budget.saturating_sub(rays),
        bar,
    );
    (
        verdict.into_verdict(targets, rays + more, policy.range_m),
        rays + more,
    )
}

fn pose_box(
    targets: &[Target],
    res: f64,
    range: f64,
    window_reach: f64,
    z_lo: i32,
    z_hi: i32,
) -> (GVox, GVox) {
    let reach_xy = (range + CAM_FWD_M).min(window_reach) + res;
    let (mut qlo, mut qhi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for t in targets {
        for k in 0..2 {
            qlo[k] = qlo[k].min(t.q[k]);
            qhi[k] = qhi[k].max(t.q[k]);
        }
    }
    let k_of = |v: f64| (v / res).floor() as i32;
    (
        [k_of(qlo[0] - reach_xy), k_of(qlo[1] - reach_xy), z_lo],
        [k_of(qhi[0] + reach_xy), k_of(qhi[1] + reach_xy), z_hi],
    )
}

enum Exhaustive {
    Observable(Witness),
    Residue {
        poses: usize,
        bounds: ProofBox,
        bar: Option<BarReading>,
    },
    Doubt(DoubtReason),
}

impl Exhaustive {
    fn into_verdict(self, targets: Vec<Target>, rays: u64, range_m: f32) -> ResidueVerdict {
        match self {
            Exhaustive::Observable(w) => ResidueVerdict::Observable(w),
            Exhaustive::Residue { poses, bounds, bar } => ResidueVerdict::Residue(ResidueProof {
                targets,
                poses,
                rays,
                bounds,
                range_m,
                bar,
            }),
            Exhaustive::Doubt(d) => ResidueVerdict::Doubt(d),
        }
    }
}

/// Unsliced search of one pose box over one range shell; test oracle for the resumable `Tier`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn exhaustive(
    targets: &[Target],
    grid: &VoxelGrid,
    policy: &ResiduePolicy,
    seed_block: &[GVox],
    (pose_lo, pose_hi): (GVox, GVox),
    (skip, range): (f64, f64),
    budget: u64,
    bar: Option<&[GVox]>,
) -> (Exhaustive, u64) {
    let res = f64::from(grid.resolution());
    let (z_lo, z_hi) = (pose_lo[2], pose_hi[2]);
    let r = policy.shell() as i32;
    let t_zlo = targets
        .iter()
        .map(|t| t.f[2].min(t.u[2]))
        .min()
        .unwrap_or(z_lo);
    let t_zhi = targets
        .iter()
        .map(|t| t.f[2].max(t.u[2]))
        .max()
        .unwrap_or(z_hi);
    let cam_k = (CAM_UP_M / res).ceil() as i32;
    let mut lo = [
        pose_lo[0] - r - 1,
        pose_lo[1] - r - 1,
        (z_lo - r - 1).min(t_zlo - 1),
    ];
    let mut hi = [
        pose_hi[0] + r + 1,
        pose_hi[1] + r + 1,
        (z_hi + cam_k + r + 1).max(t_zhi + 1),
    ];
    for m in bar.unwrap_or(&[]) {
        for k in 0..3 {
            lo[k] = lo[k].min(m[k]);
            hi[k] = hi[k].max(m[k]);
        }
    }
    let dims = [0, 1, 2].map(|k| (hi[k] - lo[k] + 1) as usize);
    let mut states = vec![0_u8; dims[0] * dims[1] * dims[2]];
    for z in 0..dims[2] {
        for y in 0..dims[1] {
            for x in 0..dims[0] {
                let gv = [lo[0] + x as i32, lo[1] + y as i32, lo[2] + z as i32];
                let Some(s) = read(grid, gv, policy.reach()) else {
                    return (Exhaustive::Doubt(DoubtReason::Unreadable), 0);
                };
                states[(z * dims[1] + y) * dims[0] + x] = s;
            }
        }
    }
    let bounds = ProofBox { lo, hi, states };
    let idx = |gv: GVox| -> Option<usize> {
        if (0..3).any(|k| gv[k] < lo[k] || gv[k] > hi[k]) {
            return None;
        }
        let x = (gv[0] - lo[0]) as usize;
        let y = (gv[1] - lo[1]) as usize;
        let z = (gv[2] - lo[2]) as usize;
        Some((z * dims[1] + y) * dims[0] + x)
    };
    let mut shell: Vec<bool> = bounds.states.iter().map(|&s| s == OCCUPIED).collect();
    for axis in 0..3 {
        let stride = match axis {
            0 => 1,
            1 => dims[0],
            _ => dims[0] * dims[1],
        };
        let len = dims[axis];
        let mut next = shell.clone();
        for i in 0..shell.len() {
            if !shell[i] {
                continue;
            }
            let pos = (i / stride) % len;
            let from = pos.saturating_sub(r as usize);
            let to = (pos + r as usize).min(len - 1);
            for p in from..=to {
                next[i - pos * stride + p * stride] = true;
            }
        }
        shell = next;
    }
    let pdims = [0, 1, 2].map(|k| (pose_hi[k] - pose_lo[k] + 1) as usize);
    let pidx = |gv: GVox| -> usize {
        let x = (gv[0] - pose_lo[0]) as usize;
        let y = (gv[1] - pose_lo[1]) as usize;
        let z = (gv[2] - pose_lo[2]) as usize;
        (z * pdims[1] + y) * pdims[0] + x
    };
    let mut transit = vec![false; pdims[0] * pdims[1] * pdims[2]];
    for z in pose_lo[2]..=pose_hi[2] {
        for y in pose_lo[1]..=pose_hi[1] {
            for x in pose_lo[0]..=pose_hi[0] {
                let gv = [x, y, z];
                let i = idx(gv).expect("the pose box lies in the read box");
                let s = bounds.states[i];
                transit[pidx(gv)] = (s == FREE || s == UNKNOWN) && !shell[i];
            }
        }
    }
    let in_pose = |gv: GVox| (0..3).all(|k| gv[k] >= pose_lo[k] && gv[k] <= pose_hi[k]);
    let mut reached = vec![false; transit.len()];
    let mut queue: VecDeque<GVox> = VecDeque::new();
    let enter = |gv: GVox, reached: &mut Vec<bool>, queue: &mut VecDeque<GVox>| {
        if in_pose(gv) && transit[pidx(gv)] && !reached[pidx(gv)] {
            reached[pidx(gv)] = true;
            queue.push_back(gv);
        }
    };
    for z in pose_lo[2]..=pose_hi[2] {
        for y in pose_lo[1]..=pose_hi[1] {
            for x in pose_lo[0]..=pose_hi[0] {
                let edge = x == pose_lo[0] || x == pose_hi[0] || y == pose_lo[1] || y == pose_hi[1];
                if edge {
                    enter([x, y, z], &mut reached, &mut queue);
                }
            }
        }
    }
    // Seed start cells count as reached even inside the shell (the walk's start exemption).
    for &gv in seed_block {
        if in_pose(gv)
            && !reached[pidx(gv)]
            && idx(gv).is_some_and(|i| bounds.states[i] != OCCUPIED)
        {
            reached[pidx(gv)] = true;
            queue.push_back(gv);
        }
    }
    while let Some(c) = queue.pop_front() {
        for dz in -1..=1 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if dx == 0 && dy == 0 && dz == 0 {
                        continue;
                    }
                    enter([c[0] + dx, c[1] + dy, c[2] + dz], &mut reached, &mut queue);
                }
            }
        }
    }
    let n = targets.len() as f64;
    let mean = [0, 1, 2].map(|k| targets.iter().map(|t| t.q[k]).sum::<f64>() / n);
    let mut poses: Vec<(f64, GVox)> = Vec::new();
    for z in pose_lo[2]..=pose_hi[2] {
        for y in pose_lo[1]..=pose_hi[1] {
            for x in pose_lo[0]..=pose_hi[0] {
                let gv = [x, y, z];
                let i = idx(gv).expect("the pose box lies in the read box");
                if reached[pidx(gv)] && bounds.states[i] == FREE && !shell[i] {
                    let p = centre(gv, res);
                    let d2 = (0..3).map(|k| (p[k] - mean[k]).powi(2)).sum::<f64>();
                    poses.push((d2, gv));
                }
            }
        }
    }
    poses.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let occ = |c: GVox| idx(c).is_some_and(|i| bounds.states[i] == OCCUPIED);
    // Per target, recent blocking OCCUPIED cuboids; a ray within CLEARANCE_M of one is blocked.
    let mut blockers: Vec<Vec<([f64; 3], [f64; 3])>> = vec![Vec::new(); targets.len()];
    let mut rays: u64 = 0;
    let mut reading = bar.map(|m| BarReading {
        sampled: m.len() as u32,
        best: 0,
        passing: 0,
    });
    for &(_, p) in &poses {
        if let (Some(m), Some(b)) = (bar, reading.as_mut()) {
            let score = view_score_by(grid.resolution(), p, m, occ);
            b.best = b.best.max(score);
            if (score as usize) < bar_need(m.len()) {
                continue;
            }
            b.passing += 1;
        }
        let pc = centre(p, res);
        for (ti, t) in targets.iter().enumerate() {
            if !may_admit(pc, t, range) {
                continue;
            }
            let cam = camera_at(pc, t.q);
            if !geometry_admits(cam, t, range) {
                continue;
            }
            if skip > 0.0 && (0..3).map(|k| (t.q[k] - cam[k]).powi(2)).sum::<f64>() <= skip * skip {
                continue;
            }
            rays += 1;
            if rays > budget {
                return (Exhaustive::Doubt(DoubtReason::Budget), rays - 1);
            }
            let cache = &mut blockers[ti];
            if let Some(k) = cache
                .iter()
                .position(|&(lo, hi)| segment_meets_box(t.q, cam, lo, hi, CLEARANCE_M))
            {
                cache[..=k].rotate_right(1);
                continue;
            }
            match ray_blocker(cam, t, res, occ) {
                None => {
                    return (
                        Exhaustive::Observable(Witness {
                            pose: p,
                            target: *t,
                            quick: false,
                        }),
                        rays,
                    );
                }
                Some(w) => {
                    if cache.len() == BLOCKER_CACHE {
                        cache.pop();
                    }
                    let (clo, chi) = grow_cuboid(w, t, &occ);
                    let lo = [0, 1, 2].map(|a| f64::from(clo[a]) * res);
                    let hi = [0, 1, 2].map(|a| f64::from(chi[a] + 1) * res);
                    cache.insert(0, (lo, hi));
                }
            }
        }
    }
    (
        Exhaustive::Residue {
            poses: poses.len(),
            bounds,
            bar: reading,
        },
        rays,
    )
}

const W_READ: u64 = 20;
const W_SCAN: u64 = 22;
const W_SHELL: u64 = 2;
const W_COMPARE: u64 = 3;
const W_POSE_CELL: u64 = 5;
const W_FLOOD: u64 = 65;
const W_KEY: u64 = 15;
const W_HEAPIFY: u64 = 15;
const W_POP: u64 = 120;
const W_PAIR: u64 = 4;
const W_CAM: u64 = 20;
const W_RAY: u64 = 15;
const W_BOX: u64 = 5;
const W_PROBE: u64 = 5;
const W_BAR_POSE: u64 = 10;
const W_BAR_MEMBER: u64 = 4;
const W_BAR_PROBE: u64 = 9;
const W_QUICK: u64 = 300;
const W_QREAD: u64 = 6;
const W_QPOP: u64 = 400;
const W_QEVAL: u64 = 60;

fn quick_units(reads: u64, probes: u64, flood: QuickCost) -> u64 {
    W_QUICK
        + (reads + flood.reads) * W_QREAD
        + probes * W_PROBE
        + flood.pops * W_QPOP
        + flood.evals * W_QEVAL
}
/// Cells a box stage walks between meter checks.
const CHUNK: usize = 4096;

/// Work left in one planning cycle's residue slice, in units of ~1 ns of a release build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Meter {
    left: u64,
    spent: u64,
}

impl Meter {
    pub(crate) fn new(units: u64) -> Self {
        Meter {
            left: units,
            spent: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn unbounded() -> Self {
        Self::new(u64::MAX)
    }

    pub(crate) fn exhausted(&self) -> bool {
        self.left == 0
    }

    pub(crate) fn left(&self) -> u64 {
        self.left
    }

    pub(crate) fn spent(&self) -> u64 {
        self.spent
    }

    pub(crate) fn spend(&mut self, units: u64) {
        self.left = self.left.saturating_sub(units);
        self.spent = self.spent.saturating_add(units);
    }
}

/// Reversed so the max-heap pops the pose nearest the targets' mean first, ties by cell.
#[derive(Debug, Clone, Copy)]
struct PoseKey {
    d2: f64,
    gv: GVox,
}

impl PartialEq for PoseKey {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl Eq for PoseKey {}

impl PartialOrd for PoseKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PoseKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other
            .d2
            .total_cmp(&self.d2)
            .then_with(|| other.gv.cmp(&self.gv))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Read,
    Compare,
    Shell,
    Transit,
    Edges,
    Seeds,
    Flood,
    Collect,
    Heap,
    Rays,
}

#[derive(Debug, Clone)]
struct Tier {
    pose_lo: GVox,
    pose_hi: GVox,
    skip: f64,
    range: f64,
    budget: u64,
    lo: GVox,
    hi: GVox,
    dims: [usize; 3],
    pdims: [usize; 3],
    states: Vec<u8>,
    near: Option<ProofBox>,
    phase: Phase,
    i: usize,
    axis: usize,
    shell: Vec<bool>,
    next: Vec<bool>,
    transit: Vec<bool>,
    reached: Vec<bool>,
    queue: VecDeque<GVox>,
    keys: Vec<PoseKey>,
    heap: std::collections::BinaryHeap<PoseKey>,
    n_poses: usize,
    mean: [f64; 3],
    cur: Option<GVox>,
    ti: usize,
    blockers: Vec<Vec<([f64; 3], [f64; 3])>>,
    rays: u64,
    bar: Option<TierBar>,
}

#[derive(Debug, Clone)]
struct TierBar {
    members: Vec<GVox>,
    need: usize,
    lo: [f32; 3],
    hi: [f32; 3],
    reading: BarReading,
}

impl TierBar {
    fn new(members: &[GVox], res: f32) -> TierBar {
        let c = |m: &GVox| [0, 1, 2].map(|k| (m[k] as f32 + 0.5) * res);
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for m in members {
            let p = c(m);
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        TierBar {
            members: members.to_vec(),
            need: bar_need(members.len()),
            lo,
            hi,
            reading: BarReading {
                sampled: members.len() as u32,
                best: 0,
                passing: 0,
            },
        }
    }

    /// True when every member is beyond VIEW_MAX_RANGE_M; the extra 1 cm covers f32 rounding.
    fn out_of_range(&self, p: GVox, res: f32) -> bool {
        let d2: f32 = (0..3)
            .map(|k| {
                let v = (p[k] as f32 + 0.5) * res;
                let d = (self.lo[k] - v).max(v - self.hi[k]).max(0.0);
                d * d
            })
            .sum();
        let r = VIEW_MAX_RANGE_M + 0.01;
        d2 > r * r
    }
}

impl Tier {
    #[allow(clippy::too_many_arguments)]
    fn new(
        targets: &[Target],
        policy: &ResiduePolicy,
        (pose_lo, pose_hi): (GVox, GVox),
        (skip, range): (f64, f64),
        budget: u64,
        res: f64,
        near: Option<ProofBox>,
        bar: Option<&[GVox]>,
    ) -> Tier {
        let (z_lo, z_hi) = (pose_lo[2], pose_hi[2]);
        let r = policy.shell() as i32;
        let t_zlo = targets
            .iter()
            .map(|t| t.f[2].min(t.u[2]))
            .min()
            .unwrap_or(z_lo);
        let t_zhi = targets
            .iter()
            .map(|t| t.f[2].max(t.u[2]))
            .max()
            .unwrap_or(z_hi);
        let cam_k = (CAM_UP_M / res).ceil() as i32;
        let mut lo = [
            pose_lo[0] - r - 1,
            pose_lo[1] - r - 1,
            (z_lo - r - 1).min(t_zlo - 1),
        ];
        let mut hi = [
            pose_hi[0] + r + 1,
            pose_hi[1] + r + 1,
            (z_hi + cam_k + r + 1).max(t_zhi + 1),
        ];
        // Hold the bar's members too, so pose-to-member rays read only the snapshot.
        for m in bar.unwrap_or(&[]) {
            for k in 0..3 {
                lo[k] = lo[k].min(m[k]);
                hi[k] = hi[k].max(m[k]);
            }
        }
        let dims = [0, 1, 2].map(|k| (hi[k] - lo[k] + 1) as usize);
        let pdims = [0, 1, 2].map(|k| (pose_hi[k] - pose_lo[k] + 1) as usize);
        let n = targets.len() as f64;
        let mean = [0, 1, 2].map(|k| targets.iter().map(|t| t.q[k]).sum::<f64>() / n);
        Tier {
            pose_lo,
            pose_hi,
            skip,
            range,
            budget,
            lo,
            hi,
            dims,
            pdims,
            states: vec![0_u8; dims[0] * dims[1] * dims[2]],
            near,
            phase: Phase::Read,
            i: 0,
            axis: 0,
            shell: Vec::new(),
            next: Vec::new(),
            transit: Vec::new(),
            reached: Vec::new(),
            queue: VecDeque::new(),
            keys: Vec::new(),
            heap: std::collections::BinaryHeap::new(),
            n_poses: 0,
            mean,
            cur: None,
            ti: 0,
            blockers: vec![Vec::new(); targets.len()],
            rays: 0,
            bar: bar.map(|m| TierBar::new(m, res as f32)),
        }
    }

    fn idx(lo: GVox, hi: GVox, dims: [usize; 3], gv: GVox) -> Option<usize> {
        if (0..3).any(|k| gv[k] < lo[k] || gv[k] > hi[k]) {
            return None;
        }
        let x = (gv[0] - lo[0]) as usize;
        let y = (gv[1] - lo[1]) as usize;
        let z = (gv[2] - lo[2]) as usize;
        Some((z * dims[1] + y) * dims[0] + x)
    }

    fn at(lo: GVox, dims: [usize; 3], j: usize) -> GVox {
        let x = j % dims[0];
        let y = (j / dims[0]) % dims[1];
        let z = j / (dims[0] * dims[1]);
        [lo[0] + x as i32, lo[1] + y as i32, lo[2] + z as i32]
    }

    fn in_pose(&self, gv: GVox) -> bool {
        (0..3).all(|k| gv[k] >= self.pose_lo[k] && gv[k] <= self.pose_hi[k])
    }

    fn pidx(&self, gv: GVox) -> usize {
        let x = (gv[0] - self.pose_lo[0]) as usize;
        let y = (gv[1] - self.pose_lo[1]) as usize;
        let z = (gv[2] - self.pose_lo[2]) as usize;
        (z * self.pdims[1] + y) * self.pdims[0] + x
    }

    fn enter(&mut self, gv: GVox) {
        if self.in_pose(gv) {
            let p = self.pidx(gv);
            if self.transit[p] && !self.reached[p] {
                self.reached[p] = true;
                self.queue.push_back(gv);
            }
        }
    }

    fn step(
        &mut self,
        targets: &[Target],
        grid: &VoxelGrid,
        policy: &ResiduePolicy,
        seed_block: &[GVox],
        meter: &mut Meter,
    ) -> Option<(Exhaustive, u64)> {
        let res = f64::from(grid.resolution());
        loop {
            if meter.exhausted() {
                return None;
            }
            match self.phase {
                Phase::Read => {
                    let end = (self.i + CHUNK).min(self.states.len());
                    for j in self.i..end {
                        let gv = Self::at(self.lo, self.dims, j);
                        let Some(s) = read(grid, gv, policy.reach()) else {
                            return Some((Exhaustive::Doubt(DoubtReason::Unreadable), 0));
                        };
                        self.states[j] = s;
                    }
                    meter.spend((end - self.i) as u64 * W_READ);
                    self.i = end;
                    if self.i == self.states.len() {
                        self.i = 0;
                        self.phase = if self.near.is_some() {
                            Phase::Compare
                        } else {
                            Phase::Shell
                        };
                    }
                }
                Phase::Compare => {
                    // The skip is exact only if the near box has not weakened since its snapshot.
                    let near = self.near.as_ref().expect("the full tier's near snapshot");
                    let ndims = near.dims();
                    let n = near.states.len();
                    let end = (self.i + CHUNK).min(n);
                    let mut weaker = false;
                    for j in self.i..end {
                        let gv = Self::at(near.lo, ndims, j);
                        let old = near.states[j];
                        let Some(k) = Self::idx(self.lo, self.hi, self.dims, gv) else {
                            weaker = true;
                            break;
                        };
                        let new = self.states[k];
                        if new == old {
                            continue;
                        }
                        let band =
                            in_band((gv[2] as f32 + 0.5) * grid.resolution(), policy.flight_band);
                        if old == OCCUPIED
                            || (new == FREE && band)
                            || targets.iter().any(|t| t.u == gv)
                        {
                            weaker = true;
                            break;
                        }
                    }
                    meter.spend((end - self.i) as u64 * W_COMPARE);
                    self.i = end;
                    if weaker {
                        self.skip = 0.0;
                    }
                    if weaker || self.i == n {
                        self.near = None;
                        self.i = 0;
                        self.phase = Phase::Shell;
                    }
                }
                Phase::Shell => {
                    if self.shell.is_empty() && self.axis == 0 {
                        self.shell = self.states.iter().map(|&s| s == OCCUPIED).collect();
                        self.next = self.shell.clone();
                        meter.spend(self.shell.len() as u64 * W_SHELL);
                        continue;
                    }
                    let r = policy.shell() as usize;
                    let stride = match self.axis {
                        0 => 1,
                        1 => self.dims[0],
                        _ => self.dims[0] * self.dims[1],
                    };
                    let len = self.dims[self.axis];
                    let end = (self.i + CHUNK).min(self.shell.len());
                    for k in self.i..end {
                        if !self.shell[k] {
                            continue;
                        }
                        let pos = (k / stride) % len;
                        let from = pos.saturating_sub(r);
                        let to = (pos + r).min(len - 1);
                        for p in from..=to {
                            self.next[k - pos * stride + p * stride] = true;
                        }
                    }
                    meter.spend((end - self.i) as u64 * W_SHELL);
                    self.i = end;
                    if self.i == self.shell.len() {
                        self.shell = std::mem::take(&mut self.next);
                        self.axis += 1;
                        self.i = 0;
                        if self.axis == 3 {
                            let n = self.pdims[0] * self.pdims[1] * self.pdims[2];
                            self.transit = vec![false; n];
                            self.reached = vec![false; n];
                            self.phase = Phase::Transit;
                        } else {
                            self.next = self.shell.clone();
                            meter.spend(self.shell.len() as u64 * W_SHELL);
                        }
                    }
                }
                Phase::Transit => {
                    let n = self.transit.len();
                    let end = (self.i + CHUNK).min(n);
                    for p in self.i..end {
                        let gv = Self::at(self.pose_lo, self.pdims, p);
                        let i = Self::idx(self.lo, self.hi, self.dims, gv)
                            .expect("the pose box lies in the read box");
                        let s = self.states[i];
                        self.transit[p] = (s == FREE || s == UNKNOWN) && !self.shell[i];
                    }
                    meter.spend((end - self.i) as u64 * W_POSE_CELL);
                    self.i = end;
                    if self.i == n {
                        self.i = 0;
                        self.phase = Phase::Edges;
                    }
                }
                Phase::Edges => {
                    let n = self.transit.len();
                    let end = (self.i + CHUNK).min(n);
                    for p in self.i..end {
                        let gv = Self::at(self.pose_lo, self.pdims, p);
                        let edge = gv[0] == self.pose_lo[0]
                            || gv[0] == self.pose_hi[0]
                            || gv[1] == self.pose_lo[1]
                            || gv[1] == self.pose_hi[1];
                        if edge {
                            self.enter(gv);
                        }
                    }
                    meter.spend((end - self.i) as u64 * W_POSE_CELL);
                    self.i = end;
                    if self.i == n {
                        self.i = 0;
                        self.phase = Phase::Seeds;
                    }
                }
                Phase::Seeds => {
                    // Seed cells count as reached even inside the shell.
                    let end = (self.i + CHUNK).min(seed_block.len());
                    for &gv in &seed_block[self.i..end] {
                        if self.in_pose(gv) {
                            let p = self.pidx(gv);
                            if !self.reached[p]
                                && Self::idx(self.lo, self.hi, self.dims, gv)
                                    .is_some_and(|i| self.states[i] != OCCUPIED)
                            {
                                self.reached[p] = true;
                                self.queue.push_back(gv);
                            }
                        }
                    }
                    meter.spend((end - self.i) as u64 * W_POSE_CELL);
                    self.i = end;
                    if self.i == seed_block.len() {
                        self.i = 0;
                        self.phase = Phase::Flood;
                    }
                }
                Phase::Flood => {
                    let mut popped = 0_u64;
                    while popped < CHUNK as u64 {
                        let Some(c) = self.queue.pop_front() else {
                            break;
                        };
                        popped += 1;
                        for dz in -1..=1 {
                            for dy in -1..=1 {
                                for dx in -1..=1 {
                                    if dx == 0 && dy == 0 && dz == 0 {
                                        continue;
                                    }
                                    self.enter([c[0] + dx, c[1] + dy, c[2] + dz]);
                                }
                            }
                        }
                    }
                    meter.spend(popped * W_FLOOD);
                    if self.queue.is_empty() {
                        self.i = 0;
                        self.phase = Phase::Collect;
                    }
                }
                Phase::Collect => {
                    let n = self.transit.len();
                    let end = (self.i + CHUNK).min(n);
                    let before = self.keys.len();
                    for p in self.i..end {
                        let gv = Self::at(self.pose_lo, self.pdims, p);
                        let i = Self::idx(self.lo, self.hi, self.dims, gv)
                            .expect("the pose box lies in the read box");
                        if self.reached[p] && self.states[i] == FREE && !self.shell[i] {
                            let c = centre(gv, res);
                            let d2 = (0..3).map(|k| (c[k] - self.mean[k]).powi(2)).sum::<f64>();
                            self.keys.push(PoseKey { d2, gv });
                        }
                    }
                    let poses = (self.keys.len() - before) as u64;
                    meter.spend((end - self.i) as u64 * W_POSE_CELL + poses * W_KEY);
                    self.i = end;
                    if self.i == n {
                        self.i = 0;
                        self.phase = Phase::Heap;
                    }
                }
                Phase::Heap => {
                    let keys = std::mem::take(&mut self.keys);
                    self.n_poses = keys.len();
                    self.heap = std::collections::BinaryHeap::from(keys);
                    self.shell = Vec::new();
                    self.transit = Vec::new();
                    self.reached = Vec::new();
                    self.queue = VecDeque::new();
                    meter.spend(self.n_poses as u64 * W_HEAPIFY);
                    self.phase = Phase::Rays;
                }
                Phase::Rays => {
                    if let Some(out) = self.rays_step(targets, res, meter) {
                        return Some(out);
                    }
                }
            }
        }
    }

    fn rays_step(
        &mut self,
        targets: &[Target],
        res: f64,
        meter: &mut Meter,
    ) -> Option<(Exhaustive, u64)> {
        let (lo, hi, dims) = (self.lo, self.hi, self.dims);
        loop {
            let p = match self.cur {
                Some(p) => p,
                None => {
                    // A barred tier may reject every pose, so check the meter before each pop.
                    if self.bar.is_some() && meter.exhausted() {
                        return None;
                    }
                    let Some(k) = self.heap.pop() else {
                        let bounds = ProofBox {
                            lo,
                            hi,
                            states: std::mem::take(&mut self.states),
                        };
                        return Some((
                            Exhaustive::Residue {
                                poses: self.n_poses,
                                bounds,
                                bar: self.bar.as_ref().map(|b| b.reading),
                            },
                            self.rays,
                        ));
                    };
                    meter.spend(W_POP);
                    if let Some(b) = self.bar.as_mut() {
                        let resf = res as f32;
                        meter.spend(W_BAR_POSE);
                        let score = if b.out_of_range(k.gv, resf) {
                            0
                        } else {
                            let states = &self.states;
                            let mut probes = 0_u64;
                            let score = view_score_by(resf, k.gv, &b.members, |c| {
                                probes += 1;
                                Self::idx(lo, hi, dims, c).is_some_and(|i| states[i] == OCCUPIED)
                            });
                            meter.spend(
                                b.members.len() as u64 * W_BAR_MEMBER + probes * W_BAR_PROBE,
                            );
                            score
                        };
                        b.reading.best = b.reading.best.max(score);
                        if (score as usize) < b.need {
                            continue;
                        }
                        b.reading.passing += 1;
                    }
                    self.cur = Some(k.gv);
                    self.ti = 0;
                    k.gv
                }
            };
            let pc = centre(p, res);
            while self.ti < targets.len() {
                if meter.exhausted() {
                    return None;
                }
                let ti = self.ti;
                self.ti += 1;
                let t = &targets[ti];
                meter.spend(W_PAIR);
                if !may_admit(pc, t, self.range) {
                    continue;
                }
                meter.spend(W_CAM);
                let cam = camera_at(pc, t.q);
                if !geometry_admits(cam, t, self.range) {
                    continue;
                }
                if self.skip > 0.0
                    && (0..3).map(|k| (t.q[k] - cam[k]).powi(2)).sum::<f64>()
                        <= self.skip * self.skip
                {
                    continue;
                }
                self.rays += 1;
                if self.rays > self.budget {
                    return Some((Exhaustive::Doubt(DoubtReason::Budget), self.rays - 1));
                }
                let states = &self.states;
                let occ =
                    |c: GVox| Self::idx(lo, hi, dims, c).is_some_and(|i| states[i] == OCCUPIED);
                let cache = &mut self.blockers[ti];
                let mut boxes = 0_u64;
                let hit = cache.iter().position(|&(blo, bhi)| {
                    boxes += 1;
                    segment_meets_box(t.q, cam, blo, bhi, CLEARANCE_M)
                });
                meter.spend(W_RAY + boxes * W_BOX);
                if let Some(k) = hit {
                    cache[..=k].rotate_right(1);
                    continue;
                }
                let mut probes = 0_u64;
                let blocker = ray_blocker(cam, t, res, |c| {
                    probes += 1;
                    occ(c)
                });
                match blocker {
                    None => {
                        meter.spend(probes * W_PROBE);
                        return Some((
                            Exhaustive::Observable(Witness {
                                pose: p,
                                target: *t,
                                quick: false,
                            }),
                            self.rays,
                        ));
                    }
                    Some(w) => {
                        if cache.len() == BLOCKER_CACHE {
                            cache.pop();
                        }
                        let grown = std::cell::Cell::new(0_u64);
                        let occ_counted = |c: GVox| {
                            grown.set(grown.get() + 1);
                            occ(c)
                        };
                        let (clo, chi) = grow_cuboid(w, t, &occ_counted);
                        let blo = [0, 1, 2].map(|a| f64::from(clo[a]) * res);
                        let bhi = [0, 1, 2].map(|a| f64::from(chi[a] + 1) * res);
                        cache.insert(0, (blo, bhi));
                        meter.spend((probes + grown.get()) * W_PROBE);
                    }
                }
            }
            self.cur = None;
        }
    }
}

#[derive(Debug, Clone)]
enum Stage {
    Quick {
        pick: usize,
        dist: usize,
        bearing: usize,
        dz: usize,
    },
    Tier {
        full: bool,
        tier: Box<Tier>,
    },
    Done(Option<(ResidueVerdict, u64)>),
}

const QUICK_DZ: [i32; 5] = [0, -1, 1, -2, 2];

/// One residue search as a resumable job; slicing it on an unchanged map gives the same verdict.
#[derive(Debug, Clone)]
pub(crate) struct ProofJob {
    targets: Vec<Target>,
    bar: Option<Vec<GVox>>,
    policy: ResiduePolicy,
    seed_block: Vec<GVox>,
    quick: Option<QuickReach>,
    near: f64,
    full: f64,
    window_reach: f64,
    levels: (i32, i32),
    stage: Stage,
    rays: u64,
    units: u64,
}

impl ProofJob {
    fn ended(verdict: ResidueVerdict, policy: &ResiduePolicy) -> ProofJob {
        ProofJob {
            targets: Vec::new(),
            bar: None,
            policy: *policy,
            seed_block: Vec::new(),
            quick: None,
            near: 0.0,
            full: 0.0,
            window_reach: 0.0,
            levels: (0, 0),
            stage: Stage::Done(Some((verdict, 0))),
            rays: 0,
            units: 0,
        }
    }

    pub(crate) fn first(
        cells: &[GVox],
        grid: &VoxelGrid,
        policy: &ResiduePolicy,
        seeds: &[[f32; 3]],
    ) -> ProofJob {
        if policy.flight_band.is_none() {
            return Self::ended(ResidueVerdict::Doubt(DoubtReason::NoBand), policy);
        }
        Self::with_targets(
            targets(cells, grid, policy.gain_band),
            Self::bar_of(cells, policy),
            grid,
            policy,
            seeds,
        )
    }

    fn bar_of(cells: &[GVox], policy: &ResiduePolicy) -> Option<Vec<GVox>> {
        policy.vis_bar.then(|| sample_members(cells))
    }

    pub(crate) fn barred(&self) -> bool {
        self.policy.vis_bar
    }

    pub(crate) fn reprove(
        cells: &[GVox],
        grid: &VoxelGrid,
        policy: &ResiduePolicy,
        seeds: &[[f32; 3]],
    ) -> ProofJob {
        if policy.flight_band.is_none() {
            return Self::ended(ResidueVerdict::Doubt(DoubtReason::NoBand), policy);
        }
        Self::with_targets(
            held_targets(cells, grid, policy.gain_band, policy.reach()),
            Self::bar_of(cells, policy),
            grid,
            policy,
            seeds,
        )
    }

    pub(crate) fn with_targets(
        targets: Result<Vec<Target>, DoubtReason>,
        bar: Option<Vec<GVox>>,
        grid: &VoxelGrid,
        policy: &ResiduePolicy,
        seeds: &[[f32; 3]],
    ) -> ProofJob {
        let targets = match targets {
            Ok(t) => t,
            Err(why) => return Self::ended(ResidueVerdict::Doubt(why), policy),
        };
        let Some((band_lo, band_hi)) = policy.flight_band else {
            return Self::ended(ResidueVerdict::Doubt(DoubtReason::NoBand), policy);
        };
        if targets.is_empty() {
            return Self::ended(ResidueVerdict::Doubt(DoubtReason::NoTarget), policy);
        }
        let resf = grid.resolution();
        let res = f64::from(resf);
        let k_of = |v: f64| (v / res).floor() as i32;
        let level_in_band = |k: i32| in_band((k as f32 + 0.5) * resf, policy.flight_band);
        let (guess_lo, guess_hi) = (k_of(f64::from(band_lo)) - 1, k_of(f64::from(band_hi)) + 1);
        let (Some(z_lo), Some(z_hi)) = (
            (guess_lo..=guess_hi).find(|&k| level_in_band(k)),
            (guess_lo..=guess_hi).rev().find(|&k| level_in_band(k)),
        ) else {
            return Self::ended(ResidueVerdict::Doubt(DoubtReason::NoBand), policy);
        };
        let sr = seed_radius(policy);
        let seed_block: Vec<GVox> = seeds
            .iter()
            .filter(|s| s.iter().all(|v| v.is_finite()))
            .flat_map(|s| {
                let c = s.map(|v| (v / resf).floor() as i32);
                (-sr..=sr).flat_map(move |dz| {
                    (-sr..=sr).flat_map(move |dy| {
                        (-sr..=sr).map(move |dx| [c[0] + dx, c[1] + dy, c[2] + dz])
                    })
                })
            })
            .collect();
        let full = f64::from(policy.range_m);
        let near = full.min(f64::from(RESIDUE_NEAR_TIER_M));
        let window_reach = f64::from(policy.window_reach_m);
        let (near_lo, near_hi) = pose_box(&targets, res, near, window_reach, z_lo, z_hi);
        let quick = QuickReach {
            pose_lo: near_lo,
            pose_hi: near_hi,
            seed_cells: seed_block.iter().copied().collect(),
        };
        ProofJob {
            targets,
            bar,
            policy: *policy,
            seed_block,
            quick: Some(quick),
            near,
            full,
            window_reach,
            levels: (z_lo, z_hi),
            stage: Stage::Quick {
                pick: 0,
                dist: 0,
                bearing: 0,
                dz: 0,
            },
            rays: 0,
            units: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn ended_already(&self) -> bool {
        matches!(self.stage, Stage::Done(_))
    }

    #[cfg(test)]
    pub(crate) fn stage_name(&self) -> String {
        match &self.stage {
            Stage::Quick { .. } => "quick".to_string(),
            Stage::Tier { full, tier } => {
                format!("{}:{:?}", if *full { "full" } else { "near" }, tier.phase).to_lowercase()
            }
            Stage::Done(_) => "done".to_string(),
        }
    }

    /// Returns the verdict and ray count once, at the end; None while the meter runs out first.
    pub(crate) fn step(
        &mut self,
        grid: &VoxelGrid,
        meter: &mut Meter,
    ) -> Option<(ResidueVerdict, u64)> {
        let before = meter.spent();
        let out = self.step_inner(grid, meter);
        self.units = self.units.saturating_add(meter.spent() - before);
        out
    }

    #[cfg(test)]
    pub(crate) fn units(&self) -> u64 {
        self.units
    }

    fn step_inner(&mut self, grid: &VoxelGrid, meter: &mut Meter) -> Option<(ResidueVerdict, u64)> {
        let res = f64::from(grid.resolution());
        loop {
            match &mut self.stage {
                Stage::Done(out) => return out.take(),
                Stage::Quick {
                    pick,
                    dist,
                    bearing,
                    dz,
                } => {
                    let n = self.targets.len();
                    let picks = n.min(QUICK_TARGETS);
                    if *pick >= picks {
                        let (z_lo, z_hi) = self.levels;
                        let near_box =
                            pose_box(&self.targets, res, self.near, self.window_reach, z_lo, z_hi);
                        self.quick = None;
                        self.stage = Stage::Tier {
                            full: false,
                            tier: Box::new(Tier::new(
                                &self.targets,
                                &self.policy,
                                near_box,
                                (0.0, self.near),
                                self.policy.ray_budget,
                                res,
                                None,
                                self.bar.as_deref(),
                            )),
                        };
                        continue;
                    }
                    if meter.exhausted() {
                        return None;
                    }
                    let i = if n <= QUICK_TARGETS {
                        *pick
                    } else {
                        *pick * n / QUICK_TARGETS
                    };
                    let t = self.targets[i];
                    let mut normal = [0.0_f64; 3];
                    normal[t.axis] = -f64::from(t.sign);
                    let bearings: &[f64] = if t.axis == 2 {
                        &[0.0]
                    } else {
                        &QUICK_BEARINGS_DEG
                    };
                    let (s, c) = bearings[*bearing].to_radians().sin_cos();
                    let d = QUICK_DISTANCES_M[*dist];
                    let dir = [
                        normal[0] * c - normal[1] * s,
                        normal[0] * s + normal[1] * c,
                        normal[2],
                    ];
                    let p = [
                        t.q[0] + dir[0] * d,
                        t.q[1] + dir[1] * d,
                        t.q[2] + dir[2] * d,
                    ];
                    let base = [0, 1, 2].map(|k| (p[k] / res).floor() as i32);
                    let cell = [base[0], base[1], base[2] + QUICK_DZ[*dz]];
                    // Advance in the parent's loop order: level, bearing, distance, then target.
                    *dz += 1;
                    if *dz == QUICK_DZ.len() {
                        *dz = 0;
                        *bearing += 1;
                        if *bearing == bearings.len() {
                            *bearing = 0;
                            *dist += 1;
                            if *dist == QUICK_DISTANCES_M.len() {
                                *dist = 0;
                                *pick += 1;
                            }
                        }
                    }
                    let policy = &self.policy;
                    let (mut probes, mut reads) = (0_u64, 0_u64);
                    let mut flood = QuickCost::default();
                    let mut bar_checked = 0_u64;
                    let found = flyable_counted(grid, cell, policy, &mut reads)
                        && pose_images(cell, &t, res, f64::from(policy.range_m), |c| {
                            probes += 1;
                            read(grid, c, policy.reach()) == Some(OCCUPIED)
                        })
                        && self.bar.as_ref().is_none_or(|m| {
                            bar_checked = m.len() as u64;
                            let seen = view_score_by(grid.resolution(), cell, m, |c| {
                                reads += 1;
                                read(grid, c, policy.reach()) == Some(OCCUPIED)
                            });
                            seen as usize >= bar_need(m.len())
                        })
                        && quick_reachable(
                            grid,
                            cell,
                            policy,
                            self.quick.as_ref().expect("the quick pass's reach"),
                            &mut flood,
                        );
                    meter.spend(quick_units(reads, probes, flood) + bar_checked * W_BAR_MEMBER);
                    if found {
                        self.quick = None;
                        self.stage = Stage::Done(Some((
                            ResidueVerdict::Observable(Witness {
                                pose: cell,
                                target: t,
                                quick: true,
                            }),
                            0,
                        )));
                    }
                }
                Stage::Tier { full, tier } => {
                    let full = *full;
                    let (outcome, rays) =
                        tier.step(&self.targets, grid, &self.policy, &self.seed_block, meter)?;
                    if full {
                        let total = self.rays + rays;
                        let targets = std::mem::take(&mut self.targets);
                        self.stage = Stage::Done(Some((
                            outcome.into_verdict(targets, total, self.policy.range_m),
                            total,
                        )));
                        continue;
                    }
                    let near_bounds = match outcome {
                        Exhaustive::Residue { bounds, .. } if self.near < self.full => bounds,
                        other => {
                            let targets = std::mem::take(&mut self.targets);
                            self.stage = Stage::Done(Some((
                                other.into_verdict(targets, rays, self.policy.range_m),
                                rays,
                            )));
                            continue;
                        }
                    };
                    self.rays = rays;
                    let (z_lo, z_hi) = self.levels;
                    let full_box =
                        pose_box(&self.targets, res, self.full, self.window_reach, z_lo, z_hi);
                    self.stage = Stage::Tier {
                        full: true,
                        tier: Box::new(Tier::new(
                            &self.targets,
                            &self.policy,
                            full_box,
                            (self.near, self.full),
                            self.policy.ray_budget.saturating_sub(rays),
                            res,
                            Some(near_bounds),
                            self.bar.as_deref(),
                        )),
                    };
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn run(mut self, grid: &VoxelGrid) -> (ResidueVerdict, u64) {
        self.step(grid, &mut Meter::unbounded())
            .expect("an unbounded meter ends the job")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel_grid::CorridorPolicy;
    use std::collections::HashSet;

    const BAND: (f32, f32) = (1.0, 3.5);

    fn policy() -> ResiduePolicy {
        ResiduePolicy {
            corridor: CorridorPolicy::dilated(2, 2.0).remembered(),
            flight_band: Some(BAND),
            gain_band: Some(BAND),
            ray_budget: RESIDUE_RAY_BUDGET,
            range_m: RESIDUE_RANGE_M,
            window_reach_m: f32::INFINITY,
            vis_bar: false,
        }
    }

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
        g.enable_world_memory();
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

    /// Two full-height walls with a 0.4 m gap; the east wall is unimaged beside the gap.
    fn slot_world() -> (VoxelGrid, Vec<GVox>, [f32; 3]) {
        let mut g = free_world([40, 60, 25]);
        set_box(&mut g, [19, 10, 0], [19, 50, 24], OCCUPIED);
        set_box(&mut g, [22, 10, 0], [22, 50, 24], OCCUPIED);
        set_box(&mut g, [22, 26, 8], [22, 34, 12], UNKNOWN);
        let mut cells = Vec::new();
        for z in 8..=12 {
            for y in 26..=34 {
                cells.push([21, y, z]);
            }
        }
        (g, cells, [1.5, 6.0, 2.3])
    }

    fn opened(mut g: VoxelGrid) -> VoxelGrid {
        set_box(&mut g, [19, 24, 0], [19, 36, 24], FREE);
        g
    }

    fn target(f: GVox, u: GVox) -> Target {
        let axis = (0..3).find(|&k| f[k] != u[k]).expect("adjacent");
        let sign = u[axis] - f[axis];
        let mut q = centre(f, 0.2);
        q[axis] = (f64::from(f[axis]) + if sign > 0 { 1.0 } else { 0.0 }) * 0.2;
        Target {
            f,
            u,
            axis,
            sign,
            q,
        }
    }

    #[test]
    fn test_residue_constants_match_the_depth_camera() {
        assert_eq!(CAM_FWD_M, 0.13233);
        assert_eq!(CAM_UP_M, 0.26078);
        assert_eq!(NEAR_M, 0.2);
        assert_eq!(CLEARANCE_M, 0.02);
        assert_eq!(MIN_INCIDENCE_DEG, 10.0);
        assert_eq!(RESIDUE_NEAR_TIER_M, 8.0);
        assert_eq!(RESIDUE_RANGE_M, 19.1);
        let sdf = std::fs::read_to_string(format!(
            "{}/../../models/OakD-Lite/model.sdf",
            env!("CARGO_MANIFEST_DIR")
        ))
        .expect("the OakD-Lite model");
        let depth = &sdf[sdf.find("name=\"StereoOV7251\"").expect("the depth sensor")..];
        let far = &depth[depth.find("<far>").expect("its far clip") + 5..];
        let far: f32 = far[..far.find("</far>").expect("</far>")]
            .trim()
            .parse()
            .expect("a number");
        assert_eq!(far, RESIDUE_RANGE_M, "the depth camera's far clip");
        let vfov_half = ((1.274_f64 / 2.0).tan() * 480.0 / 640.0)
            .atan()
            .to_degrees();
        let elev = vfov_half + 10.0;
        assert!(
            (ELEV_MAX_TAN - elev.to_radians().tan()).abs() < 1e-7,
            "{elev}"
        );
        assert!((SIN_MIN_INCIDENCE - MIN_INCIDENCE_DEG.to_radians().sin()).abs() < 1e-9);
    }

    #[test]
    fn test_residue_geometry_bounds_range_elevation_and_incidence() {
        let t = target([9, 5, 10], [10, 5, 10]);
        assert!(t.q[0] == 2.0 && (t.q[1] - 1.1).abs() < 1e-12 && (t.q[2] - 2.1).abs() < 1e-12);
        let along = |dist: f64, deg: f64, dz: f64| {
            let (s, c) = deg.to_radians().sin_cos();
            [t.q[0] - dist * c, t.q[1] + dist * s, t.q[2] + dz]
        };
        let r = f64::from(RESIDUE_RANGE_M);
        assert!(geometry_admits(along(r - 1e-6, 0.0, 0.0), &t, r));
        assert!(
            !geometry_admits(along(r + 0.05, 0.0, 0.0), &t, r),
            "beyond range"
        );
        let near = f64::from(RESIDUE_NEAR_TIER_M);
        assert!(geometry_admits(along(8.0, 0.0, 0.0), &t, near));
        assert!(
            !geometry_admits(along(8.05, 0.0, 0.0), &t, near),
            "beyond the near tier"
        );
        assert!(
            !geometry_admits(along(0.15, 0.0, 0.0), &t, r),
            "inside the near clip"
        );
        assert!(
            geometry_admits(along(3.0, 79.0, 0.0), &t, r),
            "11° to the face"
        );
        assert!(
            !geometry_admits(along(3.0, 81.0, 0.0), &t, r),
            "9° to the face"
        );
        assert!(
            !geometry_admits([t.q[0] + 1.0, t.q[1], t.q[2]], &t, r),
            "from u's side"
        );
        let up = |deg: f64| 3.0 * deg.to_radians().tan();
        assert!(geometry_admits(along(3.0, 0.0, up(39.0)), &t, r));
        assert!(!geometry_admits(along(3.0, 0.0, up(39.1)), &t, r));
        let tz = target([9, 5, 10], [9, 5, 11]);
        assert!(geometry_admits([1.0, 1.1, 1.5], &tz, r));
        assert!(!geometry_admits([1.0, 1.1, 2.6], &tz, r), "from above");
    }

    #[test]
    fn test_residue_ray_clearance_is_two_centimetres_exactly() {
        let occ = |cells: Vec<GVox>| move |c: GVox| cells.contains(&c);
        let t = target([9, 5, 11], [10, 5, 11]);
        let cam = [0.5, 1.1, 2.3];
        assert!(ray_clear(cam, &t, 0.2, occ(vec![])));
        assert!(
            !ray_clear(cam, &t, 0.2, occ(vec![[5, 5, 11]])),
            "OCCUPIED on the ray"
        );
        let beside = |dy: f64| {
            let mut t2 = t;
            t2.q[1] = 1.2 - dy;
            ray_clear([0.5, 1.2 - dy, 2.3], &t2, 0.2, occ(vec![[5, 6, 11]]))
        };
        assert!(beside(0.025), "2.5 cm off the voxel's face: clear");
        assert!(!beside(0.015), "1.5 cm off: blocked by the clearance");
        let edge = |a: f64, b: f64| {
            let mut t2 = t;
            t2.q[1] = 1.2 - a;
            t2.q[2] = 2.4 - b;
            ray_clear([0.5, 1.2 - a, 2.4 - b], &t2, 0.2, occ(vec![[5, 6, 12]]))
        };
        // Clearance grows each solid as a box, not a sphere, so its edges block too.
        assert!(!edge(0.016, 0.016), "1.6 cm off both faces: blocked");
        assert!(edge(0.025, 0.016), "2.5 cm off one face: clear");
        assert!(edge(0.016, 0.025), "… or the other");
        let deg = 11.0_f64.to_radians();
        let cam = [t.q[0] - 2.0 * deg.sin(), t.q[1] - 2.0 * deg.cos(), t.q[2]];
        assert!(
            ray_clear(cam, &t, 0.2, occ(vec![[10, 4, 11], [10, 3, 11]])),
            "own layer exempt"
        );
        assert!(
            !ray_clear(cam, &t, 0.2, occ(vec![[9, 4, 11]])),
            "f's layer blocks"
        );
        let level = [0.5, 1.1, 2.3];
        assert_eq!(t.front(), [8, 5, 11]);
        assert!(
            ray_clear(level, &t, 0.2, occ(vec![[8, 5, 11]])),
            "the front voxel is the face's own surface"
        );
        assert!(
            !ray_clear(level, &t, 0.2, occ(vec![[7, 5, 11]])),
            "two voxels in front: an occluder"
        );
        assert!(!ray_clear(
            level,
            &t,
            0.2,
            occ(vec![[8, 5, 11], [7, 5, 11]])
        ));
    }

    #[test]
    fn test_residue_witness_needs_front_reads_the_ray_not_the_cell() {
        let p = policy();
        let (f, u, front) = ([21, 30, 10], [22, 30, 10], [20, 30, 10]);
        let world = |front_state: u8| {
            let mut g = free_world([40, 60, 25]);
            set_box(&mut g, [22, 30, 10], [22, 30, 10], UNKNOWN);
            set_box(&mut g, [20, 30, 10], [20, 30, 10], front_state);
            g
        };
        let w = |pose: GVox| Witness {
            pose,
            target: target(f, u),
            quick: false,
        };
        let (head_on, oblique) = (w([10, 30, 9]), w([12, 40, 9]));
        assert_eq!(head_on.target.front(), front);
        let cam = |w: &Witness| camera_at(centre(w.pose, 0.2), w.target.q);
        let g = world(OCCUPIED);
        assert!(witness_holds(&g, &head_on, &p), "THE RAY (b) admits it");
        assert!(witness_needs_front(&g, &head_on, &p));
        assert_eq!(
            ray_walk::<false>(cam(&head_on), &head_on.target, 0.2, |c| {
                g.get_voxel_world(c) == Some(OCCUPIED)
            }),
            Some(front),
            "without the exemption: blocked by the front voxel"
        );
        assert!(witness_holds(&g, &oblique, &p));
        assert!(
            !witness_needs_front(&g, &oblique, &p),
            "the ray, not the cell"
        );
        assert_eq!(
            ray_walk::<false>(cam(&oblique), &oblique.target, 0.2, |c| {
                g.get_voxel_world(c) == Some(OCCUPIED)
            }),
            None,
            "clear without the exemption"
        );
        let (c, q) = (cam(&oblique), oblique.target.q);
        let (lo, hi) = ([4.0, 6.0, 2.0], [4.2, 6.2, 2.2]);
        assert!(
            !segment_meets_box(c, q, lo, hi, 0.05),
            "clear of it grown by 5 cm"
        );
        assert!(segment_meets_box(c, q, lo, hi, 0.06), "… not by 6 cm");
        let g = world(FREE);
        assert!(witness_holds(&g, &head_on, &p));
        assert!(!witness_needs_front(&g, &head_on, &p));
        let mut g = world(OCCUPIED);
        set_box(&mut g, [15, 30, 10], [15, 30, 10], OCCUPIED);
        assert!(!witness_holds(&g, &head_on, &p));
        assert_eq!(
            ray_blocker(cam(&head_on), &head_on.target, 0.2, |c| {
                g.get_voxel_world(c) == Some(OCCUPIED)
            }),
            Some([15, 30, 10])
        );
        assert!(!witness_needs_front(&g, &head_on, &p));
        let mut g = world(OCCUPIED);
        g.recenter(21.0 * 0.2 + 4.0, 6.0, 2.5);
        assert_eq!(g.origin_voxel(), [21, 0, 0]);
        assert_eq!(g.get_voxel_world(front), None, "out of the window");
        assert_eq!(g.get_voxel_world(f), Some(FREE));
        assert_eq!(g.remembered_state(front), Some(OCCUPIED), "frozen");
        assert!(witness_holds(&g, &head_on, &p), "through the reach");
        assert!(witness_needs_front(&g, &head_on, &p), "the routing reach");
        let window = ResiduePolicy {
            corridor: CorridorPolicy::dilated(2, 2.0),
            ..p
        };
        assert_eq!(window.reach(), CorridorReach::Window);
        assert!(!witness_needs_front(&g, &head_on, &window));
    }

    #[test]
    fn test_residue_slot_is_residue_and_an_open_face_is_not() {
        let (g, cells, drone) = slot_world();
        let p = policy();
        let v = residue_search(&cells, &g, &p, &[drone]);
        let ResidueVerdict::Residue(proof) = v else {
            panic!("the slot: {v:?}");
        };
        assert_eq!(proof.targets.len(), 45, "one east face per member");
        assert!(proof
            .targets
            .iter()
            .all(|t| t.axis == 0 && t.sign == 1 && t.u[0] == 22));
        let (lo, hi) = (proof.bounds.lo, proof.bounds.hi);
        let r = 2;
        let mut flyable = std::collections::HashSet::new();
        for z in 5..=17 {
            for y in lo[1] + r + 1..=hi[1] - r - 1 {
                for x in lo[0] + r + 1..=hi[0] - r - 1 {
                    let gv = [x, y, z];
                    if flyable_on_grid(&g, gv, &p) {
                        flyable.insert(gv);
                    }
                }
            }
        }
        let seed = drone.map(|v| (v / 0.2).floor() as i32);
        let mut reach = std::collections::HashSet::from([seed]);
        let mut q = VecDeque::from([seed]);
        while let Some(c) = q.pop_front() {
            for d in 0..27 {
                let n = [c[0] + d % 3 - 1, c[1] + (d / 3) % 3 - 1, c[2] + d / 9 - 1];
                if flyable.contains(&n) && reach.insert(n) {
                    q.push_back(n);
                }
            }
        }
        assert_eq!(
            proof.poses,
            reach.len(),
            "every reachable flyable pose examined"
        );
        assert!(proof.poses > 4000, "non-vacuous: {}", proof.poses);
        assert!(proof.rays > 0);
        assert_eq!(proof.bounds.state([21, 30, 10]), Some(FREE));
        assert_eq!(proof.bounds.state([22, 30, 10]), Some(UNKNOWN));
        let g = opened(g);
        let v = residue_search(&cells, &g, &p, &[drone]);
        let ResidueVerdict::Observable(w) = v else {
            panic!("opened: {v:?}");
        };
        assert!(w.pose[0] < 19, "west of the wall: {w:?}");
        assert!(flyable_on_grid(&g, w.pose, &p));
        assert!(witness_holds(&g, &w, &p));
    }

    #[test]
    fn test_residue_every_doubt_keeps_a_cluster() {
        let (g, cells, drone) = slot_world();
        let p = policy();
        let no_band = ResiduePolicy {
            flight_band: None,
            ..p
        };
        assert_eq!(
            residue_search(&cells, &g, &no_band, &[drone]),
            ResidueVerdict::Doubt(DoubtReason::NoBand)
        );
        let mut outside = cells.clone();
        outside.push([45, 30, 10]);
        assert_eq!(
            residue_search(&outside, &g, &p, &[drone]),
            ResidueVerdict::Doubt(DoubtReason::MemberOutOfWindow)
        );
        // Cell 39 is the window's last x layer: its +x neighbour was never observed.
        assert_eq!(
            residue_search(&[[39, 30, 10]], &g, &p, &[drone]),
            ResidueVerdict::Doubt(DoubtReason::HorizonTarget)
        );
        let window = ResiduePolicy {
            corridor: CorridorPolicy::dilated(2, 2.0),
            ..p
        };
        assert_eq!(
            residue_search(&cells, &g, &window, &[drone]),
            ResidueVerdict::Doubt(DoubtReason::Unreadable)
        );
        let tight = ResiduePolicy { ray_budget: 1, ..p };
        assert_eq!(
            residue_search(&cells, &g, &tight, &[drone]),
            ResidueVerdict::Doubt(DoubtReason::Budget)
        );
        assert_eq!(
            residue_search(&[[5, 5, 10]], &g, &p, &[drone]),
            ResidueVerdict::Doubt(DoubtReason::NoTarget),
            "a member with no UNKNOWN face"
        );
        let mut h = g;
        h.set_voxel(5, 5, 18, UNKNOWN);
        assert_eq!(
            residue_search(&[[5, 5, 17]], &h, &p, &[drone]),
            ResidueVerdict::Doubt(DoubtReason::NoTarget),
            "z 3.7 m: above the gain band"
        );
    }

    fn closet_world(door: u8) -> (VoxelGrid, Vec<GVox>, [f32; 3]) {
        let (g, cells, drone) = slot_world();
        let mut g = opened(g);
        set_box(&mut g, [23, 10, 0], [23, 50, 24], OCCUPIED);
        set_box(&mut g, [12, 24, 0], [12, 36, 24], OCCUPIED);
        set_box(&mut g, [12, 24, 0], [19, 24, 24], OCCUPIED);
        set_box(&mut g, [12, 36, 0], [19, 36, 24], OCCUPIED);
        set_box(&mut g, [13, 36, 0], [17, 36, 24], door);
        (g, cells, drone)
    }

    fn closet_cells(g: &VoxelGrid, p: &ResiduePolicy) -> std::collections::HashSet<GVox> {
        let mut closet = std::collections::HashSet::from([[17, 30, 11]]);
        let mut q = VecDeque::from([[17, 30, 11]]);
        while let Some(c) = q.pop_front() {
            for d in 0..27 {
                let n = [c[0] + d % 3 - 1, c[1] + (d / 3) % 3 - 1, c[2] + d / 9 - 1];
                if flyable_on_grid(g, n, p) && closet.insert(n) {
                    q.push_back(n);
                }
            }
        }
        closet
    }

    #[test]
    fn test_residue_reachability_excludes_only_a_sealed_pocket() {
        let (mut g, cells, drone) = closet_world(OCCUPIED);
        let p = policy();
        let closet = closet_cells(&g, &p);
        assert!(
            closet.len() > 400 && closet.len() < QUICK_FLOOD_CELLS,
            "fixture: a closet below the flood bound ({})",
            closet.len()
        );
        let v = residue_search(&cells, &g, &p, &[drone]);
        let ResidueVerdict::Residue(proof) = v else {
            panic!("sealed: {v:?}");
        };
        assert!(
            proof.poses > 4000,
            "the rest of the map was searched: {}",
            proof.poses
        );
        let node = [3.5, 6.1, 2.3];
        let v = residue_search(&cells, &g, &p, &[drone, node]);
        assert!(
            matches!(v, ResidueVerdict::Observable(w) if closet.contains(&w.pose)),
            "a pose in the closet: {v:?}"
        );
        set_box(&mut g, [13, 36, 0], [17, 36, 24], FREE);
        let v = residue_search(&cells, &g, &p, &[drone]);
        assert!(matches!(v, ResidueVerdict::Observable(_)), "{v:?}");
    }

    #[test]
    fn test_residue_reachability_crosses_never_imaged_space_like_a_route() {
        let p = policy();
        let world = |door: u8| {
            let (mut g, cells, drone) = slot_world();
            set_box(&mut g, [23, 10, 0], [23, 50, 24], OCCUPIED);
            set_box(&mut g, [19, 26, 0], [19, 30, 24], FREE);
            set_box(&mut g, [11, 25, 0], [11, 40, 24], OCCUPIED);
            set_box(&mut g, [11, 25, 0], [19, 25, 24], OCCUPIED);
            set_box(&mut g, [11, 40, 0], [19, 40, 24], OCCUPIED);
            set_box(&mut g, [12, 40, 0], [16, 40, 24], door);
            (g, cells, drone)
        };
        let (g, cells, drone) = world(UNKNOWN);
        let mut closet = std::collections::HashSet::from([[15, 33, 11]]);
        let mut q = VecDeque::from([[15, 33, 11]]);
        while let Some(c) = q.pop_front() {
            for d in 0..27 {
                let n = [c[0] + d % 3 - 1, c[1] + (d / 3) % 3 - 1, c[2] + d / 9 - 1];
                if flyable_on_grid(&g, n, &p) && closet.insert(n) {
                    q.push_back(n);
                }
            }
        }
        assert!(
            closet.len() > 100 && closet.len() < QUICK_FLOOD_CELLS,
            "fixture: the closet ({})",
            closet.len()
        );
        assert!(!closet.contains(&drone.map(|v| (v / 0.2).floor() as i32)));
        let v = residue_search(&cells, &g, &p, &[drone]);
        assert!(
            matches!(v, ResidueVerdict::Observable(w) if closet.contains(&w.pose)),
            "an UNKNOWN door: {v:?}"
        );
        let (room, inside): ([f32; 3], [f32; 3]) = ([2.9, 8.9, 2.3], [2.9, 7.3, 2.3]);
        assert!(closet.contains(&inside.map(|v| (v / 0.2).floor() as i32)));
        assert!(
            g.corridor_clear(room, inside, p.corridor),
            "one routing hop from the room through the unknown door"
        );
        let (g, cells, drone) = world(OCCUPIED);
        assert!(!g.corridor_clear(room, inside, p.corridor));
        let v = residue_search(&cells, &g, &p, &[drone]);
        assert!(
            matches!(v, ResidueVerdict::Residue(_)),
            "a solid door: {v:?}"
        );
    }

    #[test]
    fn test_residue_a_seed_inside_the_shell_reaches_its_pocket() {
        let p = policy();
        let (g, cells, _) = closet_world(OCCUPIED);
        let drone: [f32; 3] = [2.7, 6.1, 2.3];
        let cell = drone.map(|v| (v / 0.2).floor() as i32);
        assert_eq!(cell, [13, 30, 11]);
        assert!(
            (0..27).all(|d| !flyable_on_grid(
                &g,
                [
                    cell[0] + d % 3 - 1,
                    cell[1] + (d / 3) % 3 - 1,
                    cell[2] + d / 9 - 1
                ],
                &p
            )),
            "fixture: every cell round the drone lies within the shell"
        );
        let closet = closet_cells(&g, &p);
        let v = residue_search(&cells, &g, &p, &[drone]);
        assert!(
            matches!(v, ResidueVerdict::Observable(w) if closet.contains(&w.pose)),
            "{v:?}"
        );
        assert!(matches!(
            residue_search(&cells, &g, &p, &[]),
            ResidueVerdict::Residue(_)
        ));
    }

    #[test]
    fn test_residue_weakened_reads_only_changes_that_could_admit_a_witness() {
        let p = policy();
        let world = || {
            let (mut g, cells, drone) = slot_world();
            g.set_voxel(5, 5, 22, UNKNOWN);
            g.set_voxel(5, 5, 10, UNKNOWN);
            (g, cells, drone)
        };
        let (g, cells, drone) = world();
        let ResidueVerdict::Residue(proof) = residue_search(&cells, &g, &p, &[drone]) else {
            panic!("the slot is residue");
        };
        assert!(!weakened(&proof, &g, &p, None), "unchanged");
        let probe = |f: &dyn Fn(&mut VoxelGrid), region: Option<(GVox, GVox)>| {
            let (mut h, _, _) = world();
            f(&mut h);
            weakened(&proof, &h, &p, region)
        };
        assert!(
            !probe(&|h| h.set_voxel(6, 6, 10, OCCUPIED), None),
            "FREE → OCCUPIED"
        );
        assert!(
            !probe(&|h| h.set_voxel(5, 5, 10, OCCUPIED), None),
            "UNKNOWN → OCCUPIED"
        );
        assert!(
            !probe(&|h| h.set_voxel(5, 5, 22, FREE), None),
            "new FREE above the band (4.5 m)"
        );
        assert!(
            probe(&|h| h.set_voxel(5, 5, 10, FREE), None),
            "new FREE at a band level"
        );
        assert!(
            probe(&|h| h.set_voxel(19, 40, 10, FREE), None),
            "an OCCUPIED voxel gone"
        );
        assert!(
            probe(&|h| h.set_voxel(19, 40, 18, FREE), None),
            "an occluder above the band gone"
        );
        assert!(
            probe(&|h| h.set_voxel(22, 30, 10, OCCUPIED), None),
            "a target imaged"
        );
        let gone = |h: &mut VoxelGrid| h.set_voxel(19, 40, 10, FREE);
        assert!(!probe(&gone, Some(([0, 0, 0], [5, 59, 24]))));
        assert!(probe(&gone, Some(([19, 40, 10], [19, 40, 10]))));
    }

    #[test]
    fn test_residue_search_agrees_with_brute_force_on_random_worlds() {
        use crate::sampler::Pcg32;
        let mut rng = Pcg32::new(0x0b5e_0001);
        let mut r = |lo: i32, hi: i32| lo + (rng.next_u32() % (hi - lo + 1) as u32) as i32;
        let p = policy();
        let (mut residue, mut observable) = (0, 0);
        for _ in 0..30 {
            let mut g = free_world([30, 30, 22]);
            for _ in 0..r(1, 4) {
                let (x, y) = (r(1, 28), r(1, 28));
                if r(0, 1) == 0 {
                    let len = r(3, 14);
                    let hi = if r(0, 1) == 0 {
                        [(x + len).min(29), y, 21]
                    } else {
                        [x, (y + len).min(29), 21]
                    };
                    set_box(
                        &mut g,
                        [x as usize, y as usize, 0],
                        hi.map(|v| v as usize),
                        OCCUPIED,
                    );
                } else {
                    set_box(
                        &mut g,
                        [x as usize, y as usize, 0],
                        [(x + 1).min(29) as usize, (y + 1).min(29) as usize, 21],
                        OCCUPIED,
                    );
                }
            }
            let (w, len) = (r(1, 2), r(6, 24));
            let (sx, sy) = (r(1, 28 - len.min(26)), r(4, 22));
            let far = sy + w + 1;
            set_box(
                &mut g,
                [sx as usize, sy as usize, 0],
                [(sx + len).min(29) as usize, sy as usize, 21],
                OCCUPIED,
            );
            set_box(
                &mut g,
                [sx as usize, far as usize, 0],
                [(sx + len).min(29) as usize, far as usize, 21],
                OCCUPIED,
            );
            for y in sy + 1..far {
                set_box(
                    &mut g,
                    [sx as usize, y as usize, 0],
                    [(sx + len).min(29) as usize, y as usize, 21],
                    FREE,
                );
            }
            let off = r(0, len - 2);
            let (px, pz) = (sx + off, r(6, 13));
            set_box(
                &mut g,
                [px as usize, far as usize, pz as usize],
                [(px + 2).min(29) as usize, far as usize, (pz + 2) as usize],
                UNKNOWN,
            );
            let mut cells = Vec::new();
            for z in pz..=pz + 2 {
                for x in px..=(px + 2).min(29) {
                    cells.push([x, far - 1, z]);
                }
            }
            let drone = loop {
                let c = [r(1, 28), r(1, 28), 11];
                if flyable_on_grid(&g, c, &p) {
                    break c.map(|v| (v as f32 + 0.5) * 0.2);
                }
            };
            let v = residue_search(&cells, &g, &p, &[drone]);
            // Brute force: the never-observed ring outside the window is transit.
            let ts = targets(&cells, &g, p.gain_band).expect("targets");
            let in_region = |n: GVox| {
                (-3..=32).contains(&n[0]) && (-3..=32).contains(&n[1]) && (5..=17).contains(&n[2])
            };
            let transit = |n: GVox| {
                in_region(n)
                    && matches!(g.remembered_state(n), Some(FREE) | Some(UNKNOWN))
                    && !g.occupied_within(n, 2, CorridorReach::Remembered)
            };
            let seed = drone.map(|v| (v / 0.2).floor() as i32);
            let mut flood = std::collections::HashSet::new();
            let mut q = VecDeque::new();
            for d in 0..125 {
                let n = [
                    seed[0] + d % 5 - 2,
                    seed[1] + (d / 5) % 5 - 2,
                    seed[2] + d / 25 - 2,
                ];
                if in_region(n)
                    && g.remembered_state(n).is_some_and(|s| s != OCCUPIED)
                    && flood.insert(n)
                {
                    q.push_back(n);
                }
            }
            for z in 5..=17 {
                for a in -3..=32 {
                    for n in [[a, -3, z], [a, 32, z], [-3, a, z], [32, a, z]] {
                        assert!(transit(n), "the outer ring is transit");
                        if flood.insert(n) {
                            q.push_back(n);
                        }
                    }
                }
            }
            while let Some(c) = q.pop_front() {
                for d in 0..27 {
                    let n = [c[0] + d % 3 - 1, c[1] + (d / 3) % 3 - 1, c[2] + d / 9 - 1];
                    if transit(n) && flood.insert(n) {
                        q.push_back(n);
                    }
                }
            }
            let reach: std::collections::HashSet<GVox> = flood
                .into_iter()
                .filter(|&c| flyable_on_grid(&g, c, &p))
                .collect();
            let occ = |c: GVox| g.remembered_state(c) == Some(OCCUPIED);
            let brute = reach.iter().any(|&pose| {
                ts.iter().any(|t| {
                    let cam = camera_at(centre(pose, 0.2), t.q);
                    geometry_admits(cam, t, f64::from(RESIDUE_RANGE_M))
                        && ray_clear(cam, t, 0.2, occ)
                })
            });
            match v {
                ResidueVerdict::Residue(ref proof) => {
                    assert!(!brute, "a Residue verdict with a brute-force witness");
                    assert_eq!(proof.poses, reach.len(), "every reachable pose examined");
                    residue += 1;
                }
                ResidueVerdict::Observable(w) => {
                    assert!(witness_holds(&g, &w, &p));
                    if !w.quick {
                        assert!(
                            reach.contains(&w.pose),
                            "the full search's witness is reachable"
                        );
                    }
                    observable += 1;
                }
                ResidueVerdict::Doubt(d) => panic!("doubt on a small world: {d:?}"),
            }
            if brute {
                assert!(
                    matches!(v, ResidueVerdict::Observable(_)),
                    "a witness the search lost"
                );
            }
        }
        assert!(
            residue >= 3 && observable >= 3,
            "both kinds: {residue} residue, {observable} observable"
        );
    }

    #[test]
    fn test_residue_prefilter_never_rejects_an_admitted_pair() {
        use crate::sampler::Pcg32;
        let mut rng = Pcg32::new(0x0b5e_0002);
        let mut u = || f64::from(rng.next_u32()) / f64::from(u32::MAX);
        let r = f64::from(RESIDUE_RANGE_M);
        let (mut admitted, mut rejected) = (0, 0);
        for k in 0..20_000 {
            let f = [10, 10, 10];
            let d = FACES[k % 6];
            let t = target(f, [f[0] + d[0], f[1] + d[1], f[2] + d[2]]);
            let spread = if k % 2 == 0 { 0.6 } else { 9.0 };
            let pc = [0, 1, 2].map(|a| t.q[a] + (u() * 2.0 - 1.0) * spread);
            let cam = camera_at(pc, t.q);
            if geometry_admits(cam, &t, r) {
                admitted += 1;
                assert!(may_admit(pc, &t, r), "pair {k}: {pc:?} → {t:?}");
            } else if !may_admit(pc, &t, r) {
                rejected += 1;
            }
        }
        assert!(
            admitted > 2000 && rejected > 3000,
            "{admitted} / {rejected}"
        );
    }

    #[test]
    fn test_residue_blocker_cuboid_never_enters_the_own_layer() {
        let t = target([9, 5, 10], [10, 5, 10]);
        let occ = |c: GVox| {
            (6..=14).contains(&c[0]) && (0..=3).contains(&c[1]) && (5..=15).contains(&c[2])
        };
        let (lo, hi) = grow_cuboid([8, 2, 10], &t, &occ);
        assert_eq!((lo, hi), ([6, 0, 5], [9, 3, 15]), "stops at x 9");
        let (lo, hi) = grow_cuboid([12, 2, 10], &t, &occ);
        assert_eq!((lo, hi), ([11, 0, 5], [14, 3, 15]), "stops at x 11");
        let ty = target([9, 5, 10], [9, 6, 10]);
        let (lo, hi) = grow_cuboid([8, 2, 10], &ty, &occ);
        assert_eq!((lo, hi), ([6, 0, 5], [14, 3, 15]));
        let front = |c: GVox| {
            (4..=8).contains(&c[0]) && (4..=6).contains(&c[1]) && (8..=12).contains(&c[2])
        };
        assert_eq!(
            grow_cuboid([5, 5, 10], &t, &front),
            ([4, 4, 8], [7, 6, 12]),
            "stops short of the front voxel"
        );
    }

    /// The slot world with its window moved 30 cells north; 20 of 45 members leave it.
    fn moved_slot_world() -> (VoxelGrid, Vec<GVox>, [f32; 3]) {
        let (mut g, cells, drone) = slot_world();
        g.recenter(4.0, 12.0, 2.5);
        assert_eq!(g.origin_voxel(), [0, 30, 0]);
        (g, cells, drone)
    }

    #[test]
    fn test_residue_held_targets_read_members_and_faces_through_the_reach() {
        let p = policy();
        let mem = CorridorReach::Remembered;
        let (g, cells, drone) = slot_world();
        let first = targets(&cells, &g, p.gain_band).expect("in the window");
        assert_eq!(first.len(), 45);
        assert_eq!(
            held_targets(&cells, &g, p.gain_band, mem),
            Ok(first.clone())
        );
        let (g, cells, _) = moved_slot_world();
        let out = cells
            .iter()
            .filter(|&&c| g.get_voxel_world(c).is_none())
            .count();
        assert_eq!(out, 20, "20 members out of the window");
        assert_eq!(
            targets(&cells, &g, p.gain_band),
            Err(DoubtReason::MemberOutOfWindow)
        );
        assert_eq!(
            held_targets(&cells, &g, p.gain_band, mem),
            Ok(first.clone())
        );
        assert_eq!(
            residue_search(&cells, &g, &p, &[drone]),
            ResidueVerdict::Doubt(DoubtReason::MemberOutOfWindow),
            "a first proof: a doubt"
        );
        let (v, rays) = residue_reprove_counted(&cells, &g, &p, &[drone]);
        let ResidueVerdict::Residue(proof) = v else {
            panic!("the re-proof through the remembered map: {v:?}");
        };
        assert_eq!(proof.targets, first, "every pair, the frozen ones included");
        assert_eq!(proof.rays, rays, "the proof counts both tiers' rays");
        assert_eq!(proof.range_m, RESIDUE_RANGE_M);
        assert_eq!(
            held_targets(&cells, &g, p.gain_band, CorridorReach::Window),
            Err(DoubtReason::Unreadable)
        );
        let (mut g, cells, _) = moved_slot_world();
        g.set_voxel(21, 2, 10, OCCUPIED);
        assert_eq!(
            held_targets(&cells, &g, p.gain_band, mem),
            Err(DoubtReason::MemberChanged)
        );
        let (mut g, cells, _) = slot_world();
        set_box(&mut g, [22, 26, 8], [22, 34, 12], OCCUPIED);
        assert_eq!(
            held_targets(&cells, &g, p.gain_band, mem),
            Err(DoubtReason::NoTarget)
        );
        let (mut g, mut cells, _) = slot_world();
        set_box(&mut g, [21, 27, 4], [21, 27, 4], UNKNOWN);
        cells.push([21, 27, 5]);
        let uz = (4.0_f32 + 0.5) * g.resolution();
        assert!(!in_band(uz, p.gain_band) && in_band(uz, None));
        assert_eq!(targets(&cells, &g, p.gain_band), Ok(first.clone()));
        assert_eq!(
            held_targets(&cells, &g, p.gain_band, mem),
            Ok(first.clone())
        );
        assert_eq!(
            held_targets(&cells, &g, None, mem).map(|t| t.len()),
            Ok(46),
            "unbanded, the face counts"
        );
        g.recenter(4.0, 12.0, 2.5);
        assert_eq!(g.get_voxel_world([21, 27, 4]), None, "frozen out");
        assert_eq!(
            held_targets(&cells, &g, p.gain_band, mem),
            Ok(first.clone())
        );
    }

    /// A 0.6 m dead-end channel from x `mouth`; its unimaged end face is seen only from the room.
    fn funnel_world(mouth: usize) -> (VoxelGrid, Vec<GVox>, [f32; 3]) {
        let mut g = free_world([120, 40, 25]);
        set_box(&mut g, [mouth, 18, 0], [119, 18, 24], OCCUPIED);
        set_box(&mut g, [mouth, 22, 0], [119, 22, 24], OCCUPIED);
        set_box(&mut g, [111, 18, 0], [119, 22, 24], OCCUPIED);
        set_box(&mut g, [111, 19, 8], [111, 21, 12], UNKNOWN);
        let mut cells = Vec::new();
        for z in 8..=12 {
            for y in 19..=21 {
                cells.push([110, y, z]);
            }
        }
        (g, cells, [2.0, 4.0, 2.3])
    }

    #[test]
    fn test_residue_full_range_sees_a_face_only_a_far_pose_images() {
        let (g, cells, drone) = funnel_world(50);
        let p = policy();
        let parent = ResiduePolicy { range_m: 8.0, ..p };
        let v = residue_search(&cells, &g, &parent, &[drone]);
        assert!(matches!(v, ResidueVerdict::Residue(_)), "the parent: {v:?}");
        let v = residue_search(&cells, &g, &p, &[drone]);
        let ResidueVerdict::Observable(w) = v else {
            panic!("the full range: {v:?}");
        };
        assert!(w.pose[0] <= 47 && !w.quick, "a room pose: {w:?}");
        let cam = camera_at(centre(w.pose, 0.2), w.target.q);
        let d = (0..3)
            .map(|k| (cam[k] - w.target.q[k]).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(d > 8.0 && d <= f64::from(RESIDUE_RANGE_M), "{d}");
        assert!(witness_holds(&g, &w, &p));
        let (mut g, cells, drone) = funnel_world(50);
        set_box(&mut g, [50, 19, 0], [50, 21, 24], OCCUPIED);
        for pol in [parent, p] {
            assert!(matches!(
                residue_search(&cells, &g, &pol, &[drone]),
                ResidueVerdict::Residue(_)
            ));
        }
    }

    #[test]
    fn test_residue_window_bound_excludes_poses_the_window_cannot_hold() {
        let bounded = ResiduePolicy {
            window_reach_m: 14.0,
            ..policy()
        };
        let (g, cells, drone) = funnel_world(40);
        assert!(matches!(
            residue_search(&cells, &g, &bounded, &[drone]),
            ResidueVerdict::Residue(_)
        ));
        let v = residue_search(&cells, &g, &policy(), &[drone]);
        assert!(
            matches!(v, ResidueVerdict::Observable(w) if w.pose[0] <= 37),
            "unbounded: {v:?}"
        );
        let (g, cells, drone) = funnel_world(50);
        assert!(matches!(
            residue_search(&cells, &g, &bounded, &[drone]),
            ResidueVerdict::Observable(_)
        ));
    }

    /// Release only: the brute force takes minutes unoptimised.
    #[test]
    #[ignore]
    fn test_residue_tiers_agree_with_brute_force_at_the_full_range() {
        if cfg!(debug_assertions) {
            return;
        }
        use crate::sampler::Pcg32;
        let mut rng = Pcg32::new(0x0b5e_0003);
        let mut r = |lo: i32, hi: i32| lo + (rng.next_u32() % (hi - lo + 1) as u32) as i32;
        let p = ResiduePolicy {
            window_reach_m: 14.0,
            ..policy()
        };
        let (mut residue, mut observable, mut far) = (0, 0, 0);
        for _ in 0..12 {
            let w = r(1, 3);
            let mouth = r(30, 100) as usize;
            let mut g = free_world([120, 40, 25]);
            let (ylo, yhi) = (20 - (w + 1) / 2, 20 - (w + 1) / 2 + w - 1);
            set_box(
                &mut g,
                [mouth, (ylo - 1) as usize, 0],
                [119, (ylo - 1) as usize, 24],
                OCCUPIED,
            );
            set_box(
                &mut g,
                [mouth, (yhi + 1) as usize, 0],
                [119, (yhi + 1) as usize, 24],
                OCCUPIED,
            );
            set_box(
                &mut g,
                [111, (ylo - 1) as usize, 0],
                [119, (yhi + 1) as usize, 24],
                OCCUPIED,
            );
            set_box(
                &mut g,
                [111, ylo as usize, 8],
                [111, yhi as usize, 12],
                UNKNOWN,
            );
            let (cx, cy) = (r(5, (mouth as i32 - 6).max(6)), r(2, 37));
            if r(0, 1) == 0 {
                let hi = (cy + r(3, 20)).min(39);
                set_box(
                    &mut g,
                    [cx as usize, cy as usize, 0],
                    [cx as usize, hi as usize, 24],
                    OCCUPIED,
                );
            } else {
                set_box(
                    &mut g,
                    [cx as usize, cy as usize, 0],
                    [(cx + 1) as usize, (cy + 1).min(39) as usize, 24],
                    OCCUPIED,
                );
            }
            let mut cells = Vec::new();
            for z in 8..=12 {
                for y in ylo..=yhi {
                    cells.push([110, y, z]);
                }
            }
            let drone = loop {
                let c = [r(1, (mouth as i32 - 4).max(2)), r(1, 38), 11];
                if flyable_on_grid(&g, c, &p) {
                    break c.map(|v| (v as f32 + 0.5) * 0.2);
                }
            };
            let v = residue_search(&cells, &g, &p, &[drone]);
            if let ResidueVerdict::Observable(w) = v {
                assert!(witness_holds(&g, &w, &p));
                let cam = camera_at(centre(w.pose, 0.2), w.target.q);
                let d = (0..3)
                    .map(|k| (cam[k] - w.target.q[k]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                far += usize::from(d > f64::from(RESIDUE_NEAR_TIER_M));
                observable += 1;
                continue;
            }
            let ts = targets(&cells, &g, p.gain_band).expect("targets");
            let (plo, phi) = pose_box(
                &ts,
                0.2,
                f64::from(p.range_m),
                f64::from(p.window_reach_m),
                5,
                17,
            );
            let in_box = |n: GVox| (0..3).all(|k| n[k] >= plo[k] && n[k] <= phi[k]);
            let transit = |n: GVox| {
                in_box(n)
                    && matches!(g.remembered_state(n), Some(FREE) | Some(UNKNOWN))
                    && !g.occupied_within(n, 2, CorridorReach::Remembered)
            };
            let seed = drone.map(|v| (v / 0.2).floor() as i32);
            let mut flood = std::collections::HashSet::new();
            let mut q = VecDeque::new();
            for d in 0..125 {
                let n = [
                    seed[0] + d % 5 - 2,
                    seed[1] + (d / 5) % 5 - 2,
                    seed[2] + d / 25 - 2,
                ];
                if in_box(n)
                    && g.remembered_state(n).is_some_and(|s| s != OCCUPIED)
                    && flood.insert(n)
                {
                    q.push_back(n);
                }
            }
            for z in plo[2]..=phi[2] {
                for y in plo[1]..=phi[1] {
                    for x in plo[0]..=phi[0] {
                        let edge = x == plo[0] || x == phi[0] || y == plo[1] || y == phi[1];
                        if edge && transit([x, y, z]) && flood.insert([x, y, z]) {
                            q.push_back([x, y, z]);
                        }
                    }
                }
            }
            while let Some(c) = q.pop_front() {
                for d in 0..27 {
                    let n = [c[0] + d % 3 - 1, c[1] + (d / 3) % 3 - 1, c[2] + d / 9 - 1];
                    if transit(n) && flood.insert(n) {
                        q.push_back(n);
                    }
                }
            }
            let reach: Vec<GVox> = flood
                .into_iter()
                .filter(|&c| flyable_on_grid(&g, c, &p))
                .collect();
            let occ = |c: GVox| g.remembered_state(c) == Some(OCCUPIED);
            let range = f64::from(p.range_m);
            let witness = reach.iter().any(|&pose| {
                ts.iter().any(|t| {
                    let cam = camera_at(centre(pose, 0.2), t.q);
                    geometry_admits(cam, t, range) && ray_clear(cam, t, 0.2, occ)
                })
            });
            let ResidueVerdict::Residue(ref proof) = v else {
                panic!("doubt: {v:?}");
            };
            assert!(!witness, "a Residue verdict with a brute-force witness");
            assert_eq!(proof.poses, reach.len(), "every reachable pose examined");
            residue += 1;
        }
        assert!(
            residue >= 2 && observable >= 2 && far >= 1,
            "{residue} residue, {observable} observable, {far} beyond 8 m"
        );
    }

    #[test]
    fn test_residue_a_component_leaving_the_box_is_reachable_without_a_seed() {
        let mut g = free_world([200, 200, 25]);
        set_box(&mut g, [99, 80, 0], [99, 120, 24], OCCUPIED);
        set_box(&mut g, [102, 80, 0], [103, 120, 24], OCCUPIED);
        set_box(&mut g, [102, 96, 8], [102, 104, 12], UNKNOWN);
        let mut cells = Vec::new();
        for z in 8..=12 {
            for y in 96..=104 {
                cells.push([101, y, z]);
            }
        }
        let p = policy();
        let v = residue_search(&cells, &g, &p, &[]);
        let ResidueVerdict::Residue(proof) = v else {
            panic!("closed: {v:?}");
        };
        let (lo, hi) = (proof.bounds.lo, proof.bounds.hi);
        let mut n = 0;
        for z in 5..=17 {
            for y in lo[1] + 3..=hi[1] - 3 {
                for x in lo[0] + 3..=hi[0] - 3 {
                    n += usize::from(flyable_on_grid(&g, [x, y, z], &p));
                }
            }
        }
        assert!(n > 20_000, "fixture: a big room ({n})");
        assert_eq!(
            proof.poses, n,
            "the whole room reached from the box's boundary"
        );
        set_box(&mut g, [99, 94, 0], [99, 106, 24], FREE);
        let v = residue_search(&cells, &g, &p, &[]);
        assert!(
            matches!(v, ResidueVerdict::Observable(w) if w.pose[0] < 99),
            "{v:?}"
        );
    }

    /// Runs `job` in `slice`-unit calls: (result, call count, largest overrun past a slice).
    fn sliced(mut job: ProofJob, g: &VoxelGrid, slice: u64) -> ((ResidueVerdict, u64), usize, u64) {
        let (mut calls, mut over) = (0, 0);
        loop {
            calls += 1;
            let mut m = Meter::new(slice);
            let out = job.step(g, &mut m);
            over = over.max(m.spent().saturating_sub(slice));
            if let Some(o) = out {
                assert!(job.ended_already(), "ended");
                assert!(job.step(g, &mut Meter::new(slice)).is_none(), "taken once");
                return (o, calls, over);
            }
            assert!(m.exhausted(), "an unfinished call spent its slice");
        }
    }

    fn random_slot_world(rng: &mut crate::sampler::Pcg32) -> (VoxelGrid, Vec<GVox>, [f32; 3]) {
        let mut r = |lo: i32, hi: i32| lo + (rng.next_u32() % (hi - lo + 1) as u32) as i32;
        let p = policy();
        let mut g = free_world([30, 30, 22]);
        for _ in 0..r(1, 4) {
            let (x, y) = (r(1, 28), r(1, 28));
            if r(0, 1) == 0 {
                let len = r(3, 14);
                let hi = if r(0, 1) == 0 {
                    [(x + len).min(29), y, 21]
                } else {
                    [x, (y + len).min(29), 21]
                };
                set_box(
                    &mut g,
                    [x as usize, y as usize, 0],
                    hi.map(|v| v as usize),
                    OCCUPIED,
                );
            } else {
                set_box(
                    &mut g,
                    [x as usize, y as usize, 0],
                    [(x + 1).min(29) as usize, (y + 1).min(29) as usize, 21],
                    OCCUPIED,
                );
            }
        }
        let (w, len) = (r(1, 2), r(6, 24));
        let (sx, sy) = (r(1, 28 - len.min(26)), r(4, 22));
        let far = sy + w + 1;
        set_box(
            &mut g,
            [sx as usize, sy as usize, 0],
            [(sx + len).min(29) as usize, sy as usize, 21],
            OCCUPIED,
        );
        set_box(
            &mut g,
            [sx as usize, far as usize, 0],
            [(sx + len).min(29) as usize, far as usize, 21],
            OCCUPIED,
        );
        for y in sy + 1..far {
            set_box(
                &mut g,
                [sx as usize, y as usize, 0],
                [(sx + len).min(29) as usize, y as usize, 21],
                FREE,
            );
        }
        let off = r(0, len - 2);
        let (px, pz) = (sx + off, r(6, 13));
        set_box(
            &mut g,
            [px as usize, far as usize, pz as usize],
            [(px + 2).min(29) as usize, far as usize, (pz + 2) as usize],
            UNKNOWN,
        );
        let mut cells = Vec::new();
        for z in pz..=pz + 2 {
            for x in px..=(px + 2).min(29) {
                cells.push([x, far - 1, z]);
            }
        }
        let drone = loop {
            let c = [r(1, 28), r(1, 28), 11];
            if flyable_on_grid(&g, c, &p) {
                break c.map(|v| (v as f32 + 0.5) * 0.2);
            }
        };
        (g, cells, drone)
    }

    #[test]
    fn test_residue_job_sliced_is_the_unsliced_search_on_random_worlds() {
        let mut rng = crate::sampler::Pcg32::new(0x0b5e_51ce);
        let base = ResiduePolicy {
            window_reach_m: 9.0,
            ..policy()
        };
        let policies = [
            base,
            ResiduePolicy {
                range_m: 8.0,
                ..base
            },
            ResiduePolicy {
                ray_budget: 40,
                ..base
            },
        ];
        let (mut residue, mut quick, mut exhaustive_w, mut budget, mut multi) = (0, 0, 0, 0, 0);
        let mut worst_over = 0;
        for k in 0..21 {
            let (g, cells, drone) = if k < 20 {
                random_slot_world(&mut rng)
            } else {
                slot_world()
            };
            for p in &policies {
                let parent = parent_search_counted(&cells, &g, p, &[drone]);
                assert_eq!(
                    ProofJob::first(&cells, &g, p, &[drone]).run(&g),
                    parent,
                    "whole"
                );
                for slice in [1_009, 65_536, 2_000_000] {
                    let (out, calls, over) =
                        sliced(ProofJob::first(&cells, &g, p, &[drone]), &g, slice);
                    assert_eq!(out, parent, "slice {slice}");
                    multi += usize::from(calls > 1);
                    worst_over = worst_over.max(over);
                }
                let parent_re = parent_reprove_counted(&cells, &g, p, &[drone]);
                let (out, _, _) = sliced(ProofJob::reprove(&cells, &g, p, &[drone]), &g, 65_536);
                assert_eq!(out, parent_re, "re-proof");
                match parent.0 {
                    ResidueVerdict::Residue(_) => residue += 1,
                    ResidueVerdict::Observable(w) if w.quick => quick += 1,
                    ResidueVerdict::Observable(_) => exhaustive_w += 1,
                    ResidueVerdict::Doubt(DoubtReason::Budget) => budget += 1,
                    ResidueVerdict::Doubt(d) => panic!("doubt {d:?}"),
                }
            }
        }
        assert!(
            residue >= 3 && quick >= 3 && exhaustive_w >= 1 && budget >= 3,
            "every kind: {residue} / {quick} / {exhaustive_w} / {budget}"
        );
        assert!(multi >= 60, "{multi}");
        assert!(worst_over <= 3_000_000, "{worst_over}");
    }

    #[test]
    fn test_residue_job_one_unit_slices_end_in_the_parents_verdict() {
        let (_, cells, drone) = slot_world();
        let p = ResiduePolicy {
            range_m: 4.0,
            ..policy()
        };
        for (g, closed) in [(slot_world().0, true), (opened(slot_world().0), false)] {
            let parent = parent_search_counted(&cells, &g, &p, &[drone]);
            let (out, calls, _) = sliced(ProofJob::first(&cells, &g, &p, &[drone]), &g, 1);
            assert_eq!(out, parent);
            if closed {
                assert!(matches!(out.0, ResidueVerdict::Residue(_)), "{:?}", out.0);
                assert!(calls > 1_000, "{calls}");
            } else {
                assert!(
                    matches!(out.0, ResidueVerdict::Observable(w) if w.quick),
                    "{:?}",
                    out.0
                );
            }
        }
        let (g, cells, drone) = slot_world();
        let nb = ResiduePolicy {
            flight_band: None,
            ..p
        };
        let mut job = ProofJob::first(&cells, &g, &nb, &[drone]);
        assert_eq!(
            job.step(&g, &mut Meter::new(0)),
            Some((ResidueVerdict::Doubt(DoubtReason::NoBand), 0))
        );
        let out_of_window = [cells.clone(), vec![[500, 500, 10]]].concat();
        let mut job = ProofJob::first(&out_of_window, &g, &p, &[drone]);
        assert_eq!(
            job.step(&g, &mut Meter::new(0)),
            Some((ResidueVerdict::Doubt(DoubtReason::MemberOutOfWindow), 0))
        );
        let mut h = slot_world().0;
        h.set_voxel(21, 30, 10, OCCUPIED);
        let mut job = ProofJob::reprove(&cells, &h, &p, &[drone]);
        assert_eq!(
            job.step(&h, &mut Meter::new(0)),
            Some((ResidueVerdict::Doubt(DoubtReason::MemberChanged), 0))
        );
    }

    #[test]
    fn test_residue_job_full_tier_rests_on_one_snapshot() {
        let (g, cells, drone) = slot_world();
        let p = policy();
        let parent = parent_search_counted(&cells, &g, &p, &[drone]);
        assert!(
            matches!(parent.0, ResidueVerdict::Residue(_)),
            "fixture: residue"
        );
        let mut job = ProofJob::first(&cells, &g, &p, &[drone]);
        let mut calls = 0;
        while !job.stage_name().starts_with("full:") {
            assert!(
                job.step(&g, &mut Meter::new(50_000)).is_none(),
                "unfinished"
            );
            calls += 1;
        }
        assert_eq!(
            job.stage_name(),
            "full:read",
            "paused at the full tier's read"
        );
        assert!(calls > 1);
        let unchanged = job.clone();
        let (out, _, _) = sliced(unchanged, &g, 50_000);
        assert_eq!(out, parent, "on the unchanged map: the parent's residue");
        let o = opened(slot_world().0);
        let (out, _, _) = sliced(job, &o, 50_000);
        let ResidueVerdict::Observable(w) = out.0 else {
            panic!("the opening's witness: {:?}", out.0);
        };
        let cam = camera_at(centre(w.pose, 0.2), w.target.q);
        let d = (0..3)
            .map(|k| (w.target.q[k] - cam[k]).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(
            !w.quick && d <= f64::from(RESIDUE_NEAR_TIER_M),
            "a NEAR pair — one the near tier's snapshot had blocked: {w:?} at {d:.2} m"
        );
        assert!(witness_holds(&o, &w, &p));
        assert!(
            matches!(
                parent_search_counted(&cells, &o, &p, &[drone]).0,
                ResidueVerdict::Observable(_)
            ),
            "the parent on the opened map"
        );
    }

    #[test]
    fn test_residue_job_new_band_free_between_the_tiers_is_a_weaker_snapshot() {
        let p = policy();
        let world = || {
            let mut g = free_world([40, 60, 25]);
            set_box(&mut g, [22, 10, 0], [23, 50, 24], OCCUPIED);
            set_box(&mut g, [22, 26, 8], [22, 34, 12], UNKNOWN);
            set_box(&mut g, [9, 19, 0], [9, 41, 24], OCCUPIED);
            set_box(&mut g, [9, 19, 0], [21, 19, 24], OCCUPIED);
            set_box(&mut g, [9, 41, 0], [21, 41, 24], OCCUPIED);
            set_box(&mut g, [10, 20, 0], [20, 40, 24], UNKNOWN);
            g
        };
        let g = world();
        let mut cells = Vec::new();
        for z in 8..=12 {
            for y in 26..=34 {
                cells.push([21, y, z]);
            }
        }
        let seeds = [[1.5_f32, 6.0, 2.3], [2.9_f32, 6.1, 2.1]];
        assert!(
            matches!(
                parent_search_counted(&cells, &g, &p, &seeds).0,
                ResidueVerdict::Residue(_)
            ),
            "fixture: residue before the carve"
        );
        let mut carved = world();
        set_box(&mut carved, [12, 26, 5], [16, 34, 17], FREE);
        assert!(
            matches!(
                parent_search_counted(&cells, &carved, &p, &seeds).0,
                ResidueVerdict::Observable(_)
            ),
            "the parent on the carved map"
        );
        let mut job = ProofJob::first(&cells, &g, &p, &seeds);
        while !job.stage_name().starts_with("full:") {
            assert!(
                job.step(&g, &mut Meter::new(50_000)).is_none(),
                "unfinished"
            );
        }
        assert_eq!(job.stage_name(), "full:read");
        let (out, _, _) = sliced(job, &carved, 50_000);
        let ResidueVerdict::Observable(w) = out.0 else {
            panic!("the carved pocket's witness: {:?}", out.0);
        };
        assert!(witness_holds(&carved, &w, &p), "{w:?}");
    }

    #[test]
    fn test_residue_job_a_changed_target_face_is_a_weaker_snapshot() {
        let (g, cells, drone) = slot_world();
        let p = policy();
        let mut job = ProofJob::first(&cells, &g, &p, &[drone]);
        while !job.stage_name().starts_with("full:") {
            assert!(
                job.step(&g, &mut Meter::new(50_000)).is_none(),
                "unfinished"
            );
        }
        let (kept, _, _) = sliced(job.clone(), &g, 50_000);
        assert_eq!(
            kept,
            parent_search_counted(&cells, &g, &p, &[drone]),
            "unchanged: the parent's"
        );
        let mut h = slot_world().0;
        h.set_voxel(22, 30, 10, OCCUPIED);
        let (out, _, _) = sliced(job, &h, 50_000);
        let (ResidueVerdict::Residue(a), ResidueVerdict::Residue(b)) = (&kept.0, &out.0) else {
            panic!("residue both: {:?} / {:?}", kept.0, out.0);
        };
        assert!(
            b.rays > a.rays,
            "the near pairs tested again on one snapshot: {} vs {} rays",
            b.rays,
            a.rays
        );
        assert_eq!(out.1, b.rays);
    }

    #[test]
    fn test_residue_weak_scan_is_weakened_however_sliced() {
        let (g, cells, drone) = slot_world();
        let p = policy();
        let ResidueVerdict::Residue(proof) = residue_search(&cells, &g, &p, &[drone]) else {
            panic!("fixture: residue");
        };
        let mut rng = crate::sampler::Pcg32::new(0x5ca7_7e57);
        let mut r = |lo: i32, hi: i32| lo + (rng.next_u32() % (hi - lo + 1) as u32) as i32;
        let (mut weak, mut clean, mut missed) = (0, 0, 0);
        for _ in 0..40 {
            let mut h = slot_world().0;
            let mut last = [20, 30, 12];
            for _ in 0..r(0, 6) {
                let c = match r(0, 2) {
                    0 => [[19, 22, 23][r(0, 2) as usize], r(10, 50), r(0, 24)],
                    1 => [22, r(26, 34), r(8, 12)],
                    _ => [r(0, 39), r(0, 59), r(0, 24)],
                };
                let s = [FREE, OCCUPIED, UNKNOWN][r(0, 2) as usize];
                h.set_voxel(c[0] as usize, c[1] as usize, c[2] as usize, s);
                last = c;
            }
            let (lo, hi) = match r(0, 4) {
                0 | 1 => (
                    [0, 1, 2].map(|k| last[k] - r(0, 6)),
                    [0, 1, 2].map(|k| last[k] + r(0, 6)),
                ),
                2 | 3 => {
                    let lo = [r(-5, 30), r(-5, 50), r(0, 20)];
                    (lo, [lo[0] + r(0, 20), lo[1] + r(0, 30), lo[2] + r(0, 10)])
                }
                _ => ([400, 0, 0], [410, 10, 10]),
            };
            let want = weakened(&proof, &h, &p, Some((lo, hi)));
            let Some(scan) = WeakScan::new(&proof, (lo, hi)) else {
                assert!(!want, "a region missing the box reads nothing");
                missed += 1;
                continue;
            };
            assert!(scan.cells() > 0);
            for slice in [1_u64, 997, 50_000, u64::MAX] {
                let mut sc = scan.clone();
                let got = loop {
                    let mut m = Meter::new(slice);
                    if let Some(v) = sc.step(&proof, &h, &p, &mut m) {
                        break v;
                    }
                    assert!(m.exhausted(), "an unfinished call spent its slice");
                };
                assert_eq!(got, want, "slice {slice}");
            }
            if want {
                weak += 1;
            } else {
                clean += 1;
            }
        }
        assert!(
            weak >= 5 && clean >= 5 && missed >= 1,
            "{weak} / {clean} / {missed}"
        );
    }

    /// Release-only: meter units track wall time; run with `--release --ignored`.
    #[test]
    #[ignore]
    fn test_residue_slice_units_track_time_on_sealed_pockets() {
        if cfg!(debug_assertions) {
            return;
        }
        let p = policy();
        let barred = ResiduePolicy { vis_bar: true, ..p };
        type Job = (String, VoxelGrid, Vec<GVox>, [f32; 3], ResiduePolicy);
        let mut jobs: Vec<Job> = Vec::new();
        for (pol, tag) in [(p, ""), (barred, " (barred)")] {
            for room in 5..=12_usize {
                for patch in 1..=3_usize {
                    let mut g = free_world([100, 100, 25]);
                    let (lo, hi) = (40_usize, 40 + room + 1);
                    set_box(&mut g, [lo, lo, 0], [lo, hi, 24], OCCUPIED);
                    set_box(&mut g, [hi, lo, 0], [hi, hi, 24], OCCUPIED);
                    set_box(&mut g, [lo, lo, 0], [hi, lo, 24], OCCUPIED);
                    set_box(&mut g, [lo, hi, 0], [hi, hi, 24], OCCUPIED);
                    let y0 = (lo + hi) / 2 - (patch - 1) / 2;
                    set_box(
                        &mut g,
                        [hi, y0, 9],
                        [hi, y0 + patch - 1, 9 + patch - 1],
                        UNKNOWN,
                    );
                    let mut cells = Vec::new();
                    for y in y0..y0 + patch {
                        for z in 9..9 + patch {
                            cells.push([hi as i32 - 1, y as i32, z as i32]);
                        }
                    }
                    jobs.push((
                        format!("room {room} patch {patch}{tag}"),
                        g,
                        cells,
                        [2.0, 2.0, 2.3],
                        pol,
                    ));
                }
            }
            let mut rng = crate::sampler::Pcg32::new(0x0b5e_51ce);
            for k in 0..20 {
                let (g, cells, drone) = random_slot_world(&mut rng);
                jobs.push((format!("slot {k}{tag}"), g, cells, drone, pol));
            }
        }
        let mut worst: Vec<(f64, f64, String)> = Vec::new();
        let mut stages: std::collections::BTreeMap<String, (f64, u64)> = Default::default();
        for (name, g, cells, drone, pol) in &jobs {
            let tag = if pol.vis_bar { " (barred)" } else { "" };
            let runs: Vec<Vec<(String, f64, u64)>> = (0..3)
                .map(|_| {
                    let mut job = ProofJob::first(cells, g, pol, &[*drone]);
                    let mut calls = Vec::new();
                    loop {
                        let stage = job.stage_name();
                        let mut m = Meter::new(20_000_000);
                        let t = std::time::Instant::now();
                        let out = job.step(g, &mut m);
                        calls.push((stage, t.elapsed().as_secs_f64() * 1e3, m.spent()));
                        if out.is_some() {
                            break calls;
                        }
                    }
                })
                .collect();
            for i in 0..runs[0].len() {
                let ms = runs.iter().map(|c| c[i].1).fold(f64::INFINITY, f64::min);
                let (stage, _, units) = &runs[0][i];
                if *units >= 10_000_000 {
                    worst.push((
                        ms,
                        ms * 1e6 / *units as f64,
                        format!("{name} call {i} ({stage})"),
                    ));
                }
            }
            let runs: Vec<Vec<(String, f64, u64)>> = (0..3)
                .map(|_| {
                    let mut job = ProofJob::first(cells, g, pol, &[*drone]);
                    let mut calls = Vec::new();
                    loop {
                        let stage = job.stage_name();
                        let mut m = Meter::new(2_000_000);
                        let t = std::time::Instant::now();
                        let out = job.step(g, &mut m);
                        calls.push((stage, t.elapsed().as_secs_f64() * 1e3, m.spent()));
                        if out.is_some() {
                            break calls;
                        }
                    }
                })
                .collect();
            for i in 0..runs[0].len() {
                let ms = runs.iter().map(|c| c[i].1).fold(f64::INFINITY, f64::min);
                let e = stages
                    .entry(format!("{}{tag}", runs[0][i].0))
                    .or_insert((0.0, 0));
                e.0 += ms;
                e.1 += runs[0][i].2;
            }
        }
        for (ms, nspu, what) in &worst {
            assert!(
                *nspu <= 1.15 && *ms <= 25.0,
                "{what}: {ms:.2} ms, {nspu:.3} ns/unit"
            );
        }
        for (stage, (ms, units)) in &stages {
            let nspu = ms * 1e6 / *units as f64;
            let bound = if stage.starts_with("quick") { 0.9 } else { 1.1 };
            assert!(
                nspu <= bound,
                "stage {stage}: {nspu:.3} ns/unit (bound {bound})"
            );
        }
        assert!(
            worst
                .iter()
                .any(|w| w.2.starts_with("room 10 patch 3 call 0 (quick)")),
            "the review's 72.5 ms call is measured"
        );
    }

    fn pocket_world(open: bool) -> (VoxelGrid, Vec<GVox>, [f32; 3]) {
        let mut g = free_world([40, 40, 25]);
        set_box(&mut g, [20, 0, 0], [39, 39, 24], OCCUPIED);
        set_box(&mut g, [20, 20, 10], [20, 20, 10], FREE);
        set_box(&mut g, [21, 15, 8], [21, 24, 12], FREE);
        set_box(&mut g, [22, 15, 8], [22, 24, 12], UNKNOWN);
        if open {
            set_box(&mut g, [20, 15, 8], [20, 24, 12], FREE);
        }
        let mut cells = Vec::new();
        for z in 8..=12 {
            for y in 15..=24 {
                cells.push([21, y, z]);
            }
        }
        (g, cells, [1.5, 4.0, 2.3])
    }

    /// Each flyable cell of `g`, its view score over `samples`, and whether it images one of `ts`.
    fn brute_poses(
        g: &VoxelGrid,
        p: &ResiduePolicy,
        samples: &[GVox],
        ts: &[Target],
    ) -> Vec<(GVox, u32, bool)> {
        let ov = g.origin_voxel();
        let (dx, dy, dz) = g.dims();
        let occ = |c: GVox| g.remembered_state(c) == Some(OCCUPIED);
        let mut out = Vec::new();
        for z in 0..dz as i32 {
            for y in 0..dy as i32 {
                for x in 0..dx as i32 {
                    let c = [ov[0] + x, ov[1] + y, ov[2] + z];
                    if !flyable_on_grid(g, c, p) {
                        continue;
                    }
                    let score = crate::viewpoint::view_score(g, c, samples, p.reach());
                    let images = ts
                        .iter()
                        .any(|t| pose_images(c, t, 0.2, f64::from(p.range_m), occ));
                    out.push((c, score, images));
                }
            }
        }
        out
    }

    #[test]
    fn test_skin_v_pocket_seen_through_a_window_is_residue_only_under_the_bar() {
        let p = policy();
        let barred = ResiduePolicy { vis_bar: true, ..p };
        let (g, cells, drone) = pocket_world(false);
        let samples = sample_members(&cells);
        assert_eq!((cells.len(), samples.len()), (50, 16));
        let need = bar_need(samples.len());
        assert_eq!(need, 8, "VIS's bar: 8 of 16");
        let ts = targets(&cells, &g, p.gain_band).expect("targets");
        assert_eq!(ts.len(), 50, "one unimaged east face per member");
        let v = residue_search(&cells, &g, &p, &[drone]);
        let ResidueVerdict::Observable(w) = v else {
            panic!("U3's letter: observable, {v:?}");
        };
        assert!(witness_holds(&g, &w, &p));
        assert!(witness_needs_front(&g, &w, &p), "THE RAY (b), as 993's");
        assert!(
            goal_sees(&g, w.pose, &samples, p.reach()).is_none(),
            "U3's witness is below the VIS bar"
        );
        assert!(
            witness_counts(&g, &w, &p, &cells),
            "it counts by U3's letter"
        );
        assert!(
            !witness_counts(&g, &w, &barred, &cells),
            "… and not under the bar"
        );
        let v = residue_search(&cells, &g, &barred, &[drone]);
        let ResidueVerdict::Residue(proof) = v else {
            panic!("under the bar: residue, {v:?}");
        };
        let brute = brute_poses(&g, &p, &samples, &ts);
        let best = brute.iter().map(|b| b.1).max().expect("poses");
        let passing = brute.iter().filter(|b| b.1 as usize >= need).count();
        let imaging = brute.iter().filter(|b| b.2).count();
        assert!(
            !brute.iter().any(|b| b.1 as usize >= need && b.2),
            "no pose both passes the bar and images a face"
        );
        assert_eq!(proof.poses, brute.len(), "every flyable pose of the room");
        assert_eq!(
            proof.bar,
            Some(BarReading {
                sampled: 16,
                best,
                passing,
            }),
            "the reading is the brute force's"
        );
        assert_eq!(passing, 0);
        assert!(best >= 1 && imaging > 0, "best {best}, imaging {imaging}");
        let (g, cells, drone) = pocket_world(true);
        let v = residue_search(&cells, &g, &barred, &[drone]);
        let ResidueVerdict::Observable(w) = v else {
            panic!("opened, under the bar: observable, {v:?}");
        };
        assert!(witness_counts(&g, &w, &barred, &cells));
        assert!(goal_sees(&g, w.pose, &samples, p.reach()).is_some_and(|s| s >= 8));
    }

    /// Flyable cells a flood reaches from the drone and from a 3-cell ring outside the window.
    fn brute_reach(g: &VoxelGrid, drone: [f32; 3], p: &ResiduePolicy) -> HashSet<GVox> {
        let in_region = |n: GVox| {
            (-3..=32).contains(&n[0]) && (-3..=32).contains(&n[1]) && (5..=17).contains(&n[2])
        };
        let transit = |n: GVox| {
            in_region(n)
                && matches!(g.remembered_state(n), Some(FREE) | Some(UNKNOWN))
                && !g.occupied_within(n, 2, CorridorReach::Remembered)
        };
        let seed = drone.map(|v| (v / 0.2).floor() as i32);
        let mut flood = HashSet::new();
        let mut q = VecDeque::new();
        for d in 0..125 {
            let n = [
                seed[0] + d % 5 - 2,
                seed[1] + (d / 5) % 5 - 2,
                seed[2] + d / 25 - 2,
            ];
            if in_region(n)
                && g.remembered_state(n).is_some_and(|s| s != OCCUPIED)
                && flood.insert(n)
            {
                q.push_back(n);
            }
        }
        for z in 5..=17 {
            for a in -3..=32 {
                for n in [[a, -3, z], [a, 32, z], [-3, a, z], [32, a, z]] {
                    if flood.insert(n) {
                        q.push_back(n);
                    }
                }
            }
        }
        while let Some(c) = q.pop_front() {
            for d in 0..27 {
                let n = [c[0] + d % 3 - 1, c[1] + (d / 3) % 3 - 1, c[2] + d / 9 - 1];
                if transit(n) && flood.insert(n) {
                    q.push_back(n);
                }
            }
        }
        flood
            .into_iter()
            .filter(|&c| flyable_on_grid(g, c, p))
            .collect()
    }

    #[test]
    fn test_skin_v_bar_agrees_with_brute_force_on_random_worlds() {
        let mut rng = crate::sampler::Pcg32::new(0x5c1a_0b5e);
        let p = policy();
        let barred = ResiduePolicy { vis_bar: true, ..p };
        let (mut both, mut bar_only, mut observable) = (0, 0, 0);
        for _ in 0..40 {
            let (g, cells, drone) = random_slot_world(&mut rng);
            let samples = sample_members(&cells);
            let need = bar_need(samples.len());
            let ts = targets(&cells, &g, p.gain_band).expect("targets");
            let reach = brute_reach(&g, drone, &p);
            let occ = |c: GVox| g.remembered_state(c) == Some(OCCUPIED);
            let scored: Vec<(GVox, u32, bool)> = reach
                .iter()
                .map(|&c| {
                    let s = crate::viewpoint::view_score(&g, c, &samples, p.reach());
                    let images = ts
                        .iter()
                        .any(|t| pose_images(c, t, 0.2, f64::from(p.range_m), occ));
                    (c, s, images)
                })
                .collect();
            let brute = scored.iter().any(|b| b.1 as usize >= need && b.2);
            let u3 = residue_search(&cells, &g, &p, &[drone]);
            let v = residue_search(&cells, &g, &barred, &[drone]);
            match &v {
                ResidueVerdict::Residue(proof) => {
                    assert!(!brute, "a barred Residue with a brute-force witness");
                    assert_eq!(proof.poses, reach.len(), "every reachable pose examined");
                    assert_eq!(
                        proof.bar,
                        Some(BarReading {
                            sampled: samples.len() as u32,
                            best: scored.iter().map(|b| b.1).max().unwrap_or(0),
                            passing: scored.iter().filter(|b| b.1 as usize >= need).count(),
                        })
                    );
                    if matches!(u3, ResidueVerdict::Residue(_)) {
                        both += 1;
                    } else {
                        bar_only += 1;
                    }
                }
                ResidueVerdict::Observable(w) => {
                    assert!(witness_counts(&g, w, &barred, &cells), "{w:?}");
                    if !w.quick {
                        assert!(
                            reach.contains(&w.pose),
                            "the full search's witness is reachable"
                        );
                    }
                    assert!(
                        !matches!(u3, ResidueVerdict::Residue(_)),
                        "monotone: U3's residue is residue under the bar"
                    );
                    observable += 1;
                }
                ResidueVerdict::Doubt(d) => panic!("doubt on a small world: {d:?}"),
            }
            if brute {
                assert!(
                    matches!(v, ResidueVerdict::Observable(_)),
                    "a witness the search lost"
                );
            }
            if let ResidueVerdict::Residue(proof) = &u3 {
                assert!(proof.bar.is_none(), "U3's letter reads no bar");
            }
        }
        assert!(
            both >= 3 && bar_only >= 3 && observable >= 3,
            "every kind: {both} / {bar_only} / {observable}"
        );
    }

    #[test]
    fn test_skin_v_barred_job_sliced_is_the_unsliced_barred_search() {
        let mut rng = crate::sampler::Pcg32::new(0x0b5e_ba12);
        let base = ResiduePolicy {
            window_reach_m: 9.0,
            vis_bar: true,
            ..policy()
        };
        let policies = [
            base,
            ResiduePolicy {
                range_m: 8.0,
                ..base
            },
        ];
        let (mut residue, mut observable, mut multi, mut worst_over) = (0, 0, 0, 0);
        for k in 0..22 {
            let (g, cells, drone) = match k {
                20 => pocket_world(false),
                21 => pocket_world(true),
                _ => random_slot_world(&mut rng),
            };
            for p in &policies {
                let oracle = parent_search_counted(&cells, &g, p, &[drone]);
                assert_eq!(
                    ProofJob::first(&cells, &g, p, &[drone]).run(&g),
                    oracle,
                    "whole"
                );
                for slice in [1_009, 65_536, 2_000_000] {
                    let (out, calls, over) =
                        sliced(ProofJob::first(&cells, &g, p, &[drone]), &g, slice);
                    assert_eq!(out, oracle, "slice {slice}");
                    multi += usize::from(calls > 1);
                    worst_over = worst_over.max(over);
                }
                let oracle_re = parent_reprove_counted(&cells, &g, p, &[drone]);
                let (out, _, _) = sliced(ProofJob::reprove(&cells, &g, p, &[drone]), &g, 65_536);
                assert_eq!(out, oracle_re, "re-proof");
                match oracle.0 {
                    ResidueVerdict::Residue(ref proof) => {
                        assert!(proof.bar.is_some(), "a barred proof reads the bar");
                        residue += 1;
                    }
                    ResidueVerdict::Observable(_) => observable += 1,
                    ResidueVerdict::Doubt(d) => panic!("doubt {d:?}"),
                }
            }
        }
        assert!(residue >= 3 && observable >= 3, "{residue} / {observable}");
        assert!(multi >= 40, "{multi}");
        assert!(worst_over <= 3_000_000, "{worst_over}");
    }

    #[test]
    fn test_skin_v_the_ray_b_stands_under_the_bar() {
        let p = policy();
        let barred = ResiduePolicy { vis_bar: true, ..p };
        let (f, u, front) = ([21, 30, 12], [22, 30, 12], [20, 30, 12]);
        let mut g = free_world([40, 60, 25]);
        set_box(
            &mut g,
            u.map(|v| v as usize),
            u.map(|v| v as usize),
            UNKNOWN,
        );
        set_box(
            &mut g,
            front.map(|v| v as usize),
            front.map(|v| v as usize),
            OCCUPIED,
        );
        let cells = vec![f];
        let w = |pose: GVox| Witness {
            pose,
            target: target(f, u),
            quick: false,
        };
        let head_on = w([10, 30, 11]);
        assert!(witness_holds(&g, &head_on, &p) && witness_needs_front(&g, &head_on, &p));
        assert!(!pose_passes_bar(&g, head_on.pose, &cells, p.reach()));
        assert!(witness_counts(&g, &head_on, &p, &cells));
        assert!(!witness_counts(&g, &head_on, &barred, &cells));
        let below = w([8, 30, 5]);
        assert!(witness_holds(&g, &below, &p), "a witness");
        assert!(witness_needs_front(&g, &below, &p), "through THE RAY (b)");
        assert!(
            pose_passes_bar(&g, below.pose, &cells, p.reach()),
            "passes the bar"
        );
        assert!(
            witness_counts(&g, &below, &barred, &cells),
            "counts under the bar"
        );
        let mut n = 0;
        for z in 5..=17 {
            for y in 20..=40 {
                for x in 2..=18 {
                    let ww = w([x, y, z]);
                    let holds = witness_holds(&g, &ww, &p);
                    assert_eq!(witness_counts(&g, &ww, &p, &cells), holds);
                    assert_eq!(
                        witness_counts(&g, &ww, &barred, &cells),
                        holds && goal_sees(&g, ww.pose, &cells, p.reach()).is_some()
                    );
                    n += usize::from(holds);
                }
            }
        }
        assert!(n > 100, "{n}");
        let v = residue_search(&cells, &g, &barred, &[[1.0, 6.1, 2.3]]);
        assert!(
            matches!(v, ResidueVerdict::Observable(ref w) if witness_counts(&g, w, &barred, &cells)),
            "{v:?}"
        );
    }

    #[test]
    fn test_skin_v_the_bar_reads_its_members_inside_the_snapshot() {
        let world = |wall: u8| {
            let mut g = free_world([40, 40, 25]);
            set_box(&mut g, [20, 20, 10], [20, 20, 10], UNKNOWN);
            set_box(&mut g, [0, 36, 0], [39, 37, 24], wall);
            g
        };
        let g = world(OCCUPIED);
        let p = ResiduePolicy {
            range_m: 2.0,
            vis_bar: true,
            ..policy()
        };
        let face = [target([19, 20, 10], [20, 20, 10])];
        let bar = vec![[16, 38, 10], [17, 38, 10], [18, 38, 10]];
        let drone = [2.0, 4.1, 2.3];
        let job = || ProofJob::with_targets(Ok(face.to_vec()), Some(bar.clone()), &g, &p, &[drone]);
        let (v, _) = job().run(&g);
        let ResidueVerdict::Residue(proof) = &v else {
            panic!("no pose passes the bar: {v:?}");
        };
        assert_eq!(proof.bar.map(|b| (b.best, b.passing)), Some((0, 0)));
        assert!(
            (0..3).all(|k| proof.bounds.lo[k] <= bar[0][k] && proof.bounds.hi[k] >= bar[2][k]),
            "the members inside the proof box"
        );
        let open = world(FREE);
        let (v_open, _) =
            ProofJob::with_targets(Ok(face.to_vec()), Some(bar.clone()), &open, &p, &[drone])
                .run(&open);
        assert!(
            matches!(v_open, ResidueVerdict::Observable(w) if goal_sees(&open, w.pose, &bar, p.reach()).is_some()),
            "{v_open:?}"
        );
        let ts = face.to_vec();
        let (oracle, _) = search_targets_counted(ts, &g, &p, &[drone], Some(&bar));
        assert_eq!(oracle, v);
        let (out, _, _) = sliced(job(), &g, 65_536);
        assert_eq!(out.0, v);
    }

    #[test]
    fn test_skin_v_the_bar_rests_on_the_snapshot_of_its_tier() {
        let p = ResiduePolicy {
            range_m: 8.0,
            vis_bar: true,
            ..policy()
        };
        let (g, cells, drone) = pocket_world(false);
        let (o, _, _) = pocket_world(true);
        let whole = parent_search_counted(&cells, &g, &p, &[drone]);
        assert!(
            matches!(whole.0, ResidueVerdict::Residue(_)),
            "{:?}",
            whole.0
        );
        let mut job = ProofJob::first(&cells, &g, &p, &[drone]);
        while job.stage_name() != "near:rays" {
            assert!(
                job.step(&g, &mut Meter::new(20_000)).is_none(),
                "unfinished"
            );
        }
        let (out, _, _) = sliced(job, &o, 20_000);
        assert_eq!(out, whole, "the closed pocket's verdict, on its snapshot");
        assert!(matches!(
            parent_search_counted(&cells, &o, &p, &[drone]).0,
            ResidueVerdict::Observable(_)
        ));
    }

    #[test]
    fn test_skin_v_a_pose_at_exactly_the_bars_need_passes_it() {
        let p = ResiduePolicy {
            vis_bar: true,
            ..policy()
        };
        let (f, u) = ([21, 20, 10], [22, 20, 10]);
        let mut g = free_world([40, 40, 25]);
        set_box(&mut g, [22, 0, 0], [39, 39, 24], OCCUPIED);
        set_box(
            &mut g,
            u.map(|v| v as usize),
            u.map(|v| v as usize),
            UNKNOWN,
        );
        let cells = vec![f];
        let seeds = [[2.0, 4.1, 2.3]];
        let v = residue_search(&cells, &g, &p, &seeds);
        let ResidueVerdict::Observable(w) = v else {
            panic!("observable: {v:?}")
        };
        assert!(w.quick, "the quick pass's witness: {w:?}");
        assert_eq!(
            crate::viewpoint::view_score(&g, w.pose, &cells, p.reach()),
            bar_need(1) as u32,
            "exactly the need"
        );
        assert_eq!(parent_search_counted(&cells, &g, &p, &seeds).0, v);
    }

    #[test]
    fn test_skin_v_the_bar_reads_vis_sample_not_every_member() {
        let p = policy();
        let barred = ResiduePolicy { vis_bar: true, ..p };
        let mut g = free_world([40, 40, 25]);
        set_box(&mut g, [22, 20, 10], [22, 20, 10], UNKNOWN);
        set_box(&mut g, [28, 0, 0], [28, 39, 24], OCCUPIED);
        let seen: Vec<GVox> = (12..28).map(|y| [21, y, 10]).collect();
        let hidden: Vec<GVox> = (0..48).map(|k| [30, 12 + k % 16, 7 + k / 16]).collect();
        let cells: Vec<GVox> = (0..64)
            .map(|k| {
                if k % 4 == 0 {
                    seen[k / 4]
                } else {
                    hidden[k - k / 4 - 1]
                }
            })
            .collect();
        assert_eq!(cells[0], seen[0]);
        let w = Witness {
            pose: [15, 20, 10],
            target: target([21, 20, 10], [22, 20, 10]),
            quick: false,
        };
        assert!(witness_holds(&g, &w, &p));
        let sample = sample_members(&cells);
        assert!(
            sample.iter().all(|m| seen.contains(m)),
            "the sample: every 4th"
        );
        assert_eq!(
            crate::viewpoint::view_score(&g, w.pose, &sample, p.reach()),
            16
        );
        assert_eq!(
            crate::viewpoint::view_score(&g, w.pose, &cells, p.reach()),
            16
        );
        assert!(
            goal_sees(&g, w.pose, &cells, p.reach()).is_none(),
            "16 of 64"
        );
        assert!(
            witness_counts(&g, &w, &barred, &cells),
            "VIS's sample: it counts"
        );
    }

    #[test]
    fn test_skin_v_a_cached_witness_reads_the_bar_through_the_routing_reach() {
        let p = policy();
        assert_eq!(p.reach(), CorridorReach::Remembered);
        let barred = ResiduePolicy { vis_bar: true, ..p };
        let mut g = VoxelGrid::new(40, 40, 25, 0.2);
        g.set_origin(0.0, 0.0, 0.0);
        g.enable_world_memory();
        let fill = |g: &mut VoxelGrid, ox: i32| {
            for x in 0..40 {
                for y in 0..40 {
                    for z in 0..25 {
                        let wall = ox + x as i32 == 42
                            && (13..=32).contains(&y)
                            && !((21..=23).contains(&y) && (9..=12).contains(&z));
                        g.set_voxel(x, y, z, if wall { OCCUPIED } else { FREE });
                    }
                }
            }
        };
        fill(&mut g, 0);
        g.recenter(10.0, 4.0, 2.5); // window x 6-14 m: the east room, its wall
        assert_eq!(g.origin_voxel(), [30, 0, 0]);
        fill(&mut g, 30);
        g.recenter(4.0, 4.0, 2.5); // back: x 0-8 m in the window
        assert_eq!(g.origin_voxel(), [0, 0, 0]);
        let cells: Vec<GVox> = (15..=30).map(|y| [35, y, 10]).collect();
        for y in 15..=30 {
            g.set_voxel(34, y, 10, UNKNOWN);
        }
        let pose = [47, 22, 10];
        assert_eq!(g.get_voxel_world(pose), None, "the pose out of the window");
        assert_eq!(g.remembered_state(pose), Some(FREE));
        assert_eq!(g.get_voxel_world([42, 15, 10]), None);
        assert_eq!(
            g.remembered_state([42, 15, 10]),
            Some(OCCUPIED),
            "the wall remembered beyond the window"
        );
        let w = Witness {
            pose,
            target: target([35, 22, 10], [34, 22, 10]),
            quick: false,
        };
        assert!(witness_holds(&g, &w, &p), "it holds through the reach");
        let samples = sample_members(&cells);
        assert_eq!(samples.len(), 16);
        let through_memory =
            crate::viewpoint::view_score(&g, pose, &samples, CorridorReach::Remembered);
        let window_only = crate::viewpoint::view_score(&g, pose, &samples, CorridorReach::Window);
        assert!(
            (1..8).contains(&through_memory),
            "the remembered wall hides most: {through_memory}"
        );
        assert_eq!(window_only, 16, "the window alone: every member in view");
        assert!(witness_counts(&g, &w, &p, &cells), "U3's letter: it counts");
        assert!(
            !witness_counts(&g, &w, &barred, &cells),
            "under the bar, through the routing reach: it does not"
        );
    }
}
