// SPDX-License-Identifier: Apache-2.0
// Dense 3D voxel grid for the local map.
// Flat u8 array indexed z * dim_y * dim_x + y * dim_x + x.

use crate::world_memory::{MemoryReader, WorldMemory};

pub const UNKNOWN: u8 = 0;
pub const FREE: u8 = 1;
pub const OCCUPIED: u8 = 2;

// pub(crate), not pub: cbindgen exports every pub const into the FFI header.
pub(crate) const EVIDENCE_HIT: u8 = 2;
pub(crate) const EVIDENCE_MISS: u8 = 1;
/// Evidence at or above which an OCCUPIED cell stops rays.
pub(crate) const EVIDENCE_SOLID: u8 = 3;
pub(crate) const EVIDENCE_MAX: u8 = 8;
pub(crate) const STOP_EXEMPT_CELLS: usize = 2;

/// Box (min, max) covering every voxel one sensor update changed; world voxels, inclusive.
pub type DirtyBox = ([i32; 3], [i32; 3]);

/// Corridor walk policy: shell radius R and start exemption K in cells, target anchor, reach.
/// K stays f64 end to end so it equals the pilot's Python float bit for bit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CorridorPolicy {
    pub(crate) clearance_cells: u32,
    pub(crate) start_exempt_cells: f64,
    pub(crate) target_anchor: bool,
    pub(crate) reach: CorridorReach,
}

/// How a corridor walk reads out-of-window cells: transparent (Window) or world memory
/// (Remembered). In-window cells always read the window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CorridorReach {
    Window,
    Remembered,
}

impl CorridorPolicy {
    #[cfg(test)]
    pub(crate) const UNDILATED: CorridorPolicy = CorridorPolicy {
        clearance_cells: 0,
        start_exempt_cells: 0.0,
        target_anchor: false,
        reach: CorridorReach::Window,
    };

    pub(crate) fn dilated(clearance_cells: u32, start_exempt_cells: f64) -> Self {
        Self {
            clearance_cells,
            start_exempt_cells,
            target_anchor: true,
            reach: CorridorReach::Window,
        }
    }

    pub(crate) fn remembered(self) -> Self {
        Self {
            reach: CorridorReach::Remembered,
            ..self
        }
    }
}

pub(crate) const CORRIDOR_NON_FINITE_BLOCK: [i32; 3] = [i32::MIN; 3];

pub(crate) const CORRIDOR_CLEARANCE_MAX_CELLS: u32 = 8;

const CORRIDOR_TIE_EPS: f64 = 1e-6;

/// The f64 with the f32's shortest decimal (0.2f32 -> 0.2), as the pilot's Python floats use.
/// Widening the f32 bits would shift coordinates by more than the tie epsilon.
fn pilot_f64(v: f32) -> f64 {
    v.to_string().parse::<f64>().unwrap_or(v as f64)
}

fn corridor_cell_at(p: [f32; 3], res: f64) -> [i64; 3] {
    [
        (p[0] as f64 / res).floor() as i64,
        (p[1] as f64 / res).floor() as i64,
        (p[2] as f64 / res).floor() as i64,
    ]
}

/// Lexicographic-min cell among candidates within `window` of the first t; feed t in order.
struct FirstTied {
    best: Option<([i64; 3], f64)>,
    window: f64,
}

impl FirstTied {
    fn new(window: f64) -> Self {
        Self { best: None, window }
    }

    fn past(&self, t: f64) -> bool {
        self.best.is_some_and(|(_, t_min)| t > t_min + self.window)
    }

    fn offer(&mut self, c: [i64; 3], t: f64) -> bool {
        match self.best {
            None => self.best = Some((c, t)),
            Some((b, t_min)) => {
                if t > t_min + self.window {
                    return false;
                }
                if c < b {
                    self.best = Some((c, t_min));
                }
            }
        }
        true
    }

    fn named(&self) -> Option<[i64; 3]> {
        self.best.map(|(c, _)| c)
    }
}

#[cfg(test)]
fn first_tied(stream: impl Iterator<Item = ([i64; 3], f64)>, tie_window: f64) -> Option<[i64; 3]> {
    let mut tied = FirstTied::new(tie_window);
    for (c, t) in stream {
        if !tied.offer(c, t) {
            break;
        }
    }
    tied.named()
}

fn entry_parameter(cell: [i64; 3], a: [f64; 3], d: [f64; 3], eps: f64) -> f64 {
    let mut t_enter = 0.0_f64;
    for axis in 0..3 {
        let t_axis = if d[axis] > 0.0 {
            (cell[axis] as f64 - eps - a[axis]) / d[axis]
        } else if d[axis] < 0.0 {
            (cell[axis] as f64 + 1.0 + eps - a[axis]) / d[axis]
        } else {
            continue;
        };
        if t_axis > t_enter {
            t_enter = t_axis;
        }
    }
    t_enter.min(1.0)
}

fn supercover_cells(aw: [f64; 3], bw: [f64; 3], res: f64, eps: f64) -> Vec<[i64; 3]> {
    let cell_of = |p: [f64; 3]| {
        [
            (p[0] / res).floor() as i64,
            (p[1] / res).floor() as i64,
            (p[2] / res).floor() as i64,
        ]
    };
    if aw == bw {
        return vec![cell_of(aw)];
    }
    let (a_world, b_world) = if bw < aw { (bw, aw) } else { (aw, bw) };
    let a = [a_world[0] / res, a_world[1] / res, a_world[2] / res];
    let d = [
        b_world[0] / res - a[0],
        b_world[1] / res - a[1],
        b_world[2] / res - a[2],
    ];
    let mut events: Vec<f64> = vec![0.0, 1.0];
    for axis in 0..3 {
        if d[axis] == 0.0 {
            continue;
        }
        let lo = a[axis].min(a[axis] + d[axis]);
        let hi = a[axis].max(a[axis] + d[axis]);
        let k_first = (lo - eps).ceil() as i64;
        let k_last = (hi + eps).floor() as i64;
        for k in k_first..=k_last {
            let t = (k as f64 - a[axis]) / d[axis];
            if (-eps..=1.0 + eps).contains(&t) {
                events.push(t.clamp(0.0, 1.0));
            }
        }
    }
    events.sort_by(|x, y| x.total_cmp(y));
    let mut cells: Vec<[i64; 3]> = vec![cell_of(a_world), cell_of(b_world)];
    let mut touch = |t: f64| {
        let p = [a[0] + t * d[0], a[1] + t * d[1], a[2] + t * d[2]];
        let mut per_axis = [[None, None]; 3];
        for axis in 0..3 {
            let base = p[axis].floor();
            let cell = base as i64;
            per_axis[axis][0] = Some(cell);
            let frac = p[axis] - base;
            if frac < eps {
                per_axis[axis][1] = Some(cell - 1);
            } else if frac > 1.0 - eps {
                per_axis[axis][1] = Some(cell + 1);
            }
        }
        for &cx in per_axis[0].iter().flatten() {
            for &cy in per_axis[1].iter().flatten() {
                for &cz in per_axis[2].iter().flatten() {
                    cells.push([cx, cy, cz]);
                }
            }
        }
    };
    for i in 0..events.len() {
        touch(events[i]);
        if i + 1 < events.len() {
            touch(0.5 * (events[i] + events[i + 1]));
        }
    }
    cells.sort_unstable();
    cells.dedup();
    cells
}

struct CellReader<'a> {
    grid: &'a VoxelGrid,
    ov: [i32; 3],
    mem: Option<MemoryReader<'a>>,
}

pub(crate) fn view_ray_clear_by(
    from: [i32; 3],
    to: [i32; 3],
    mut occupied: impl FnMut([i32; 3]) -> bool,
) -> bool {
    let p0 = from.map(i64::from);
    let p1 = to.map(i64::from);
    bresenham_cells(p0, p1, |c| {
        c == p0 || c == p1 || !occupied(c.map(|v| v as i32))
    })
}

fn bresenham_cells(p0: [i64; 3], p1: [i64; 3], mut pass: impl FnMut([i64; 3]) -> bool) -> bool {
    let d = [
        (p1[0] - p0[0]).abs(),
        (p1[1] - p0[1]).abs(),
        (p1[2] - p0[2]).abs(),
    ];
    if d == [0, 0, 0] {
        return true;
    }
    let s = [0, 1, 2].map(|k| if p0[k] < p1[k] { 1_i64 } else { -1 });
    let major = if d[0] >= d[1] && d[0] >= d[2] {
        0
    } else if d[1] >= d[0] && d[1] >= d[2] {
        1
    } else {
        2
    };
    let (m1, m2) = match major {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    let mut c = p0;
    let mut e1 = 2 * d[m1] - d[major];
    let mut e2 = 2 * d[m2] - d[major];
    for _ in 0..d[major] {
        if !pass(c) {
            return false;
        }
        if e1 > 0 {
            c[m1] += s[m1];
            e1 -= 2 * d[major];
        }
        if e2 > 0 {
            c[m2] += s[m2];
            e2 -= 2 * d[major];
        }
        e1 += 2 * d[m1];
        e2 += 2 * d[m2];
        c[major] += s[major];
    }
    pass(p1)
}

impl CellReader<'_> {
    fn beyond(&self, gv: [i64; 3]) -> Option<u8> {
        let mem = self.mem.as_ref()?;
        let key = [
            i32::try_from(gv[0]).ok()?,
            i32::try_from(gv[1]).ok()?,
            i32::try_from(gv[2]).ok()?,
        ];
        Some(mem.load(key))
    }

    fn occupied(&self, gv: [i64; 3]) -> bool {
        match self.grid.index_world(gv, self.ov) {
            Some(idx) => self.grid.data[idx] == OCCUPIED,
            None => self.beyond(gv) == Some(OCCUPIED),
        }
    }

    fn state(&self, gv: [i64; 3]) -> u8 {
        match self.grid.index_world(gv, self.ov) {
            Some(idx) => self.grid.data[idx],
            None => self.beyond(gv).unwrap_or(UNKNOWN),
        }
    }

    fn evidenced(&self, gv: [i64; 3]) -> bool {
        match self.grid.index_world(gv, self.ov) {
            Some(idx) => {
                self.grid.data[idx] == OCCUPIED && self.grid.evidence[idx] >= EVIDENCE_SOLID
            }
            None => self.beyond(gv) == Some(OCCUPIED),
        }
    }
}

pub struct VoxelGrid {
    data: Vec<u8>,
    dim_x: usize,
    dim_y: usize,
    dim_z: usize,
    resolution: f32,
    corridor_res: f64,
    origin_x: f32,
    origin_y: f32,
    origin_z: f32,
    memory: Option<WorldMemory>,
    /// Occupancy evidence per cell, same index as `data`; nonzero only for OCCUPIED cells.
    evidence: Vec<u8>,
    miss_epoch: Vec<u8>,
    epoch: u8,
    /// Deferred endpoint hits: flat index in the low 31 bits;
    /// bit 31 set = stopped ray, credit only if the cell is already OCCUPIED.
    pending_hits: Vec<u32>,
}

impl VoxelGrid {
    pub fn new(dim_x: usize, dim_y: usize, dim_z: usize, resolution: f32) -> Self {
        let len = dim_x * dim_y * dim_z;
        Self {
            data: vec![UNKNOWN; len],
            dim_x,
            dim_y,
            dim_z,
            resolution,
            corridor_res: pilot_f64(resolution),
            origin_x: 0.0,
            origin_y: 0.0,
            origin_z: 0.0,
            memory: None,
            evidence: vec![0; len],
            miss_epoch: vec![0; len],
            epoch: 0,
            pending_hits: Vec::new(),
        }
    }

    fn index(&self, ix: usize, iy: usize, iz: usize) -> usize {
        iz * self.dim_y * self.dim_x + iy * self.dim_x + ix
    }

    pub fn in_bounds(&self, ix: usize, iy: usize, iz: usize) -> bool {
        ix < self.dim_x && iy < self.dim_y && iz < self.dim_z
    }

    pub fn get_voxel(&self, ix: usize, iy: usize, iz: usize) -> u8 {
        if !self.in_bounds(ix, iy, iz) {
            return UNKNOWN;
        }
        self.data[self.index(ix, iy, iz)]
    }

    #[cfg(test)]
    pub fn set_voxel(&mut self, ix: usize, iy: usize, iz: usize, value: u8) {
        if !self.in_bounds(ix, iy, iz) {
            return;
        }
        let idx = self.index(ix, iy, iz);
        self.data[idx] = value;
        if value != OCCUPIED {
            self.evidence[idx] = 0;
        }
    }

    #[cfg(test)]
    pub fn evidence(&self, ix: usize, iy: usize, iz: usize) -> u8 {
        if !self.in_bounds(ix, iy, iz) {
            return 0;
        }
        self.evidence[self.index(ix, iy, iz)]
    }

    #[cfg(test)]
    pub(crate) fn set_evidence(&mut self, ix: usize, iy: usize, iz: usize, evidence: u8) -> bool {
        if !self.in_bounds(ix, iy, iz) {
            return false;
        }
        let idx = self.index(ix, iy, iz);
        if self.data[idx] != OCCUPIED {
            return false;
        }
        self.evidence[idx] = evidence.min(EVIDENCE_MAX);
        true
    }

    pub fn world_to_grid(&self, wx: f32, wy: f32, wz: f32) -> Option<(usize, usize, usize)> {
        let fx = (wx - self.origin_x) / self.resolution;
        let fy = (wy - self.origin_y) / self.resolution;
        let fz = (wz - self.origin_z) / self.resolution;

        if fx < 0.0 || fy < 0.0 || fz < 0.0 {
            return None;
        }

        let ix = fx.floor() as usize;
        let iy = fy.floor() as usize;
        let iz = fz.floor() as usize;

        if self.in_bounds(ix, iy, iz) {
            Some((ix, iy, iz))
        } else {
            None
        }
    }

    #[cfg(test)]
    pub fn grid_to_world(&self, ix: usize, iy: usize, iz: usize) -> (f32, f32, f32) {
        let wx = self.origin_x + (ix as f32 + 0.5) * self.resolution;
        let wy = self.origin_y + (iy as f32 + 0.5) * self.resolution;
        let wz = self.origin_z + (iz as f32 + 0.5) * self.resolution;
        (wx, wy, wz)
    }

    pub fn set_origin(&mut self, x: f32, y: f32, z: f32) {
        self.origin_x = x;
        self.origin_y = y;
        self.origin_z = z;
    }

    pub fn origin(&self) -> (f32, f32, f32) {
        (self.origin_x, self.origin_y, self.origin_z)
    }

    pub fn dims(&self) -> (usize, usize, usize) {
        (self.dim_x, self.dim_y, self.dim_z)
    }

    pub fn resolution(&self) -> f32 {
        self.resolution
    }

    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Call after `set_origin`; re-enabling replaces the store with an empty one.
    pub fn enable_world_memory(&mut self) {
        self.memory = Some(WorldMemory::new());
    }

    pub fn origin_voxel(&self) -> [i32; 3] {
        [
            (self.origin_x / self.resolution).round() as i32,
            (self.origin_y / self.resolution).round() as i32,
            (self.origin_z / self.resolution).round() as i32,
        ]
    }

    /// Reads the window at world voxel `gv`; None outside it, never UNKNOWN.
    pub fn get_voxel_world(&self, gv: [i32; 3]) -> Option<u8> {
        let origin_voxel = self.origin_voxel();
        // i64 arithmetic: gv - origin_voxel cannot overflow for any i32 pair.
        let ix = i64::from(gv[0]) - i64::from(origin_voxel[0]);
        let iy = i64::from(gv[1]) - i64::from(origin_voxel[1]);
        let iz = i64::from(gv[2]) - i64::from(origin_voxel[2]);
        if ix < 0 || iy < 0 || iz < 0 {
            return None;
        }
        let (ix, iy, iz) = (ix as usize, iy as usize, iz as usize);
        if !self.in_bounds(ix, iy, iz) {
            return None;
        }
        Some(self.data[self.index(ix, iy, iz)])
    }

    #[cfg(test)]
    pub fn world_memory(&self) -> Option<&WorldMemory> {
        self.memory.as_ref()
    }

    /// In-window state, else world memory's last-known state (None when memory is disabled).
    pub(crate) fn remembered_state(&self, gv: [i32; 3]) -> Option<u8> {
        match self.get_voxel_world(gv) {
            Some(state) => Some(state),
            None => self.memory.as_ref().map(|m| MemoryReader::new(m).load(gv)),
        }
    }

    pub(crate) fn beyond_window_unobserved(&self, gv: [i32; 3]) -> bool {
        self.get_voxel_world(gv).is_none()
            && self
                .memory
                .as_ref()
                .is_some_and(|m| MemoryReader::new(m).load(gv) == UNKNOWN)
    }

    fn cell_reader(&self, reach: CorridorReach) -> CellReader<'_> {
        CellReader {
            grid: self,
            ov: self.origin_voxel(),
            mem: match reach {
                CorridorReach::Window => None,
                CorridorReach::Remembered => self.memory.as_ref().map(MemoryReader::new),
            },
        }
    }

    fn world_to_grid_signed(&self, wx: f32, wy: f32, wz: f32) -> (isize, isize, isize) {
        let ix = ((wx - self.origin_x) / self.resolution).floor() as isize;
        let iy = ((wy - self.origin_y) / self.resolution).floor() as isize;
        let iz = ((wz - self.origin_z) / self.resolution).floor() as isize;
        (ix, iy, iz)
    }

    /// Ray-casts the interleaved xyz `cloud` from `origin`; non-finite points are dropped.
    /// Returns the inclusive world-voxel box of origin and endpoints, clipped to the window.
    pub fn insert_cloud(&mut self, cloud: &[f32], origin: &[f32; 3]) -> Option<DirtyBox> {
        if !origin[0].is_finite() || !origin[1].is_finite() || !origin[2].is_finite() {
            return None;
        }
        self.begin_miss_epoch();
        self.pending_hits.clear();
        let (ox, oy, oz) = self.world_to_grid_signed(origin[0], origin[1], origin[2]);

        let mut lo = [ox, oy, oz];
        let mut hi = [ox, oy, oz];
        let mut traced_any = false;

        for point in cloud.chunks_exact(3) {
            if !point[0].is_finite() || !point[1].is_finite() || !point[2].is_finite() {
                continue;
            }
            let (px, py, pz) = self.world_to_grid_signed(point[0], point[1], point[2]);
            lo = [lo[0].min(px), lo[1].min(py), lo[2].min(pz)];
            hi = [hi[0].max(px), hi[1].max(py), hi[2].max(pz)];
            traced_any = true;
            self.trace_ray(ox, oy, oz, px, py, pz);
        }

        if !traced_any {
            return None;
        }
        self.apply_pending_hits();

        let dims = [
            self.dim_x as isize,
            self.dim_y as isize,
            self.dim_z as isize,
        ];
        let origin_voxel = self.origin_voxel();
        let mut min_gv = [0_i32; 3];
        let mut max_gv = [0_i32; 3];
        for axis in 0..3 {
            let lo_w = lo[axis].max(0);
            let hi_w = hi[axis].min(dims[axis] - 1);
            if lo_w > hi_w {
                return None;
            }
            min_gv[axis] = origin_voxel[axis] + lo_w as i32;
            max_gv[axis] = origin_voxel[axis] + hi_w as i32;
        }
        Some((min_gv, max_gv))
    }

    fn trace_ray(&mut self, x0: isize, y0: isize, z0: isize, x1: isize, y1: isize, z1: isize) {
        let dx = (x1 - x0).abs();
        let dy = (y1 - y0).abs();
        let dz = (z1 - z0).abs();

        let sx: isize = if x0 < x1 { 1 } else { -1 };
        let sy: isize = if y0 < y1 { 1 } else { -1 };
        let sz: isize = if z0 < z1 { 1 } else { -1 };

        let mut x = x0;
        let mut y = y0;
        let mut z = z0;

        if dx >= dy && dx >= dz {
            let mut ey = 2 * dy - dx;
            let mut ez = 2 * dz - dx;

            for step in 0..dx {
                if !self.carve_cell(x, y, z, (step as usize) < STOP_EXEMPT_CELLS) {
                    self.defer_hit(x1, y1, z1, true);
                    return;
                }

                if ey > 0 {
                    y += sy;
                    ey -= 2 * dx;
                }
                if ez > 0 {
                    z += sz;
                    ez -= 2 * dx;
                }

                ey += 2 * dy;
                ez += 2 * dz;
                x += sx;
            }
        } else if dy >= dx && dy >= dz {
            let mut ex = 2 * dx - dy;
            let mut ez = 2 * dz - dy;

            for step in 0..dy {
                if !self.carve_cell(x, y, z, (step as usize) < STOP_EXEMPT_CELLS) {
                    self.defer_hit(x1, y1, z1, true);
                    return;
                }

                if ex > 0 {
                    x += sx;
                    ex -= 2 * dy;
                }
                if ez > 0 {
                    z += sz;
                    ez -= 2 * dy;
                }

                ex += 2 * dx;
                ez += 2 * dz;
                y += sy;
            }
        } else {
            let mut ex = 2 * dx - dz;
            let mut ey = 2 * dy - dz;

            for step in 0..dz {
                if !self.carve_cell(x, y, z, (step as usize) < STOP_EXEMPT_CELLS) {
                    self.defer_hit(x1, y1, z1, true);
                    return;
                }

                if ex > 0 {
                    x += sx;
                    ex -= 2 * dz;
                }
                if ey > 0 {
                    y += sy;
                    ey -= 2 * dz;
                }

                ex += 2 * dx;
                ey += 2 * dy;
                z += sz;
            }
        }

        self.defer_hit(x1, y1, z1, false);
    }

    fn begin_miss_epoch(&mut self) {
        if self.epoch == u8::MAX {
            self.miss_epoch.fill(0);
            self.epoch = 1;
        } else {
            self.epoch += 1;
        }
    }

    #[inline]
    fn carve_cell(&mut self, x: isize, y: isize, z: isize, exempt: bool) -> bool {
        if x < 0 || y < 0 || z < 0 {
            return true;
        }
        let (ix, iy, iz) = (x as usize, y as usize, z as usize);
        if !self.in_bounds(ix, iy, iz) {
            return true;
        }
        let idx = self.index(ix, iy, iz);
        if self.data[idx] != OCCUPIED {
            self.data[idx] = FREE;
            return true;
        }
        let already_missed = self.miss_epoch[idx] == self.epoch;
        let evidence_at_cloud_start = if already_missed {
            self.evidence[idx].saturating_add(EVIDENCE_MISS)
        } else {
            self.miss_epoch[idx] = self.epoch;
            let before = self.evidence[idx];
            self.evidence[idx] = before.saturating_sub(EVIDENCE_MISS);
            before
        };
        if !exempt && evidence_at_cloud_start >= EVIDENCE_SOLID {
            return false;
        }
        if self.evidence[idx] == 0 {
            self.data[idx] = FREE;
        }
        true
    }

    #[inline]
    fn defer_hit(&mut self, x: isize, y: isize, z: isize, stopped: bool) {
        if x < 0 || y < 0 || z < 0 {
            return;
        }
        let (ix, iy, iz) = (x as usize, y as usize, z as usize);
        if !self.in_bounds(ix, iy, iz) {
            return;
        }
        let idx = self.index(ix, iy, iz) as u32;
        debug_assert!(
            idx < Self::HIT_STOPPED_FLAG,
            "grid too large for the 31-bit hit index"
        );
        self.pending_hits
            .push(idx | if stopped { Self::HIT_STOPPED_FLAG } else { 0 });
    }

    const HIT_STOPPED_FLAG: u32 = 1 << 31;

    /// Stopped rays credit only already-OCCUPIED endpoints, so shielded surface cells don't decay.
    fn apply_pending_hits(&mut self) {
        for &word in &self.pending_hits {
            let idx = (word & !Self::HIT_STOPPED_FLAG) as usize;
            let stopped = word & Self::HIT_STOPPED_FLAG != 0;
            if stopped && self.data[idx] != OCCUPIED {
                continue;
            }
            self.data[idx] = OCCUPIED;
            self.evidence[idx] = self.evidence[idx]
                .saturating_add(EVIDENCE_HIT)
                .min(EVIDENCE_MAX);
        }
        self.pending_hits.clear();
    }

    fn is_occupied_signed(&self, x: isize, y: isize, z: isize) -> bool {
        if x < 0 || y < 0 || z < 0 {
            return false;
        }
        let (ix, iy, iz) = (x as usize, y as usize, z as usize);
        if !self.in_bounds(ix, iy, iz) {
            return false;
        }
        self.data[self.index(ix, iy, iz)] == OCCUPIED
    }

    /// Only OCCUPIED blocks; UNKNOWN stays transparent so early graph edges can form.
    pub fn line_of_sight(&self, a: [f32; 3], b: [f32; 3]) -> bool {
        let (x0, y0, z0) = self.world_to_grid_signed(a[0], a[1], a[2]);
        let (x1, y1, z1) = self.world_to_grid_signed(b[0], b[1], b[2]);

        let dx = (x1 - x0).abs();
        let dy = (y1 - y0).abs();
        let dz = (z1 - z0).abs();

        if dx == 0 && dy == 0 && dz == 0 {
            return true;
        }

        let sx: isize = if x0 < x1 { 1 } else { -1 };
        let sy: isize = if y0 < y1 { 1 } else { -1 };
        let sz: isize = if z0 < z1 { 1 } else { -1 };

        let mut x = x0;
        let mut y = y0;
        let mut z = z0;

        if dx >= dy && dx >= dz {
            let mut ey = 2 * dy - dx;
            let mut ez = 2 * dz - dx;

            for _ in 0..dx {
                if self.is_occupied_signed(x, y, z) {
                    return false;
                }
                if ey > 0 {
                    y += sy;
                    ey -= 2 * dx;
                }
                if ez > 0 {
                    z += sz;
                    ez -= 2 * dx;
                }
                ey += 2 * dy;
                ez += 2 * dz;
                x += sx;
            }
        } else if dy >= dx && dy >= dz {
            let mut ex = 2 * dx - dy;
            let mut ez = 2 * dz - dy;

            for _ in 0..dy {
                if self.is_occupied_signed(x, y, z) {
                    return false;
                }
                if ex > 0 {
                    x += sx;
                    ex -= 2 * dy;
                }
                if ez > 0 {
                    z += sz;
                    ez -= 2 * dy;
                }
                ex += 2 * dx;
                ez += 2 * dz;
                y += sy;
            }
        } else {
            let mut ex = 2 * dx - dz;
            let mut ey = 2 * dy - dz;

            for _ in 0..dz {
                if self.is_occupied_signed(x, y, z) {
                    return false;
                }
                if ex > 0 {
                    x += sx;
                    ex -= 2 * dz;
                }
                if ey > 0 {
                    y += sy;
                    ey -= 2 * dz;
                }
                ex += 2 * dx;
                ey += 2 * dy;
                z += sz;
            }
        }

        !self.is_occupied_signed(x1, y1, z1)
    }

    pub(crate) fn line_of_sight_observed(&self, a: [f32; 3], b: [f32; 3]) -> bool {
        let free = |x: isize, y: isize, z: isize| {
            if x < 0 || y < 0 || z < 0 {
                return false;
            }
            let (ix, iy, iz) = (x as usize, y as usize, z as usize);
            self.in_bounds(ix, iy, iz) && self.data[self.index(ix, iy, iz)] == FREE
        };
        if !a.iter().chain(b.iter()).all(|v| v.is_finite()) {
            return false;
        }
        let (x0, y0, z0) = self.world_to_grid_signed(a[0], a[1], a[2]);
        let (x1, y1, z1) = self.world_to_grid_signed(b[0], b[1], b[2]);
        let dx = (x1 - x0).abs();
        let dy = (y1 - y0).abs();
        let dz = (z1 - z0).abs();
        let sx: isize = if x0 < x1 { 1 } else { -1 };
        let sy: isize = if y0 < y1 { 1 } else { -1 };
        let sz: isize = if z0 < z1 { 1 } else { -1 };
        let (mut x, mut y, mut z) = (x0, y0, z0);
        if dx >= dy && dx >= dz {
            let mut ey = 2 * dy - dx;
            let mut ez = 2 * dz - dx;
            for _ in 0..dx {
                if !free(x, y, z) {
                    return false;
                }
                if ey > 0 {
                    y += sy;
                    ey -= 2 * dx;
                }
                if ez > 0 {
                    z += sz;
                    ez -= 2 * dx;
                }
                ey += 2 * dy;
                ez += 2 * dz;
                x += sx;
            }
        } else if dy >= dx && dy >= dz {
            let mut ex = 2 * dx - dy;
            let mut ez = 2 * dz - dy;
            for _ in 0..dy {
                if !free(x, y, z) {
                    return false;
                }
                if ex > 0 {
                    x += sx;
                    ex -= 2 * dy;
                }
                if ez > 0 {
                    z += sz;
                    ez -= 2 * dy;
                }
                ex += 2 * dx;
                ez += 2 * dz;
                y += sy;
            }
        } else {
            let mut ex = 2 * dx - dz;
            let mut ey = 2 * dy - dz;
            for _ in 0..dz {
                if !free(x, y, z) {
                    return false;
                }
                if ex > 0 {
                    x += sx;
                    ex -= 2 * dz;
                }
                if ey > 0 {
                    y += sy;
                    ey -= 2 * dz;
                }
                ex += 2 * dx;
                ey += 2 * dy;
                z += sz;
            }
        }
        free(x1, y1, z1)
    }

    pub(crate) fn line_of_sight_reach(
        &self,
        a: [f32; 3],
        b: [f32; 3],
        reach: CorridorReach,
    ) -> bool {
        let reader = self.cell_reader(reach);
        let ov = self.origin_voxel();
        let (x0, y0, z0) = self.world_to_grid_signed(a[0], a[1], a[2]);
        let (x1, y1, z1) = self.world_to_grid_signed(b[0], b[1], b[2]);
        let world = |c: [i64; 3]| {
            [
                c[0] + i64::from(ov[0]),
                c[1] + i64::from(ov[1]),
                c[2] + i64::from(ov[2]),
            ]
        };
        bresenham_cells(
            [x0 as i64, y0 as i64, z0 as i64],
            [x1 as i64, y1 as i64, z1 as i64],
            |c| !reader.occupied(world(c)),
        )
    }

    pub(crate) fn view_ray_clear(
        &self,
        from: [i32; 3],
        to: [i32; 3],
        reach: CorridorReach,
    ) -> bool {
        let reader = self.cell_reader(reach);
        view_ray_clear_by(from, to, |c| reader.occupied(c.map(i64::from)))
    }

    #[cfg(test)]
    pub fn supercover_line_of_sight(&self, a: [f32; 3], b: [f32; 3]) -> bool {
        self.corridor_clear(a, b, CorridorPolicy::UNDILATED)
    }

    #[cfg(test)]
    fn corridor_cell(&self, p: [f32; 3]) -> [i64; 3] {
        corridor_cell_at(p, self.corridor_res)
    }

    fn index_world(&self, gv: [i64; 3], ov: [i32; 3]) -> Option<usize> {
        let local = |axis: usize| usize::try_from(gv[axis] - i64::from(ov[axis])).ok();
        match (local(0), local(1), local(2)) {
            (Some(ix), Some(iy), Some(iz)) if self.in_bounds(ix, iy, iz) => {
                Some(self.index(ix, iy, iz))
            }
            _ => None,
        }
    }

    fn is_observed_free_world(&self, gv: [i64; 3], ov: [i32; 3]) -> bool {
        self.index_world(gv, ov)
            .is_some_and(|idx| self.data[idx] == FREE)
    }

    /// The first blocking world-voxel cell along a → b; may differ for b → a.
    pub(crate) fn corridor_first_block(
        &self,
        a: [f32; 3],
        b: [f32; 3],
        policy: CorridorPolicy,
    ) -> Option<[i32; 3]> {
        let reader = self.cell_reader(policy.reach);
        let occ = |c: [i64; 3]| reader.occupied(c);
        self.corridor_first_block_with(a, b, policy, occ, occ)
    }

    pub(crate) fn corridor_clear_observed(
        &self,
        a: [f32; 3],
        b: [f32; 3],
        policy: CorridorPolicy,
    ) -> bool {
        let ov = self.origin_voxel();
        let not_observed_free = |c: [i64; 3]| !self.is_observed_free_world(c, ov);
        self.corridor_clear_with(a, b, policy, not_observed_free, not_observed_free)
    }

    pub(crate) fn corridor_clear_observed_avoiding(
        &self,
        a: [f32; 3],
        b: [f32; 3],
        policy: CorridorPolicy,
        extra: &[[i32; 3]],
    ) -> bool {
        if extra.is_empty() {
            return self.corridor_clear_observed(a, b, policy);
        }
        let ov = self.origin_voxel();
        let blocks = |c: [i64; 3]| {
            !self.is_observed_free_world(c, ov)
                || extra
                    .iter()
                    .any(|e| [i64::from(e[0]), i64::from(e[1]), i64::from(e[2])] == c)
        };
        self.corridor_clear_with(a, b, policy, blocks, blocks)
    }

    pub(crate) fn corridor_clear_free_core(
        &self,
        a: [f32; 3],
        b: [f32; 3],
        policy: CorridorPolicy,
        extra: &[[i32; 3]],
    ) -> bool {
        let reader = self.cell_reader(policy.reach);
        let listed = |c: [i64; 3]| {
            extra
                .iter()
                .any(|e| [i64::from(e[0]), i64::from(e[1]), i64::from(e[2])] == c)
        };
        let core = |c: [i64; 3]| reader.state(c) != FREE || listed(c);
        let shell = |c: [i64; 3]| reader.occupied(c) || listed(c);
        self.corridor_clear_with(a, b, policy, core, shell)
    }

    pub(crate) fn reach_reader(&self, reach: CorridorReach) -> impl Fn([i32; 3]) -> u8 + '_ {
        let reader = self.cell_reader(reach);
        move |gv: [i32; 3]| reader.state([i64::from(gv[0]), i64::from(gv[1]), i64::from(gv[2])])
    }

    pub(crate) fn corridor_clear_evidenced(
        &self,
        a: [f32; 3],
        b: [f32; 3],
        policy: CorridorPolicy,
    ) -> bool {
        let reader = self.cell_reader(policy.reach);
        let solid = |c: [i64; 3]| reader.evidenced(c);
        self.corridor_clear_with(a, b, policy, solid, solid)
    }

    /// `core_blocks` tests traversed cells except cell(a); `shell_blocks` the Chebyshev-R shell.
    fn corridor_first_block_with<C, S>(
        &self,
        a: [f32; 3],
        b: [f32; 3],
        policy: CorridorPolicy,
        core_blocks: C,
        shell_blocks: S,
    ) -> Option<[i32; 3]>
    where
        C: Fn([i64; 3]) -> bool,
        S: Fn([i64; 3]) -> bool,
    {
        if !a.iter().all(|v| v.is_finite()) || !b.iter().all(|v| v.is_finite()) {
            return Some(CORRIDOR_NON_FINITE_BLOCK);
        }
        let res = self.corridor_res;
        let aw = [a[0] as f64, a[1] as f64, a[2] as f64];
        let bw = [b[0] as f64, b[1] as f64, b[2] as f64];
        // Same operations in the same order as the pilot's check, so cells match exactly.
        let ua = [aw[0] / res, aw[1] / res, aw[2] / res];
        let d = [
            bw[0] / res - ua[0],
            bw[1] / res - ua[1],
            bw[2] / res - ua[2],
        ];
        let start_cell = corridor_cell_at(a, res);
        let target_cell = corridor_cell_at(b, res);

        let norm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let mut cells: Vec<([i64; 3], f64)> = supercover_cells(aw, bw, res, CORRIDOR_TIE_EPS)
            .into_iter()
            .map(|c| (c, entry_parameter(c, ua, d, CORRIDOR_TIE_EPS)))
            .collect();
        cells.sort_by(|x, y| x.1.total_cmp(&y.1).then(x.0.cmp(&y.0)));
        let tie_window = if norm > 0.0 {
            CORRIDOR_TIE_EPS / norm
        } else {
            0.0
        };
        let to_i32 = |c: [i64; 3]| [c[0] as i32, c[1] as i32, c[2] as i32];

        let mut core = FirstTied::new(tie_window);
        for &(c, t) in &cells {
            if core.past(t) {
                break;
            }
            if c != start_cell && core_blocks(c) {
                core.offer(c, t);
            }
        }
        if let Some(c) = core.named() {
            return Some(to_i32(c));
        }

        let r = i64::from(policy.clearance_cells);
        if r == 0 {
            return None;
        }
        let anchored = if policy.target_anchor && target_cell != start_cell {
            Some(target_cell)
        } else {
            None
        };
        let k = policy.start_exempt_cells;
        let mut shell = FirstTied::new(tie_window);
        'sponsors: for &(c, t) in &cells {
            if shell.past(t) {
                break;
            }
            if Some(c) != anchored && t * norm <= k {
                continue;
            }
            for dx in -r..=r {
                for dy in -r..=r {
                    for dz in -r..=r {
                        if dx == 0 && dy == 0 && dz == 0 {
                            continue;
                        }
                        let n = [c[0] + dx, c[1] + dy, c[2] + dz];
                        if shell_blocks(n) && !shell.offer(n, t) {
                            break 'sponsors;
                        }
                    }
                }
            }
        }
        shell.named().map(to_i32)
    }

    pub(crate) fn corridor_clear(&self, a: [f32; 3], b: [f32; 3], policy: CorridorPolicy) -> bool {
        let reader = self.cell_reader(policy.reach);
        let occ = |c: [i64; 3]| reader.occupied(c);
        self.corridor_clear_with(a, b, policy, occ, occ)
    }

    pub(crate) fn corridor_clear_avoiding(
        &self,
        a: [f32; 3],
        b: [f32; 3],
        policy: CorridorPolicy,
        extra: &[[i32; 3]],
    ) -> bool {
        if extra.is_empty() {
            return self.corridor_clear(a, b, policy);
        }
        let reader = self.cell_reader(policy.reach);
        let blocks = |c: [i64; 3]| {
            reader.occupied(c)
                || extra
                    .iter()
                    .any(|e| [i64::from(e[0]), i64::from(e[1]), i64::from(e[2])] == c)
        };
        self.corridor_clear_with(a, b, policy, blocks, blocks)
    }

    /// Fast path: a blocking cell within R of an anchored target blocks without the walk.
    fn corridor_clear_with<C, S>(
        &self,
        a: [f32; 3],
        b: [f32; 3],
        policy: CorridorPolicy,
        core_blocks: C,
        shell_blocks: S,
    ) -> bool
    where
        C: Fn([i64; 3]) -> bool,
        S: Fn([i64; 3]) -> bool,
    {
        if policy.target_anchor
            && a.iter().all(|v| v.is_finite())
            && b.iter().all(|v| v.is_finite())
        {
            let res = self.corridor_res;
            let target_cell = corridor_cell_at(b, res);
            if target_cell != corridor_cell_at(a, res) {
                let r = i64::from(policy.clearance_cells);
                for dx in -r..=r {
                    for dy in -r..=r {
                        for dz in -r..=r {
                            let n = [
                                target_cell[0] + dx,
                                target_cell[1] + dy,
                                target_cell[2] + dz,
                            ];
                            let blocks = if n == target_cell {
                                core_blocks(n)
                            } else {
                                shell_blocks(n)
                            };
                            if blocks {
                                return false;
                            }
                        }
                    }
                }
            }
        }
        self.corridor_first_block_with(a, b, policy, core_blocks, shell_blocks)
            .is_none()
    }

    pub(crate) fn occupied_within(&self, gv: [i32; 3], r: u32, reach: CorridorReach) -> bool {
        let reader = self.cell_reader(reach);
        let r = i64::from(r);
        for dx in -r..=r {
            for dy in -r..=r {
                for dz in -r..=r {
                    let n = [
                        i64::from(gv[0]) + dx,
                        i64::from(gv[1]) + dy,
                        i64::from(gv[2]) + dz,
                    ];
                    if reader.occupied(n) {
                        return true;
                    }
                }
            }
        }
        false
    }

    pub(crate) fn occupied_within_counted(
        &self,
        gv: [i32; 3],
        r: u32,
        reach: CorridorReach,
    ) -> (bool, u64) {
        let reader = self.cell_reader(reach);
        let r = i64::from(r);
        let mut read = 0_u64;
        for dx in -r..=r {
            for dy in -r..=r {
                for dz in -r..=r {
                    let n = [
                        i64::from(gv[0]) + dx,
                        i64::from(gv[1]) + dy,
                        i64::from(gv[2]) + dz,
                    ];
                    read += 1;
                    if reader.occupied(n) {
                        return (true, read);
                    }
                }
            }
        }
        (false, read)
    }

    #[cfg(test)]
    pub fn needs_recenter(&self, wx: f32, wy: f32, wz: f32, margin_frac: f32) -> bool {
        self.needs_recenter_xy_z(wx, wy, wz, margin_frac, margin_frac)
    }

    pub fn needs_recenter_xy_z(
        &self,
        wx: f32,
        wy: f32,
        wz: f32,
        xy_frac: f32,
        z_frac: f32,
    ) -> bool {
        let margin_x = self.dim_x as f32 * self.resolution * xy_frac;
        let margin_y = self.dim_y as f32 * self.resolution * xy_frac;
        let margin_z = self.dim_z as f32 * self.resolution * z_frac;

        let extent_x = self.origin_x + self.dim_x as f32 * self.resolution;
        let extent_y = self.origin_y + self.dim_y as f32 * self.resolution;
        let extent_z = self.origin_z + self.dim_z as f32 * self.resolution;

        (wx - self.origin_x) < margin_x
            || (extent_x - wx) < margin_x
            || (wy - self.origin_y) < margin_y
            || (extent_y - wy) < margin_y
            || (wz - self.origin_z) < margin_z
            || (extent_z - wz) < margin_z
    }

    /// Re-centre on (cx, cy, cz): leaving cells go to memory, entering cells load from it.
    /// The origin snaps to the voxel lattice so f32 drift cannot corrupt cell keys.
    pub fn recenter(&mut self, cx: f32, cy: f32, cz: f32) {
        let new_origin_x = cx - (self.dim_x as f32 * self.resolution) / 2.0;
        let new_origin_y = cy - (self.dim_y as f32 * self.resolution) / 2.0;
        let new_origin_z = cz - (self.dim_z as f32 * self.resolution) / 2.0;

        let shift_x = ((new_origin_x - self.origin_x) / self.resolution).round() as isize;
        let shift_y = ((new_origin_y - self.origin_y) / self.resolution).round() as isize;
        let shift_z = ((new_origin_z - self.origin_z) / self.resolution).round() as isize;

        if shift_x == 0 && shift_y == 0 && shift_z == 0 {
            return;
        }

        let dim_x = self.dim_x as isize;
        let dim_y = self.dim_y as isize;
        let dim_z = self.dim_z as isize;

        let mut memory = self.memory.take();

        let old_origin_voxel = self.origin_voxel();

        if let Some(mem) = memory.as_mut() {
            // Zero overlap means an odometry jump: skip capture so no garbage is stored.
            let zero_overlap = shift_x.unsigned_abs() >= self.dim_x
                || shift_y.unsigned_abs() >= self.dim_y
                || shift_z.unsigned_abs() >= self.dim_z;
            if !zero_overlap {
                for oz in 0..dim_z {
                    let nz = oz - shift_z;
                    let z_out = nz < 0 || nz >= dim_z;
                    for oy in 0..dim_y {
                        let ny = oy - shift_y;
                        let zy_out = z_out || ny < 0 || ny >= dim_y;
                        for ox in 0..dim_x {
                            let nx = ox - shift_x;
                            if zy_out || nx < 0 || nx >= dim_x {
                                let state =
                                    self.data[self.index(ox as usize, oy as usize, oz as usize)];
                                if state != UNKNOWN {
                                    mem.store(
                                        [
                                            old_origin_voxel[0] + ox as i32,
                                            old_origin_voxel[1] + oy as i32,
                                            old_origin_voxel[2] + oz as i32,
                                        ],
                                        state,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        let new_origin_voxel = [
            old_origin_voxel[0] + shift_x as i32,
            old_origin_voxel[1] + shift_y as i32,
            old_origin_voxel[2] + shift_z as i32,
        ];
        // Memory keeps no evidence, so a remembered OCCUPIED cell restores at EVIDENCE_SOLID.
        let mut new_data = vec![UNKNOWN; self.data.len()];
        let mut new_evidence = vec![0_u8; self.data.len()];
        for nz in 0..dim_z {
            let oz = nz + shift_z;
            let z_in = oz >= 0 && oz < dim_z;
            for ny in 0..dim_y {
                let oy = ny + shift_y;
                let zy_in = z_in && oy >= 0 && oy < dim_y;
                for nx in 0..dim_x {
                    let ox = nx + shift_x;
                    let new_idx = self.index(nx as usize, ny as usize, nz as usize);
                    if zy_in && ox >= 0 && ox < dim_x {
                        let old_idx = self.index(ox as usize, oy as usize, oz as usize);
                        new_data[new_idx] = self.data[old_idx];
                        new_evidence[new_idx] = self.evidence[old_idx];
                    } else if let Some(mem) = memory.as_mut() {
                        let state = mem.load_hot([
                            new_origin_voxel[0] + nx as i32,
                            new_origin_voxel[1] + ny as i32,
                            new_origin_voxel[2] + nz as i32,
                        ]);
                        new_data[new_idx] = state;
                        if state == OCCUPIED {
                            new_evidence[new_idx] = EVIDENCE_SOLID;
                        }
                    }
                }
            }
        }

        self.data = new_data;
        self.evidence = new_evidence;
        self.miss_epoch.fill(0);
        self.memory = memory;
        // Snap after the shift: a bare += accumulates f32 drift off the lattice.
        self.origin_x += shift_x as f32 * self.resolution;
        self.origin_y += shift_y as f32 * self.resolution;
        self.origin_z += shift_z as f32 * self.resolution;
        self.origin_x = Self::snap_to_lattice(self.origin_x, self.resolution);
        self.origin_y = Self::snap_to_lattice(self.origin_y, self.resolution);
        self.origin_z = Self::snap_to_lattice(self.origin_z, self.resolution);
    }

    /// Exactly half a voxel is allowed: an unaligned user-set origin re-anchors once.
    fn snap_to_lattice(origin: f32, resolution: f32) -> f32 {
        let snapped = (origin / resolution).round() * resolution;
        debug_assert!(
            (snapped - origin).abs() <= resolution * 0.5 + f32::EPSILON,
            "recenter origin snap correction {} exceeds res/2 ({}) — \
             accumulated drift would re-anchor to the wrong lattice point",
            (snapped - origin).abs(),
            resolution * 0.5,
        );
        snapped
    }
}

/// Test helper: mark UNKNOWN cells along a -> b FREE, as the sensor would; walls stay.
#[cfg(test)]
pub(crate) fn observe_leg(grid: &mut VoxelGrid, a: [f32; 3], b: [f32; 3]) {
    let res = grid.resolution();
    let centre = |p: [f32; 3]| {
        let (ox, oy, oz) = grid.origin();
        let o = [ox, oy, oz];
        [0, 1, 2].map(|k| o[k] + (((p[k] - o[k]) / res).floor() + 0.5) * res)
    };
    let (ca, cb) = (centre(a), centre(b));
    let len = [0, 1, 2]
        .map(|k| (b[k] - a[k]).abs().max((cb[k] - ca[k]).abs()))
        .iter()
        .fold(0.0_f32, |m, v| m.max(*v));
    let steps = ((len / res) * 16.0).ceil() as usize + 1;
    for (p, q) in [(a, b), (ca, cb)] {
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            let w = [0, 1, 2].map(|k| p[k] + t * (q[k] - p[k]));
            if let Some((ix, iy, iz)) = grid.world_to_grid(w[0], w[1], w[2]) {
                if grid.get_voxel(ix, iy, iz) == UNKNOWN {
                    grid.set_voxel(ix, iy, iz, FREE);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unknown_default() {
        let grid = VoxelGrid::new(10, 10, 5, 0.2);
        for ix in 0..10 {
            for iy in 0..10 {
                for iz in 0..5 {
                    assert_eq!(grid.get_voxel(ix, iy, iz), UNKNOWN);
                }
            }
        }
    }

    #[test]
    fn test_set_get_voxel() {
        let mut grid = VoxelGrid::new(10, 10, 5, 0.2);

        grid.set_voxel(3, 4, 2, OCCUPIED);
        assert_eq!(grid.get_voxel(3, 4, 2), OCCUPIED);

        grid.set_voxel(3, 4, 2, FREE);
        assert_eq!(grid.get_voxel(3, 4, 2), FREE);

        assert_eq!(grid.get_voxel(0, 0, 0), UNKNOWN);
    }

    #[test]
    fn test_out_of_bounds() {
        let mut grid = VoxelGrid::new(10, 10, 5, 0.2);

        assert_eq!(grid.get_voxel(10, 0, 0), UNKNOWN);
        assert_eq!(grid.get_voxel(0, 10, 0), UNKNOWN);
        assert_eq!(grid.get_voxel(0, 0, 5), UNKNOWN);

        grid.set_voxel(100, 100, 100, OCCUPIED);
    }

    #[test]
    fn test_world_to_grid() {
        let grid = VoxelGrid::new(100, 100, 50, 0.2);

        assert_eq!(grid.world_to_grid(0.0, 0.0, 0.0), Some((0, 0, 0)));

        assert_eq!(grid.world_to_grid(1.0, 2.0, 0.4), Some((5, 10, 2)));

        assert_eq!(grid.world_to_grid(19.9, 0.0, 0.0), Some((99, 0, 0)));

        assert_eq!(grid.world_to_grid(20.0, 0.0, 0.0), None);

        assert_eq!(grid.world_to_grid(-0.1, 0.0, 0.0), None);
    }

    #[test]
    fn test_world_to_grid_with_offset_origin() {
        let mut grid = VoxelGrid::new(100, 100, 50, 0.2);
        grid.set_origin(-10.0, -10.0, -5.0);

        assert_eq!(grid.world_to_grid(-10.0, -10.0, -5.0), Some((0, 0, 0)));

        assert_eq!(grid.world_to_grid(0.0, 0.0, 0.0), Some((50, 50, 25)));

        assert_eq!(grid.world_to_grid(10.0, 10.0, 5.0), None);
    }

    #[test]
    fn test_grid_to_world() {
        let grid = VoxelGrid::new(100, 100, 50, 0.2);

        let (wx, wy, wz) = grid.grid_to_world(0, 0, 0);
        assert!((wx - 0.1).abs() < 1e-6);
        assert!((wy - 0.1).abs() < 1e-6);
        assert!((wz - 0.1).abs() < 1e-6);

        let (wx, wy, wz) = grid.grid_to_world(5, 10, 2);
        assert!((wx - 1.1).abs() < 1e-6);
        assert!((wy - 2.1).abs() < 1e-6);
        assert!((wz - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_world_grid_round_trip() {
        let grid = VoxelGrid::new(100, 100, 50, 0.2);

        let (wx, wy, wz) = grid.grid_to_world(7, 13, 4);
        let result = grid.world_to_grid(wx, wy, wz);
        assert_eq!(result, Some((7, 13, 4)));
    }

    #[test]
    fn test_index_layout() {
        let grid = VoxelGrid::new(10, 10, 5, 0.2);
        assert_eq!(grid.index(0, 0, 0), 0);
        assert_eq!(grid.index(1, 0, 0), 1);
        assert_eq!(grid.index(0, 1, 0), 10);
        assert_eq!(grid.index(0, 0, 1), 100);
        assert_eq!(grid.index(3, 4, 2), 2 * 100 + 4 * 10 + 3);
    }

    #[test]
    fn test_insert_single_point() {
        let mut grid = VoxelGrid::new(10, 10, 5, 0.2);

        let origin = [0.1_f32, 0.1, 0.1];
        let cloud = [0.9_f32, 0.1, 0.1];

        grid.insert_cloud(&cloud, &origin);

        assert_eq!(grid.get_voxel(4, 0, 0), OCCUPIED);

        assert_eq!(grid.get_voxel(0, 0, 0), FREE);
        assert_eq!(grid.get_voxel(1, 0, 0), FREE);
        assert_eq!(grid.get_voxel(2, 0, 0), FREE);
        assert_eq!(grid.get_voxel(3, 0, 0), FREE);

        assert_eq!(grid.get_voxel(5, 5, 2), UNKNOWN);
    }

    #[test]
    fn test_free_ray_path() {
        let mut grid = VoxelGrid::new(10, 10, 5, 0.2);

        let origin = [0.1_f32, 0.1, 0.1];
        let cloud = [0.9_f32, 0.9, 0.1];

        grid.insert_cloud(&cloud, &origin);

        assert_eq!(grid.get_voxel(4, 4, 0), OCCUPIED);

        assert_eq!(grid.get_voxel(0, 0, 0), FREE);
        assert_eq!(grid.get_voxel(1, 1, 0), FREE);
        assert_eq!(grid.get_voxel(2, 2, 0), FREE);
        assert_eq!(grid.get_voxel(3, 3, 0), FREE);

        assert_eq!(grid.get_voxel(1, 0, 0), UNKNOWN);
        assert_eq!(grid.get_voxel(0, 1, 0), UNKNOWN);
    }

    #[test]
    fn test_occupied_at_endpoint() {
        let mut grid = VoxelGrid::new(10, 10, 5, 0.2);

        let origin = [0.1_f32, 0.1, 0.1];

        let cloud1 = [0.9_f32, 0.1, 0.1];
        grid.insert_cloud(&cloud1, &origin);
        assert_eq!(grid.get_voxel(2, 0, 0), FREE);

        let cloud2 = [0.5_f32, 0.1, 0.1];
        grid.insert_cloud(&cloud2, &origin);
        assert_eq!(grid.get_voxel(2, 0, 0), OCCUPIED);
    }

    #[test]
    fn test_evidenced_wall_survives_overshoot_carve() {
        let mut grid = VoxelGrid::new(100, 100, 50, 0.2);
        let origin = [5.0_f32, 5.0, 5.0];

        let cell_a = grid.world_to_grid(7.1, 5.0, 5.0).expect("cell A in window");
        let cell_b = grid.world_to_grid(7.3, 5.0, 5.0).expect("cell B in window");
        let cell_o = grid
            .world_to_grid(5.0, 5.0, 5.0)
            .expect("origin cell in window");
        assert_eq!(cell_b.0, cell_a.0 + 1);
        assert_eq!((cell_b.1, cell_b.2), (cell_a.1, cell_a.2));

        grid.insert_cloud(&[7.1, 5.0, 5.0], &origin);
        grid.insert_cloud(&[7.1, 5.0, 5.0], &origin);
        assert_eq!(grid.get_voxel(cell_a.0, cell_a.1, cell_a.2), OCCUPIED);
        assert!(grid.evidence(cell_a.0, cell_a.1, cell_a.2) >= EVIDENCE_SOLID);

        grid.insert_cloud(&[7.3, 5.0, 5.0], &origin);

        assert_eq!(
            grid.get_voxel(cell_a.0, cell_a.1, cell_a.2),
            OCCUPIED,
            "an evidenced wall cell was erased by a single overshot ray \
             (latest-wins regression)"
        );
        assert_eq!(
            grid.get_voxel(cell_b.0, cell_b.1, cell_b.2),
            UNKNOWN,
            "the overshot endpoint was planted beyond the evidenced wall"
        );
        for ix in cell_o.0..cell_a.0 {
            assert_eq!(grid.get_voxel(ix, cell_a.1, cell_a.2), FREE);
        }
        assert_eq!(
            grid.evidence(cell_a.0, cell_a.1, cell_a.2),
            2 * EVIDENCE_HIT - EVIDENCE_MISS
        );
    }

    #[test]
    fn test_insert_cloud_out_of_bounds() {
        let mut grid = VoxelGrid::new(10, 10, 5, 0.2);

        let origin = [0.1_f32, 0.1, 0.1];

        let cloud = [100.0_f32, 100.0, 100.0];
        grid.insert_cloud(&cloud, &origin);

        let origin_outside = [-50.0_f32, -50.0, -50.0];
        let cloud2 = [0.5_f32, 0.5, 0.5];
        grid.insert_cloud(&cloud2, &origin_outside);
    }

    #[test]
    fn test_insert_cloud_multiple_points() {
        let mut grid = VoxelGrid::new(10, 10, 5, 0.2);

        let origin = [0.1_f32, 0.1, 0.1];

        let cloud = [0.9_f32, 0.1, 0.1, 0.1, 0.9, 0.1];

        grid.insert_cloud(&cloud, &origin);

        assert_eq!(grid.get_voxel(4, 0, 0), OCCUPIED);
        assert_eq!(grid.get_voxel(0, 4, 0), OCCUPIED);

        assert_eq!(grid.get_voxel(0, 0, 0), FREE);

        assert_eq!(grid.get_voxel(2, 0, 0), FREE);
        assert_eq!(grid.get_voxel(0, 2, 0), FREE);
    }

    #[test]
    fn test_insert_drops_non_finite_points() {
        let mut grid = VoxelGrid::new(10, 10, 5, 0.2);
        let origin = [0.1_f32, 0.1, 0.1];
        let cloud = [
            0.9_f32,
            0.1,
            0.1,
            f32::INFINITY,
            0.1,
            0.1,
            f32::NEG_INFINITY,
            0.1,
            0.1,
            f32::NAN,
            0.1,
            0.1,
            0.1,
            f32::NAN,
            0.1,
        ];

        grid.insert_cloud(&cloud, &origin);

        assert_eq!(grid.get_voxel(4, 0, 0), OCCUPIED);
        assert_eq!(grid.get_voxel(1, 0, 0), FREE);
    }

    #[test]
    fn test_insert_all_non_finite_is_noop() {
        let mut grid = VoxelGrid::new(10, 10, 5, 0.2);
        let origin = [0.1_f32, 0.1, 0.1];
        let cloud = [
            f32::INFINITY,
            f32::INFINITY,
            f32::INFINITY,
            f32::NAN,
            f32::NAN,
            f32::NAN,
        ];

        grid.insert_cloud(&cloud, &origin);

        for ix in 0..10 {
            for iy in 0..10 {
                for iz in 0..5 {
                    assert_eq!(grid.get_voxel(ix, iy, iz), UNKNOWN);
                }
            }
        }
    }

    #[test]
    fn test_insert_non_finite_origin_is_noop() {
        let mut grid = VoxelGrid::new(10, 10, 5, 0.2);
        let origin = [f32::NAN, 0.1, 0.1];
        let cloud = [0.9_f32, 0.1, 0.1];

        grid.insert_cloud(&cloud, &origin);

        assert_eq!(grid.get_voxel(4, 0, 0), UNKNOWN);
    }

    #[test]
    fn test_insert_same_origin_and_point() {
        let mut grid = VoxelGrid::new(10, 10, 5, 0.2);

        let origin = [0.1_f32, 0.1, 0.1];
        let cloud = [0.1_f32, 0.1, 0.1];

        grid.insert_cloud(&cloud, &origin);

        assert_eq!(grid.get_voxel(0, 0, 0), OCCUPIED);
    }

    #[test]
    fn test_recenter_preserves_inner() {
        let mut grid = VoxelGrid::new(10, 10, 5, 0.2);

        grid.set_voxel(5, 5, 2, OCCUPIED);

        grid.recenter(1.0, 1.0, 0.5);

        assert_eq!(grid.get_voxel(5, 5, 2), OCCUPIED);
    }

    #[test]
    fn test_recenter_shifts_data() {
        let mut grid = VoxelGrid::new(10, 10, 5, 0.2);

        grid.set_voxel(7, 5, 2, OCCUPIED);

        grid.recenter(1.4, 1.0, 0.5);

        assert_eq!(grid.get_voxel(5, 5, 2), OCCUPIED);

        assert_eq!(grid.get_voxel(7, 5, 2), UNKNOWN);
    }

    #[test]
    fn test_recenter_no_shift() {
        let mut grid = VoxelGrid::new(10, 10, 5, 0.2);
        grid.set_voxel(3, 3, 1, OCCUPIED);

        grid.recenter(1.0, 1.0, 0.5);

        assert_eq!(grid.get_voxel(3, 3, 1), OCCUPIED);
    }

    #[test]
    fn test_recenter_complete_shift() {
        let mut grid = VoxelGrid::new(10, 10, 5, 0.2);
        grid.set_voxel(5, 5, 2, OCCUPIED);

        grid.recenter(100.0, 100.0, 50.0);

        for ix in 0..10 {
            for iy in 0..10 {
                for iz in 0..5 {
                    assert_eq!(grid.get_voxel(ix, iy, iz), UNKNOWN);
                }
            }
        }
    }

    #[test]
    fn test_recenter_chain_keeps_origin_on_voxel_lattice() {
        let mut grid = VoxelGrid::new(100, 100, 50, 0.2);

        let (mx, my, mz) = grid.grid_to_world(50, 50, 25);
        grid.set_voxel(50, 50, 25, OCCUPIED);

        // Alternating equal steps cancel exactly in f32, so none here.
        const CHAIN: [i32; 21] = [
            -5, 3, 13, -5, 7, -3, -7, -5, -3, 5, -5, 13, -3, -7, -9, 9, 9, 7, -7, 5, -7,
        ];
        let mut k_cum: i32 = 0;
        for step in CHAIN {
            k_cum += step;
            let cz = 5.0_f32 + (k_cum as f32) * 0.2_f32;
            grid.recenter(10.0, 10.0, cz);
        }
        assert_eq!(k_cum, 5, "chain net shift drifted from the documented K");

        let (ox, oy, oz) = grid.origin();
        assert_eq!(
            oz.to_bits(),
            (5.0_f32 * 0.2_f32).to_bits(),
            "origin_z drifted off the voxel lattice after the recenter chain \
             ({oz:?} != {:?}) — the A6 origin snap in recenter regressed",
            5.0_f32 * 0.2_f32,
        );
        assert_eq!(
            ox.to_bits(),
            0.0_f32.to_bits(),
            "origin_x moved on a z-only chain"
        );
        assert_eq!(
            oy.to_bits(),
            0.0_f32.to_bits(),
            "origin_y moved on a z-only chain"
        );

        let (gx, gy, gz) = grid
            .world_to_grid(mx, my, mz)
            .expect("marked voxel left the window — chain/window mismatch");
        assert_eq!(
            grid.get_voxel(gx, gy, gz),
            OCCUPIED,
            "marked voxel no longer OCCUPIED at its original world position",
        );
    }

    #[test]
    fn test_needs_recenter() {
        let grid = VoxelGrid::new(10, 10, 5, 0.2);

        assert!(!grid.needs_recenter(1.0, 1.0, 0.5, 0.2));

        assert!(grid.needs_recenter(0.3, 1.0, 0.5, 0.2));

        assert!(grid.needs_recenter(1.7, 1.0, 0.5, 0.2));

        assert!(!grid.needs_recenter(0.5, 1.0, 0.5, 0.2));
    }

    #[test]
    fn test_needs_recenter_xy_z_splits_the_horizontal_and_vertical_margins() {
        let grid = VoxelGrid::new(100, 100, 50, 0.2);
        let (c, cz) = (10.0_f32, 5.0_f32);
        for (x, y) in [(5.0, c), (15.0, c), (c, 5.0), (c, 15.0)] {
            assert!(grid.needs_recenter_xy_z(x, y, cz, 0.3, 0.2), "({x}, {y})");
            assert!(
                !grid.needs_recenter_xy_z(x, y, cz, 0.2, 0.3),
                "({x}, {y}) swapped"
            );
        }
        for (x, y) in [(6.2, c), (13.8, c), (c, 6.2), (c, 13.8)] {
            assert!(!grid.needs_recenter_xy_z(x, y, cz, 0.3, 0.2), "({x}, {y})");
        }
        for z in [2.5_f32, 7.5] {
            assert!(!grid.needs_recenter_xy_z(c, c, z, 0.3, 0.2), "z {z}");
            assert!(grid.needs_recenter_xy_z(c, c, z, 0.2, 0.3), "z {z} swapped");
        }
        for z in [1.8_f32, 8.2] {
            assert!(grid.needs_recenter_xy_z(c, c, z, 0.3, 0.2), "z {z}");
        }
        for i in 0..=40 {
            let v = i as f32 * 0.5;
            for f in [0.2_f32, 0.3] {
                for p in [[v, c, cz], [c, v, cz], [c, c, v / 2.0]] {
                    assert_eq!(
                        grid.needs_recenter(p[0], p[1], p[2], f),
                        grid.needs_recenter_xy_z(p[0], p[1], p[2], f, f),
                        "{p:?} at {f}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_los_clear_through_free() {
        let mut grid = VoxelGrid::new(10, 10, 5, 0.2);
        for ix in 0..10 {
            grid.set_voxel(ix, 0, 0, FREE);
        }
        assert!(grid.line_of_sight([0.1, 0.1, 0.1], [1.9, 0.1, 0.1]));
    }

    #[test]
    fn test_los_passes_through_unknown() {
        // UNKNOWN must stay transparent, or a fresh graph could not create edges.
        let grid = VoxelGrid::new(10, 10, 5, 0.2);
        assert!(
            grid.line_of_sight([0.1, 0.1, 0.1], [1.9, 0.1, 0.1]),
            "UNKNOWN voxels must be transparent to LOS"
        );
    }

    #[test]
    fn test_los_blocked_by_occupied() {
        let mut grid = VoxelGrid::new(10, 10, 5, 0.2);
        grid.set_voxel(5, 0, 0, OCCUPIED);
        assert!(!grid.line_of_sight([0.1, 0.1, 0.1], [1.9, 0.1, 0.1]));
    }

    #[test]
    fn test_los_degenerate_zero_length() {
        let grid = VoxelGrid::new(10, 10, 5, 0.2);
        assert!(grid.line_of_sight([0.5, 0.5, 0.1], [0.5, 0.5, 0.1]));

        let mut g2 = VoxelGrid::new(10, 10, 5, 0.2);
        g2.set_voxel(2, 2, 0, OCCUPIED);
        assert!(g2.line_of_sight([0.5, 0.5, 0.1], [0.5, 0.5, 0.1]));
    }

    fn mem_grid() -> VoxelGrid {
        let mut g = VoxelGrid::new(100, 100, 50, 0.2);
        g.enable_world_memory();
        g
    }

    /// Each step stays under the grid dim; a larger jump trips the odom-jump guard.
    fn scroll_away_and_back_x(grid: &mut VoxelGrid) {
        grid.recenter(22.0, 10.0, 5.0);
        grid.recenter(34.0, 10.0, 5.0);
        grid.recenter(22.0, 10.0, 5.0);
        grid.recenter(10.0, 10.0, 5.0);
    }

    fn state_at(grid: &VoxelGrid, w: [f32; 3]) -> u8 {
        let (ix, iy, iz) = grid
            .world_to_grid(w[0], w[1], w[2])
            .expect("world coordinate must be inside the window");
        grid.get_voxel(ix, iy, iz)
    }

    #[test]
    fn test_recenter_roundtrip_restores_scrolled_out_state() {
        let mut grid = mem_grid();
        let sensor = [5.1_f32, 10.1, 5.1];
        let cloud = [7.1_f32, 10.1, 5.1];
        grid.insert_cloud(&cloud, &sensor);

        let ray_worlds: Vec<[f32; 3]> = (25..35)
            .map(|ix| {
                let (x, y, z) = grid.grid_to_world(ix, 50, 25);
                [x, y, z]
            })
            .collect();
        let endpoint = {
            let (x, y, z) = grid.grid_to_world(35, 50, 25);
            [x, y, z]
        };
        let never_observed = {
            let (x, y, z) = grid.grid_to_world(15, 15, 5);
            [x, y, z]
        };
        for w in &ray_worlds {
            assert_eq!(state_at(&grid, *w), FREE);
        }
        assert_eq!(state_at(&grid, endpoint), OCCUPIED);
        assert_eq!(state_at(&grid, never_observed), UNKNOWN);

        scroll_away_and_back_x(&mut grid);

        for w in &ray_worlds {
            assert_eq!(
                state_at(&grid, *w),
                FREE,
                "ray voxel at world {w:?} not restored FREE after the round \
                 trip — the recenter treadmill survived"
            );
        }
        assert_eq!(
            state_at(&grid, endpoint),
            OCCUPIED,
            "endpoint not restored OCCUPIED after the round trip"
        );
        assert_eq!(
            state_at(&grid, never_observed),
            UNKNOWN,
            "never-observed voxel must stay UNKNOWN"
        );

        let mut off = VoxelGrid::new(100, 100, 50, 0.2);
        off.insert_cloud(&cloud, &sensor);
        scroll_away_and_back_x(&mut off);
        assert_eq!(
            state_at(&off, endpoint),
            UNKNOWN,
            "memory-None grid unexpectedly restored scrolled-out state — \
             the legacy path forked"
        );
        assert_eq!(state_at(&off, ray_worlds[0]), UNKNOWN);
    }

    #[test]
    fn test_recenter_fill_does_not_invent_observations() {
        let mut grid = mem_grid();
        grid.insert_cloud(&[7.1, 10.1, 5.1], &[5.1, 10.1, 5.1]);
        assert!(
            grid.data().iter().any(|&v| v != UNKNOWN),
            "fixture must hold observed content"
        );
        grid.recenter(10.0, 22.0, 5.0);
        grid.recenter(10.0, 34.0, 5.0);
        assert!(
            grid.data().iter().all(|&v| v == UNKNOWN),
            "scrolled-in virgin space must be UNKNOWN — the fill invented \
             observations (premature-Done direction)"
        );
    }

    #[test]
    fn test_recenter_freshness_wins_through_scroll_cycles() {
        let mut grid = mem_grid();
        let w = [5.1_f32, 10.1, 5.1];
        let (ix, iy, iz) = grid.world_to_grid(w[0], w[1], w[2]).unwrap();
        grid.set_voxel(ix, iy, iz, FREE);

        scroll_away_and_back_x(&mut grid);
        assert_eq!(
            state_at(&grid, w),
            FREE,
            "first round trip must restore FREE"
        );

        let (ix, iy, iz) = grid.world_to_grid(w[0], w[1], w[2]).unwrap();
        grid.set_voxel(ix, iy, iz, OCCUPIED);
        scroll_away_and_back_x(&mut grid);
        assert_eq!(
            state_at(&grid, w),
            OCCUPIED,
            "freshest observation must win — capture did not refresh the \
             memory entry (first-write-wins bug)"
        );
    }

    #[test]
    fn test_recenter_in_window_data_authoritative_over_stale_memory() {
        let mut grid = mem_grid();
        let w = [5.1_f32, 10.1, 5.1];
        let gvox = [25, 50, 25]; // floor(w / 0.2) per axis
        let (ix, iy, iz) = grid.world_to_grid(w[0], w[1], w[2]).unwrap();
        grid.set_voxel(ix, iy, iz, FREE);
        scroll_away_and_back_x(&mut grid);

        let (ix, iy, iz) = grid.world_to_grid(w[0], w[1], w[2]).unwrap();
        grid.set_voxel(ix, iy, iz, OCCUPIED);
        assert_eq!(
            grid.world_memory().unwrap().load(gvox),
            FREE,
            "precondition: the memory entry must be stale-FREE"
        );

        grid.recenter(12.0, 10.0, 5.0);
        assert_eq!(
            state_at(&grid, w),
            OCCUPIED,
            "overlap copy must win — the fill consulted stale memory for an \
             in-window cell (whole-window fill regression)"
        );
        assert_eq!(
            grid.world_memory().unwrap().load(gvox),
            FREE,
            "a retained (never-departed) cell must not be re-captured"
        );
    }

    #[test]
    fn test_recenter_memory_none_equals_memory_empty() {
        let build = || {
            let mut g = VoxelGrid::new(100, 100, 50, 0.2);
            g.insert_cloud(&[7.1, 10.1, 5.1, 13.1, 10.1, 5.1], &[10.1, 10.1, 5.1]);
            let (ix, iy, iz) = g.world_to_grid(4.1, 4.1, 2.1).unwrap();
            g.set_voxel(ix, iy, iz, OCCUPIED);
            g
        };
        let mut g_none = build();
        let mut g_mem = build();
        g_mem.enable_world_memory();
        assert_eq!(
            g_none.data(),
            g_mem.data(),
            "twin fixtures diverged pre-recenter"
        );

        g_none.recenter(13.0, 11.0, 5.4);
        g_mem.recenter(13.0, 11.0, 5.4);

        assert_eq!(
            g_none.data(),
            g_mem.data(),
            "memory-None and memory-enabled-but-empty recenters must be \
             byte-identical — the legacy path forked"
        );
        assert_eq!(g_none.origin(), g_mem.origin());
    }

    #[test]
    fn test_los_blocked_by_remembered_wall_after_scrollback() {
        let mut grid = mem_grid();
        grid.set_voxel(50, 50, 25, OCCUPIED);
        let a = [8.1_f32, 10.1, 5.1];
        let b = [12.1_f32, 10.1, 5.1];
        assert!(
            !grid.line_of_sight(a, b),
            "fixture: wall must block pre-scroll"
        );

        scroll_away_and_back_x(&mut grid);

        assert_eq!(
            state_at(&grid, [10.1, 10.1, 5.1]),
            OCCUPIED,
            "wall must scroll back in as OCCUPIED"
        );
        assert!(
            !grid.line_of_sight(a, b),
            "LOS passes through a REMEMBERED wall after scroll-back — the \
             fly-through-known-wall closure regressed (EX3 code returns \
             true here through re-minted UNKNOWN)"
        );
    }

    #[test]
    fn test_zero_overlap_recenter_captures_nothing() {
        let mut grid = mem_grid();
        grid.set_voxel(50, 50, 25, OCCUPIED);
        grid.set_voxel(25, 50, 25, FREE);
        assert_eq!(
            grid.world_memory().unwrap().chunk_count(),
            0,
            "precondition: memory starts empty"
        );

        // Shift exactly dim_x (100 voxels = 20 m): the zero-overlap edge.
        grid.recenter(30.0, 10.0, 5.0);

        let mem = grid.world_memory().unwrap();
        assert_eq!(
            mem.chunk_count(),
            0,
            "zero-overlap recenter captured into memory — the Q4 guard is \
             missing or its predicate is wrong (> vs >=, all-axes vs any-axis)"
        );
        assert_eq!(
            mem.load([50, 50, 25]),
            UNKNOWN,
            "spot load: the OCCUPIED cell must NOT have been captured"
        );
        assert_eq!(
            mem.load([25, 50, 25]),
            UNKNOWN,
            "spot load: the FREE cell must NOT have been captured"
        );
        assert!(
            grid.data().iter().all(|&v| v == UNKNOWN),
            "virgin destination window must be all-UNKNOWN (fill finds nothing)"
        );
    }

    #[test]
    fn test_odom_jump_garbage_window_does_not_poison_memory() {
        let mut grid = mem_grid();
        let w_occ = [5.1_f32, 10.1, 5.1]; // gvox [25,50,25]
        let w_free = [5.3_f32, 10.1, 5.1];
        let (ix, iy, iz) = grid.world_to_grid(w_occ[0], w_occ[1], w_occ[2]).unwrap();
        grid.set_voxel(ix, iy, iz, OCCUPIED);
        let (ix, iy, iz) = grid.world_to_grid(w_free[0], w_free[1], w_free[2]).unwrap();
        grid.set_voxel(ix, iy, iz, FREE);
        grid.recenter(22.0, 10.0, 5.0);
        grid.recenter(34.0, 10.0, 5.0);
        let chunks_real = grid.world_memory().unwrap().chunk_count();
        assert!(chunks_real > 0, "precondition: real observations captured");
        assert_eq!(
            grid.world_memory().unwrap().load([25, 50, 25]),
            OCCUPIED,
            "precondition: real memory present"
        );

        grid.recenter(200.0, 10.0, 5.0);
        grid.insert_cloud(&[202.1, 10.1, 5.1], &[200.1, 10.1, 5.1]);
        assert!(
            grid.data().iter().any(|&v| v != UNKNOWN),
            "precondition: garbage written in the teleport window"
        );

        grid.recenter(10.0, 10.0, 5.0);

        let mem = grid.world_memory().unwrap();
        assert_eq!(
            mem.load([1010, 50, 25]),
            UNKNOWN,
            "garbage endpoint reached memory — the guard failed to skip \
             capture on a zero-overlap recenter"
        );
        assert_eq!(
            mem.load([1005, 50, 25]),
            UNKNOWN,
            "garbage ray cell reached memory"
        );
        assert_eq!(
            mem.chunk_count(),
            chunks_real,
            "memory grew across the teleport episode — garbage-keyed cells \
             were captured"
        );
        assert_eq!(
            state_at(&grid, w_occ),
            OCCUPIED,
            "return leg did not restore real memory — the guard must skip \
             capture ONLY, never fill"
        );
        assert_eq!(state_at(&grid, w_free), FREE);
        assert_eq!(
            state_at(&grid, [15.1, 15.1, 5.1]),
            UNKNOWN,
            "never-observed space must stay UNKNOWN after the restore"
        );
    }

    #[test]
    fn test_partial_overlap_captures_only_departing_complement() {
        let mut grid = mem_grid();
        grid.set_voxel(5, 50, 25, OCCUPIED);
        grid.set_voxel(50, 50, 25, FREE);

        grid.recenter(12.0, 10.0, 5.0); // shift +10 voxels on x

        let mem = grid.world_memory().unwrap();
        assert_eq!(
            mem.load([5, 50, 25]),
            OCCUPIED,
            "departed voxel must be captured at its GVox"
        );
        assert_eq!(
            mem.load([50, 50, 25]),
            UNKNOWN,
            "retained voxel must NOT be captured — capture iterated the \
             whole window instead of the departing complement"
        );
        assert_eq!(
            state_at(&grid, [10.1, 10.1, 5.1]),
            FREE,
            "retained voxel must survive in-window via the overlap copy"
        );
    }

    #[test]
    fn test_recenter_fill_is_pure_memory_read() {
        let mut grid = mem_grid();
        grid.set_voxel(25, 50, 25, FREE);
        grid.set_voxel(35, 50, 25, OCCUPIED);
        grid.recenter(22.0, 10.0, 5.0);
        grid.recenter(34.0, 10.0, 5.0);
        assert!(
            grid.data().iter().all(|&v| v == UNKNOWN),
            "precondition: the return-leg recenters must be pure-fill \
             (their departing cells all UNKNOWN)"
        );
        let before = grid.world_memory().unwrap().snapshot_for_test();
        assert!(!before.is_empty(), "precondition: memory populated");

        grid.recenter(22.0, 10.0, 5.0);
        grid.recenter(10.0, 10.0, 5.0);

        assert_eq!(
            state_at(&grid, [5.1, 10.1, 5.1]),
            FREE,
            "sanity: the fill restored the remembered region"
        );
        let after = grid.world_memory().unwrap().snapshot_for_test();
        assert_eq!(
            before, after,
            "the fill wrote back to memory — it is not an observation and \
             must never launder fill artifacts into the store"
        );
    }

    #[test]
    fn test_recenter_roundtrip_idempotent() {
        let build = || {
            let mut g = mem_grid();
            g.insert_cloud(
                &[7.1, 10.1, 5.1, 10.1, 13.1, 5.1, 10.1, 10.1, 7.1],
                &[10.1, 10.1, 5.1],
            );
            g
        };
        let mut once = build();
        let mut twice = build();
        let pre: Vec<u8> = once.data().to_vec();
        assert_eq!(twice.data(), &pre[..], "twin fixtures diverged");

        scroll_away_and_back_x(&mut once);
        scroll_away_and_back_x(&mut twice);
        scroll_away_and_back_x(&mut twice);

        assert_eq!(
            once.data(),
            &pre[..],
            "one away-and-back episode corrupted the window"
        );
        assert_eq!(
            twice.data(),
            &pre[..],
            "a second identical episode accumulated corruption (key drift / \
             partial restore)"
        );
        assert_eq!(once.origin(), twice.origin());
        assert_eq!(once.origin(), (0.0, 0.0, 0.0));
    }

    #[test]
    fn test_recenter_chain_lattice_and_departing_voxel_with_memory() {
        let mut grid = VoxelGrid::new(100, 100, 50, 0.2);
        grid.enable_world_memory();

        let (sx, sy, sz) = grid.grid_to_world(50, 50, 25);
        grid.set_voxel(50, 50, 25, OCCUPIED);
        let (mx, my, mz) = grid.grid_to_world(50, 50, 7);
        grid.set_voxel(50, 50, 7, FREE);

        const CHAIN: [i32; 21] = [
            -5, 3, 13, -5, 7, -3, -7, -5, -3, 5, -5, 13, -3, -7, -9, 9, 9, 7, -7, 5, -7,
        ];
        let mut k_cum: i32 = 0;
        for step in CHAIN {
            k_cum += step;
            let cz = 5.0_f32 + (k_cum as f32) * 0.2_f32;
            grid.recenter(10.0, 10.0, cz);
        }
        assert_eq!(k_cum, 5, "chain net shift drifted from the documented K");

        let (ox, oy, oz) = grid.origin();
        assert_eq!(
            oz.to_bits(),
            (5.0_f32 * 0.2_f32).to_bits(),
            "origin_z drifted off the voxel lattice with memory enabled — \
             capture/fill must not perturb the A6 snap"
        );
        assert_eq!(
            ox.to_bits(),
            0.0_f32.to_bits(),
            "origin_x moved on a z-only chain"
        );
        assert_eq!(
            oy.to_bits(),
            0.0_f32.to_bits(),
            "origin_y moved on a z-only chain"
        );

        let (gx, gy, gz) = grid
            .world_to_grid(sx, sy, sz)
            .expect("in-window marked voxel left the window — chain/window mismatch");
        assert_eq!(
            grid.get_voxel(gx, gy, gz),
            OCCUPIED,
            "in-window marked voxel lost its state"
        );
        let (gx, gy, gz) = grid
            .world_to_grid(mx, my, mz)
            .expect("departing voxel must be back in-window at the chain's end");
        assert_eq!(
            grid.get_voxel(gx, gy, gz),
            FREE,
            "departing-and-returning voxel lost its state — capture/fill \
             GVox keys corrupted under the recenter chain"
        );
    }

    /// Returns the changed-voxel count so callers can reject a vacuous check.
    fn assert_changed_voxels_covered(grid: &VoxelGrid, before: &[u8], dirty: DirtyBox) -> usize {
        let (dim_x, dim_y, _) = grid.dims();
        let ov = grid.origin_voxel();
        let (lo, hi) = dirty;
        let mut changed = 0;
        for (idx, (&b, &a)) in before.iter().zip(grid.data().iter()).enumerate() {
            if b == a {
                continue;
            }
            changed += 1;
            let iz = idx / (dim_x * dim_y);
            let rem = idx % (dim_x * dim_y);
            let iy = rem / dim_x;
            let ix = rem % dim_x;
            let gv = [ov[0] + ix as i32, ov[1] + iy as i32, ov[2] + iz as i32];
            for axis in 0..3 {
                assert!(
                    (lo[axis]..=hi[axis]).contains(&gv[axis]),
                    "state-changed voxel at window ({ix},{iy},{iz}) / GVox \
                     {gv:?} escapes the dirty box {lo:?}..={hi:?} on axis \
                     {axis}",
                );
            }
        }
        changed
    }

    #[test]
    fn test_dirty_box_covers_every_state_changed_voxel() {
        let mut grid = VoxelGrid::new(100, 100, 50, 0.2);
        grid.set_origin(-10.0, -10.0, -5.0);
        let before: Vec<u8> = grid.data().to_vec();

        let sensor = [0.1_f32, 0.1, 0.1];
        let cloud = [
            3.1_f32, 0.1, 0.1, -2.9, 0.1, 0.1, 0.1, 3.1, 0.1, 0.1, -2.9, 0.1, 0.1, 0.1, 2.1, 0.1,
            0.1, -1.9, 15.1, 0.1, 0.1, // beyond the +x face → partial ray
        ];
        let dirty = grid
            .insert_cloud(&cloud, &sensor)
            .expect("finite segments traced — must return Some");

        let changed = assert_changed_voxels_covered(&grid, &before, dirty);
        assert!(
            changed > 0,
            "fixture must change voxels — a zero-change conservation \
             check is vacuous"
        );
    }

    #[test]
    fn test_dirty_box_includes_sensor_origin_voxel() {
        let mut grid = VoxelGrid::new(100, 100, 50, 0.2);
        grid.set_origin(-10.0, -10.0, -5.0);

        let sensor = [0.1_f32, 0.1, 0.1];
        let cloud = [3.1_f32, 0.1, 0.1];
        let (min_gv, max_gv) = grid
            .insert_cloud(&cloud, &sensor)
            .expect("one finite segment traced");

        assert_eq!(grid.get_voxel(50, 50, 25), FREE);
        assert_eq!(min_gv, [0, 0, 0], "origin cell GVox must be box.0");
        assert_eq!(max_gv, [15, 0, 0], "endpoint cell GVox must be box.1");
    }

    #[test]
    fn test_dirty_box_none_when_no_finite_segment() {
        let mut grid = mem_grid();
        grid.insert_cloud(&[7.1, 10.1, 5.1], &[5.1, 10.1, 5.1]);
        let before: Vec<u8> = grid.data().to_vec();

        assert_eq!(grid.insert_cloud(&[], &[10.1, 10.1, 5.1]), None);
        assert_eq!(grid.data(), &before[..], "empty cloud must not touch data");

        let junk = [
            f32::INFINITY,
            0.1,
            0.1,
            f32::NEG_INFINITY,
            0.1,
            0.1,
            f32::NAN,
            f32::NAN,
            f32::NAN,
        ];
        assert_eq!(grid.insert_cloud(&junk, &[10.1, 10.1, 5.1]), None);
        assert_eq!(grid.data(), &before[..], "junk cloud must not touch data");

        assert_eq!(
            grid.insert_cloud(&[7.1, 10.1, 5.1], &[f32::NAN, 10.1, 5.1]),
            None
        );
        assert_eq!(
            grid.data(),
            &before[..],
            "NaN origin must drop the whole cloud"
        );
    }

    #[test]
    fn test_dirty_box_ignores_non_finite_points_in_mixed_cloud() {
        let mut mixed_grid = mem_grid();
        let mut clean_grid = mem_grid();
        let sensor = [10.1_f32, 10.1, 5.1];

        let finite_a = [12.1_f32, 10.1, 5.1];
        let finite_b = [10.1_f32, 8.1, 4.1];
        let mixed = [
            finite_a[0],
            finite_a[1],
            finite_a[2],
            f32::INFINITY,
            10.1,
            5.1,
            finite_b[0],
            finite_b[1],
            finite_b[2],
            f32::NEG_INFINITY,
            10.1,
            5.1,
            10.1,
            f32::NAN,
            5.1,
        ];
        let clean = [
            finite_a[0],
            finite_a[1],
            finite_a[2],
            finite_b[0],
            finite_b[1],
            finite_b[2],
        ];

        let box_mixed = mixed_grid.insert_cloud(&mixed, &sensor);
        let box_clean = clean_grid.insert_cloud(&clean, &sensor);

        assert!(box_clean.is_some(), "twin fixture must trace");
        assert_eq!(
            box_mixed, box_clean,
            "non-finite points poisoned the box — saturating casts reached \
             the min/max accumulation"
        );
        assert_eq!(
            mixed_grid.data(),
            clean_grid.data(),
            "mixed cloud and its finite subset must produce identical grids"
        );
    }

    #[test]
    fn test_dirty_box_clamps_to_window() {
        let mut grid = mem_grid();
        let before: Vec<u8> = grid.data().to_vec();
        let sensor = [10.1_f32, 10.1, 5.1];
        let cloud = [60.1_f32, 10.1, 5.1]; // 50 m past the +x face (20 m)
        let dirty = grid
            .insert_cloud(&cloud, &sensor)
            .expect("partial in-window ray must yield a box");
        let ov = grid.origin_voxel();
        let (dim_x, _, _) = grid.dims();
        assert_eq!(
            dirty.1[0],
            ov[0] + dim_x as i32 - 1,
            "box must clamp EXACTLY to the +x face (origin_voxel x + dim_x - 1)"
        );
        assert_eq!(dirty.0, [50, 50, 25], "min corner = sensor cell GVox");
        assert_eq!(dirty.1, [99, 50, 25], "max corner = clamped face cell");
        let changed = assert_changed_voxels_covered(&grid, &before, dirty);
        assert!(changed > 0, "partial ray must have marked in-window cells");

        let mut outside = mem_grid();
        let before_out: Vec<u8> = outside.data().to_vec();
        let result = outside.insert_cloud(&[32.1_f32, 10.1, 5.1], &[30.1, 10.1, 5.1]);
        assert_eq!(
            result, None,
            "wholly out-of-window insertion must encode the empty \
             intersection as None, never an inverted box"
        );
        assert_eq!(
            outside.data(),
            &before_out[..],
            "wholly out-of-window insertion must leave the grid untouched"
        );
    }

    #[test]
    fn test_dirty_box_reobservation_returns_same_box_not_none() {
        let mut grid = mem_grid();
        let sensor = [10.1_f32, 10.1, 5.1];
        let cloud = [12.1_f32, 10.1, 5.1, 10.1, 12.1, 5.1, 10.1, 10.1, 6.1];

        let first = grid
            .insert_cloud(&cloud, &sensor)
            .expect("first insertion must yield a box");
        let after_first: Vec<u8> = grid.data().to_vec();

        let second = grid
            .insert_cloud(&cloud, &sensor)
            .expect("re-observation must still yield a box");
        assert_eq!(
            grid.data(),
            &after_first[..],
            "precondition: the second insertion must be a provable grid \
             no-op (identical cloud, identical marks)"
        );
        assert_eq!(
            second, first,
            "re-observation must return the SAME box element-wise — \
             coverage semantics, not a diff"
        );
    }

    #[test]
    fn test_dirty_box_unaffected_by_recenter_fill_history() {
        let mut grid_a = mem_grid();
        grid_a.set_origin(2.0, 0.0, 0.0);

        let mut grid_b = mem_grid();
        grid_b.insert_cloud(&[7.1, 10.1, 5.1], &[5.1, 10.1, 5.1]);
        scroll_away_and_back_x(&mut grid_b);
        grid_b.recenter(12.0, 10.0, 5.0);

        assert_eq!(
            grid_a.origin_voxel(),
            grid_b.origin_voxel(),
            "precondition: both grids must sit at the same window W"
        );
        assert_eq!(grid_a.origin_voxel(), [10, 0, 0]);
        assert!(
            grid_b.data().iter().any(|&v| v != UNKNOWN),
            "precondition: B's window must hold fill-restored content \
             (otherwise the history exercised nothing)"
        );

        let sensor = [12.1_f32, 10.1, 5.1];
        let cloud = [14.1_f32, 10.1, 5.1, 12.1, 12.1, 5.1];
        let box_a = grid_a.insert_cloud(&cloud, &sensor);
        let box_b = grid_b.insert_cloud(&cloud, &sensor);

        assert!(box_a.is_some(), "fixture must trace");
        assert_eq!(
            box_a, box_b,
            "identical (cloud, origin, window) must yield identical boxes \
             — a recenter-history dependence means a pending-dirty \
             accumulator or a window-local box leaked in"
        );
    }

    #[test]
    fn test_get_voxel_world_matches_get_voxel_across_recenter_chain() {
        let mut grid = mem_grid();
        grid.set_voxel(50, 50, 25, OCCUPIED);
        grid.set_voxel(50, 50, 7, FREE);

        const CHAIN: [i32; 21] = [
            -5, 3, 13, -5, 7, -3, -7, -5, -3, 5, -5, 13, -3, -7, -9, 9, 9, 7, -7, 5, -7,
        ];
        let mut k_cum: i32 = 0;
        for step in CHAIN {
            k_cum += step;
            let cz = 5.0_f32 + (k_cum as f32) * 0.2_f32;
            grid.recenter(10.0, 10.0, cz);
        }
        assert_eq!(k_cum, 5, "chain net shift drifted from the documented K");

        let ov = grid.origin_voxel();
        assert_eq!(ov, [0, 0, 5], "net +5 z shift must move origin_voxel");
        for (i, j, k) in [
            (0_i32, 0_i32, 0_i32),
            (99, 99, 49),
            (50, 50, 25),
            (50, 50, 20),
            (50, 50, 2),
        ] {
            assert_eq!(
                grid.get_voxel_world([ov[0] + i, ov[1] + j, ov[2] + k]),
                Some(grid.get_voxel(i as usize, j as usize, k as usize)),
                "gv/window round-trip diverged at window ({i},{j},{k})"
            );
        }

        assert_eq!(
            grid.get_voxel_world([50, 50, 25]),
            Some(OCCUPIED),
            "in-window-throughout voxel lost its state under its GVox"
        );
        assert_eq!(
            grid.get_voxel_world([50, 50, 7]),
            Some(FREE),
            "departed-and-returned voxel lost its state under its GVox"
        );
    }

    #[test]
    fn test_get_voxel_world_none_outside_window_not_unknown() {
        let mut grid = VoxelGrid::new(100, 100, 50, 0.2);
        grid.set_origin(-10.0, -10.0, -5.0);
        let ov = grid.origin_voxel();
        assert_eq!(ov, [-50, -50, -25]);

        grid.set_voxel(0, 0, 0, FREE);
        grid.set_voxel(99, 99, 49, OCCUPIED);
        assert_eq!(grid.get_voxel_world(ov), Some(FREE));
        assert_eq!(
            grid.get_voxel_world([ov[0] + 99, ov[1] + 99, ov[2] + 49]),
            Some(OCCUPIED)
        );
        let mid = [ov[0] + 50, ov[1] + 50, ov[2] + 25];
        assert_eq!(grid.get_voxel_world(mid), Some(UNKNOWN));

        for probe in [
            [ov[0] - 1, mid[1], mid[2]],
            [ov[0] + 100, mid[1], mid[2]],
            [mid[0], ov[1] - 1, mid[2]],
            [mid[0], ov[1] + 100, mid[2]],
            [mid[0], mid[1], ov[2] - 1],
            [mid[0], mid[1], ov[2] + 50],
        ] {
            assert_eq!(
                grid.get_voxel_world(probe),
                None,
                "one-past-face gv {probe:?} must answer None — reusing \
                 get_voxel's OOB-returns-UNKNOWN here would mint evidence"
            );
        }
    }

    #[test]
    fn test_get_voxel_world_scrolled_in_state_not_phantom_unknown() {
        let mut grid = mem_grid();
        grid.set_voxel(25, 50, 25, FREE);
        grid.set_voxel(26, 50, 25, FREE);
        grid.set_voxel(27, 50, 25, FREE);

        scroll_away_and_back_x(&mut grid);

        for gv in [[25, 50, 25], [26, 50, 25], [27, 50, 25]] {
            assert_eq!(
                grid.get_voxel_world(gv),
                Some(FREE),
                "remembered cell {gv:?} reads phantom UNKNOWN after \
                 scroll-back — the EX3b fill regressed under the accessor"
            );
        }
        assert_eq!(grid.get_voxel_world([70, 70, 40]), Some(UNKNOWN));

        grid.recenter(22.0, 10.0, 5.0);
        let (ix, iy, iz) = grid.world_to_grid(30.1, 10.1, 5.1).unwrap();
        grid.set_voxel(ix, iy, iz, FREE);
        grid.recenter(10.0, 10.0, 5.0);
        assert_eq!(
            grid.world_memory().unwrap().load([150, 50, 25]),
            FREE,
            "precondition: memory must hold the far cell"
        );
        assert_eq!(
            grid.get_voxel_world([150, 50, 25]),
            None,
            "out-of-window remembered cell must answer None — the \
             accessor consulted WorldMemory (G4/G5 violation)"
        );
    }

    #[test]
    fn test_supercover_blocks_corner_tunnel_bresenham_passes() {
        let mut grid = VoxelGrid::new(20, 20, 4, 0.2);
        // The diagonal path never enters a wall cell; it crosses the wall only at a cell corner.
        for i in 6..=15 {
            grid.set_voxel(i, 21 - i, 0, OCCUPIED);
        }
        let a = [5.5 * 0.2, 5.5 * 0.2, 0.1];
        let b = [16.5 * 0.2, 16.5 * 0.2, 0.1];
        assert!(
            grid.line_of_sight(a, b),
            "graph-edge Bresenham must still thread the corner gap — its \
             corner-cuttable semantics are deliberately unchanged at EX9"
        );
        assert!(
            !grid.supercover_line_of_sight(a, b),
            "supercover must visit the orthogonal cells at the corner \
             crossing and report blocked (the part_v_n class)"
        );
    }

    #[test]
    fn test_supercover_unknown_transparent_start_cell_excluded() {
        let mut grid = VoxelGrid::new(20, 20, 4, 0.2);
        for ix in 5..=10 {
            grid.set_voxel(ix, 5, 1, FREE);
        }
        assert!(
            grid.supercover_line_of_sight([1.1, 1.1, 0.3], [2.9, 1.1, 0.3]),
            "a segment crossing only FREE and UNKNOWN cells must be clear"
        );
        grid.set_voxel(5, 10, 1, OCCUPIED);
        assert!(
            grid.supercover_line_of_sight([1.1, 2.1, 0.3], [1.9, 2.1, 0.3]),
            "the cell containing the start point must never be tested \
             (one-cell start exclusion)"
        );
        grid.set_voxel(6, 10, 1, OCCUPIED);
        assert!(
            !grid.supercover_line_of_sight([1.1, 2.1, 0.3], [1.9, 2.1, 0.3]),
            "OCCUPIED beyond the start cell must block"
        );
        assert!(
            grid.supercover_line_of_sight([3.5, 1.1, 0.3], [6.0, 1.1, 0.3]),
            "out-of-window cells are no evidence, never blockers"
        );
        assert!(!grid.supercover_line_of_sight([f32::NAN, 1.1, 0.3], [1.9, 2.1, 0.3]));
        assert!(!grid.supercover_line_of_sight([1.1, 2.1, 0.3], [f32::INFINITY, 1.1, 0.3]));
    }

    /// Tiny deterministic LCG for fixture jitter (no rand dependency).
    struct Lcg(u64);
    impl Lcg {
        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        /// Uniform in [-half, +half].
        fn jitter(&mut self, half: f32) -> f32 {
            (self.next_u32() as f32 / u32::MAX as f32) * 2.0 * half - half
        }
    }

    /// Rays from `sensor` at 10-20 deg to a wall face 1.3 m away, +-5 cm range noise, shuffled.
    fn grazing_frame(
        rng: &mut Lcg,
        sensor: [f32; 3],
        row_z: &[f32],
        n_angles: usize,
    ) -> Vec<[f32; 3]> {
        grazing_frame_deg(rng, sensor, row_z, 10.0, 20.0, n_angles)
    }

    fn grazing_frame_deg(
        rng: &mut Lcg,
        sensor: [f32; 3],
        row_z: &[f32],
        lo_deg: f32,
        hi_deg: f32,
        n_angles: usize,
    ) -> Vec<[f32; 3]> {
        let mut rays: Vec<[f32; 3]> = Vec::with_capacity(n_angles * row_z.len());
        for &z in row_z {
            for k in 0..n_angles {
                let theta =
                    (lo_deg + (hi_deg - lo_deg) * k as f32 / (n_angles - 1) as f32).to_radians();
                let t = 1.3 / theta.sin() + rng.jitter(0.05);
                rays.push([sensor[0] + t * theta.sin(), sensor[1] - t * theta.cos(), z]);
            }
        }
        for i in (1..rays.len()).rev() {
            let j = (rng.next_u32() as usize) % (i + 1);
            rays.swap(i, j);
        }
        rays
    }

    #[test]
    fn test_grazing_ray_inside_wall_column_does_not_erase_evidenced_face() {
        let mut grid = VoxelGrid::new(100, 100, 50, 0.2);
        const WALL_IX: usize = 40;
        let x_face = WALL_IX as f32 * 0.2 + 0.03;
        let sensor = [x_face - 1.3, 16.0_f32, 5.1];
        let row_z = [4.7_f32, 5.1, 5.5];
        const N_ANGLES: usize = 240;
        let mut rng = Lcg(0xC0FF_EE00_5EED);

        // Two cells in from each end, so every face cell checked gets many endpoints per frame.
        let y_far = sensor[1] - 1.3 / 10.0_f32.to_radians().tan();
        let y_near = sensor[1] - 1.3 / 20.0_f32.to_radians().tan();
        let iy_lo = (y_far / 0.2).floor() as usize + 2;
        let iy_hi = (y_near / 0.2).floor() as usize - 2;
        assert!(iy_hi > iy_lo + 10, "fixture: stretch too short");
        let n_face = 3 * (iy_hi - iy_lo + 1);

        let mut min_evidence_seen = u8::MAX;
        for frame in 0..12 {
            let rays = grazing_frame(&mut rng, sensor, &row_z, N_ANGLES);
            for r in &rays {
                assert!(
                    (8.0..8.2).contains(&r[0]),
                    "fixture: endpoint left the column"
                );
            }
            let cloud: Vec<f32> = rays.iter().flatten().copied().collect();
            assert!(grid.insert_cloud(&cloud, &sensor).is_some());

            let mut free_in_face = 0;
            let mut occ_in_face = 0;
            for &z in &row_z {
                let iz = (z / 0.2).floor() as usize;
                for iy in iy_lo..=iy_hi {
                    match grid.get_voxel(WALL_IX, iy, iz) {
                        FREE => free_in_face += 1,
                        OCCUPIED => occ_in_face += 1,
                        _ => {}
                    }
                    min_evidence_seen = min_evidence_seen.min(grid.evidence(WALL_IX, iy, iz));
                    for ix in WALL_IX + 1..WALL_IX + 6 {
                        assert_eq!(
                            grid.get_voxel(ix, iy, iz),
                            UNKNOWN,
                            "cell beyond the wall column was written"
                        );
                    }
                }
            }
            assert_eq!(
                free_in_face, 0,
                "frame {frame}: grazing pass-throughs erased {free_in_face} evidenced \
                 face cells (the run-2 part_v_n class: latest-wins inside the wall column)"
            );
            assert_eq!(occ_in_face, n_face, "frame {frame}: face incomplete");
        }
        assert!(
            min_evidence_seen >= EVIDENCE_SOLID,
            "face dropped to weak ({min_evidence_seen}) — the shadow-mode credit is not \
             keeping the intercepted hits"
        );
    }

    #[test]
    fn test_grazing_surface_growth_seam_bounded_by_entry_offset_per_band_edge() {
        let mut grid = VoxelGrid::new(100, 100, 50, 0.2);
        const WALL_IX: usize = 40;
        let x_face = WALL_IX as f32 * 0.2 + 0.03;
        let sensor = [x_face - 1.3, 16.0_f32, 5.1];
        let row_z = [4.7_f32, 5.1, 5.5];
        let mut rng = Lcg(0xC0FF_EE00_5EED);
        let lo_deg = |frame: usize| -> f32 {
            match frame {
                0 => 15.0,
                1..=4 => 12.0,
                _ => 10.0,
            }
        };
        let iy_of = |deg: f32| ((sensor[1] - 1.3 / deg.to_radians().tan()) / 0.2).floor() as usize;
        let iy_hi = iy_of(20.0) - 2;
        let iy_lo_final = iy_of(10.0) + 2;
        // Band-edge events: (first frame of the wider window, edge row).
        let edges = [(1_usize, iy_of(15.0)), (5_usize, iy_of(12.0))];
        for (_, edge) in edges {
            assert!(
                edge > iy_lo_final + 1 && edge < iy_hi - 1,
                "fixture: band edge {edge} not strictly inside the stretch {iy_lo_final}..={iy_hi}"
            );
        }
        // Per band edge, Bresenham enters the wall column ~dy/(2 dx) cells before the endpoint.
        let (sensor_ix, sensor_iy, _) =
            grid.world_to_grid(sensor[0], sensor[1], sensor[2]).unwrap();
        let dx = (WALL_IX - sensor_ix) as f32;
        let entry_offset = |edge: usize| ((sensor_iy - edge) as f32 / (2.0 * dx)).ceil() as usize;
        let events_by = |frame: usize| edges.iter().filter(|(f, _)| frame >= *f).count();
        let seam_bound_by = |frame: usize| -> usize {
            edges
                .iter()
                .filter(|(f, _)| frame >= *f)
                .map(|(_, e)| entry_offset(*e))
                .sum()
        };

        let mut prev_holes: Option<Vec<(usize, usize)>> = None;
        let mut holes_after_event1: Vec<(usize, usize)> = Vec::new();
        for frame in 0..13 {
            let lo = lo_deg(frame);
            let rays = grazing_frame_deg(&mut rng, sensor, &row_z, lo, 20.0, 240);
            let cloud: Vec<f32> = rays.iter().flatten().copied().collect();
            assert!(grid.insert_cloud(&cloud, &sensor).is_some());

            let iy_lo = iy_of(lo) + 2;
            let events = events_by(frame);
            let mut holes: Vec<(usize, usize)> = Vec::new();
            for &z in &row_z {
                let iz = (z / 0.2).floor() as usize;
                let mut holes_in_row = 0;
                for iy in iy_lo..=iy_hi {
                    match grid.get_voxel(WALL_IX, iy, iz) {
                        OCCUPIED => {}
                        FREE => {
                            holes.push((iy, iz));
                            holes_in_row += 1;
                        }
                        other => panic!(
                            "frame {frame}: seen face cell ({WALL_IX},{iy},{iz}) reads {other}"
                        ),
                    }
                    for ix in WALL_IX + 1..WALL_IX + 6 {
                        assert_eq!(
                            grid.get_voxel(ix, iy, iz),
                            UNKNOWN,
                            "frame {frame}: cell beyond the wall column was written"
                        );
                    }
                }
                let bound = seam_bound_by(frame);
                assert!(
                    holes_in_row <= bound,
                    "frame {frame}, row iz {iz}: {holes_in_row} FREE cells in the seen \
                     stretch exceed the seam bound {bound} ({events} band-edge events, \
                     entry offsets {:?}): {holes:?}",
                    edges.map(|(_, e)| entry_offset(e))
                );
            }
            for &(iy, iz) in &holes {
                let beside_evidenced = [iy - 1, iy + 1].iter().any(|&n| {
                    grid.get_voxel(WALL_IX, n, iz) == OCCUPIED
                        && grid.evidence(WALL_IX, n, iz) >= EVIDENCE_SOLID
                });
                assert!(
                    beside_evidenced,
                    "frame {frame}: FREE cell ({iy},{iz}) has no evidenced neighbour along \
                     the row — not the band-edge seam but a new erasure class"
                );
            }
            if let Some(prev) = &prev_holes {
                if events == events_by(frame - 1) {
                    assert_eq!(
                        &holes, prev,
                        "frame {frame}: the seam set changed without a band-edge event (flicker)"
                    );
                } else {
                    for h in prev {
                        assert!(
                            holes.contains(h),
                            "frame {frame}: seam {h:?} healed from the same vantage"
                        );
                    }
                }
            }
            if frame == 1 {
                holes_after_event1 = holes.clone();
            }
            prev_holes = Some(holes);
        }
        assert!(
            !holes_after_event1.is_empty(),
            "the fixture no longer exercises the band-edge seam — if the stop rule was \
             redesigned, retire this pin deliberately (see the constants block)"
        );
    }

    #[test]
    fn test_cells_shielded_by_a_nearer_evidenced_cell_survive() {
        let mut grid = VoxelGrid::new(100, 100, 50, 0.2);
        grid.set_origin(-10.0, -10.0, -5.0);
        let sensor = [-3.0_f32, 0.1, 0.1];
        let floor_z = sensor[2] - 2.0;
        let mut cloud = Vec::new();
        let mut d = 1.0_f32;
        while d <= 12.0 {
            cloud.extend_from_slice(&[sensor[0] + d, sensor[1], floor_z]);
            d += 0.02;
        }
        let endpoint_cells: std::collections::BTreeSet<(usize, usize, usize)> = cloud
            .chunks_exact(3)
            .map(|p| grid.world_to_grid(p[0], p[1], p[2]).unwrap())
            .collect();
        assert!(
            endpoint_cells.len() > 50,
            "fixture: {} cells",
            endpoint_cells.len()
        );
        assert!(endpoint_cells.iter().all(|c| c.2 == 15));

        for frame in 0..12 {
            assert!(grid.insert_cloud(&cloud, &sensor).is_some());
            let dead: Vec<_> = endpoint_cells
                .iter()
                .filter(|&&(ix, iy, iz)| grid.get_voxel(ix, iy, iz) != OCCUPIED)
                .collect();
            assert!(
                dead.is_empty(),
                "frame {frame}: {} floor cells shielded by nearer evidenced cells read \
                 non-OCCUPIED (first: {:?}) — the shadow-mode credit regressed",
                dead.len(),
                dead.first()
            );
        }
        for ix in 35..100 {
            for iz in 0..15 {
                assert_eq!(grid.get_voxel(ix, 50, iz), UNKNOWN);
            }
        }
    }

    #[test]
    fn test_insert_cloud_is_ray_order_independent() {
        const WALL_IX: usize = 40;
        let x_face = WALL_IX as f32 * 0.2 + 0.03;
        let sensor = [x_face - 1.3, 16.0_f32, 5.1];
        let row_z = [4.7_f32, 5.1, 5.5];
        let build = || {
            let mut g = VoxelGrid::new(100, 100, 50, 0.2);
            let mut rng = Lcg(7);
            for _ in 0..2 {
                let rays = grazing_frame(&mut rng, sensor, &row_z, 120);
                let cloud: Vec<f32> = rays.iter().flatten().copied().collect();
                g.insert_cloud(&cloud, &sensor);
            }
            g.insert_cloud(&[7.5, 12.1, 5.1, 7.7, 11.1, 4.7], &sensor);
            g.insert_cloud(&[6.9, 15.9, 5.1], &[6.9, 15.9, 5.9]);
            g.insert_cloud(&[6.9, 15.9, 5.1], &[6.9, 15.9, 5.9]);
            g
        };
        let mut a = build();
        let mut b = build();
        assert_eq!(a.data(), b.data(), "twin fixtures diverged");

        let mut rng = Lcg(99);
        let mut rays = grazing_frame(&mut rng, sensor, &row_z, 240);
        rays.push([sensor[0] - 1.5, sensor[1] + 2.0, 5.1]);
        rays.push([sensor[0] - 2.0, sensor[1] + 2.5, 4.9]);
        rays.push([7.5, 12.1, 5.1]);
        let forward: Vec<f32> = rays.iter().flatten().copied().collect();
        let reversed: Vec<f32> = rays.iter().rev().flatten().copied().collect();
        let box_a = a.insert_cloud(&forward, &sensor);
        let box_b = b.insert_cloud(&reversed, &sensor);

        assert_eq!(box_a, box_b, "dirty box must not depend on ray order");
        assert_eq!(
            a.data(),
            b.data(),
            "voxel state depends on ray order — a single-pass shortcut leaked in"
        );
        let (dx, dy, dz) = a.dims();
        for iz in 0..dz {
            for iy in 0..dy {
                for ix in 0..dx {
                    assert_eq!(
                        a.evidence(ix, iy, iz),
                        b.evidence(ix, iy, iz),
                        "evidence depends on ray order at ({ix},{iy},{iz})"
                    );
                }
            }
        }
        let fresh = build();
        assert_ne!(a.data(), fresh.data(), "fixture frame must change the grid");
    }

    #[test]
    fn test_weak_endpoint_decays_after_two_misses() {
        let mut grid = VoxelGrid::new(20, 20, 5, 0.2);
        let sensor = [0.5_f32, 1.1, 0.5];
        let a = grid.world_to_grid(1.7, 1.1, 0.5).unwrap();
        let b = grid.world_to_grid(2.9, 1.1, 0.5).unwrap();

        grid.insert_cloud(&[1.7, 1.1, 0.5], &sensor);
        assert_eq!(grid.get_voxel(a.0, a.1, a.2), OCCUPIED);

        grid.insert_cloud(&[2.9, 1.1, 0.5], &sensor);
        assert_eq!(
            grid.get_voxel(a.0, a.1, a.2),
            OCCUPIED,
            "a weak cell must survive its first miss"
        );
        assert_eq!(
            grid.get_voxel(b.0, b.1, b.2),
            OCCUPIED,
            "a weak cell must be transparent: the ray's own endpoint is planted"
        );

        grid.insert_cloud(&[2.9, 1.1, 0.5], &sensor);
        assert_eq!(
            grid.get_voxel(a.0, a.1, a.2),
            FREE,
            "a weak cell must decay to FREE on its second miss"
        );
        assert_eq!(grid.evidence(a.0, a.1, a.2), 0);
    }

    #[test]
    fn test_per_cloud_miss_dedupe() {
        let mut grid = VoxelGrid::new(20, 20, 5, 0.2);
        let sensor = [0.5_f32, 1.1, 0.5];
        let a = grid.world_to_grid(1.7, 1.1, 0.5).unwrap();
        grid.insert_cloud(&[1.7, 1.1, 0.5], &sensor);
        let five_through: Vec<f32> = [2.9_f32, 3.1, 3.3, 3.5, 3.7]
            .iter()
            .flat_map(|&x| [x, 1.1, 0.5])
            .collect();
        grid.insert_cloud(&five_through, &sensor);
        assert_eq!(
            grid.get_voxel(a.0, a.1, a.2),
            OCCUPIED,
            "five pass-throughs in one cloud must cost one miss, not five"
        );
        assert_eq!(grid.evidence(a.0, a.1, a.2), EVIDENCE_HIT - EVIDENCE_MISS);
        grid.insert_cloud(&[2.9, 1.1, 0.5], &sensor);
        assert_eq!(grid.get_voxel(a.0, a.1, a.2), FREE);

        let mut grid = VoxelGrid::new(20, 20, 5, 0.2);
        let w = grid.world_to_grid(1.7, 1.1, 0.5).unwrap();
        let w_idx = grid.index(w.0, w.1, w.2);
        grid.insert_cloud(&[1.7, 1.1, 0.5], &sensor);
        grid.insert_cloud(&[2.9, 1.1, 0.5], &sensor);
        assert_eq!(grid.get_voxel(w.0, w.1, w.2), OCCUPIED);
        assert_eq!(grid.epoch, 2, "fixture: the miss is epoch 2");
        assert_eq!(grid.miss_epoch[w_idx], 2, "fixture: W is marked at epoch 2");
        for _ in 0..(u8::MAX as usize - 1) {
            grid.insert_cloud(&[2.9, 3.1, 0.5], &[0.5, 3.1, 0.5]);
        }
        assert_eq!(grid.epoch, 1, "fixture: the counter must have wrapped to 1");
        assert_eq!(
            grid.miss_epoch[w_idx], 0,
            "the wrap must clear W's stale epoch mark"
        );
        assert_eq!(
            grid.get_voxel(w.0, w.1, w.2),
            OCCUPIED,
            "untouched cell must not decay"
        );
        grid.insert_cloud(&[2.9, 1.1, 0.5], &sensor);
        assert_eq!(
            grid.epoch, 2,
            "fixture: the second miss must land on the reused epoch value"
        );
        assert_eq!(
            grid.get_voxel(w.0, w.1, w.2),
            FREE,
            "the second miss was suppressed by a stale epoch mark across the wrap"
        );
    }

    #[test]
    fn test_capped_cell_decays_within_eight_misses() {
        let mut grid = VoxelGrid::new(20, 20, 5, 0.2);
        let sensor = [0.5_f32, 1.1, 0.5];
        let a = grid.world_to_grid(1.7, 1.1, 0.5).unwrap();
        let hundred: Vec<f32> = (0..100).flat_map(|_| [1.7_f32, 1.1, 0.5]).collect();
        grid.insert_cloud(&hundred, &sensor);
        assert_eq!(grid.get_voxel(a.0, a.1, a.2), OCCUPIED);
        assert_eq!(
            grid.evidence(a.0, a.1, a.2),
            EVIDENCE_MAX,
            "100 same-cloud hits must saturate at the cap"
        );

        let budget = (EVIDENCE_MAX / EVIDENCE_MISS) as usize;
        assert_eq!(budget, 8, "constants: the phantom decay budget is 8 misses");
        for miss in 1..budget {
            grid.insert_cloud(&[2.9, 1.1, 0.5], &sensor);
            assert_eq!(
                grid.get_voxel(a.0, a.1, a.2),
                OCCUPIED,
                "a capped cell must survive miss {miss} of {budget}"
            );
        }
        grid.insert_cloud(&[2.9, 1.1, 0.5], &sensor);
        assert_eq!(
            grid.get_voxel(a.0, a.1, a.2),
            FREE,
            "a capped cell must be FREE after {budget} misses (the phantom bound)"
        );
        assert_eq!(grid.evidence(a.0, a.1, a.2), 0);
    }

    #[test]
    fn test_stop_rule_keys_on_evidence_at_cloud_start() {
        let mut grid = VoxelGrid::new(20, 20, 5, 0.2);
        let sensor = [0.5_f32, 1.1, 0.5];
        let a = grid.world_to_grid(1.7, 1.1, 0.5).unwrap();
        let b = grid.world_to_grid(2.9, 1.1, 0.5).unwrap();
        grid.insert_cloud(&[1.7, 1.1, 0.5], &sensor);
        grid.insert_cloud(&[1.7, 1.1, 0.5], &sensor);
        grid.insert_cloud(&[2.9, 1.1, 0.5], &sensor);
        assert_eq!(grid.evidence(a.0, a.1, a.2), EVIDENCE_SOLID);
        assert_eq!(
            grid.get_voxel(b.0, b.1, b.2),
            UNKNOWN,
            "stopped: B not planted"
        );

        grid.insert_cloud(&[2.9, 1.1, 0.5, 2.9, 1.1, 0.5], &sensor);
        assert_eq!(grid.get_voxel(a.0, a.1, a.2), OCCUPIED);
        assert_eq!(
            grid.get_voxel(b.0, b.1, b.2),
            UNKNOWN,
            "the second ray of the frame passed a cell that was SOLID at cloud start"
        );
        assert_eq!(grid.evidence(a.0, a.1, a.2), EVIDENCE_SOLID - EVIDENCE_MISS);
    }

    #[test]
    fn test_stop_rule_exempts_first_two_cells() {
        let mut grid = VoxelGrid::new(100, 100, 50, 0.2);
        let row = |ix: usize| [ix as f32 * 0.2 + 0.1, 5.1_f32, 5.1];
        let above = [2.1_f32, 5.1, 5.9];
        let plant = |g: &mut VoxelGrid, ix: usize| {
            let p = row(ix);
            g.insert_cloud(&p, &above);
            g.insert_cloud(&p, &above);
        };
        plant(&mut grid, 10);
        plant(&mut grid, 11);
        assert!(grid.evidence(10, 25, 25) >= EVIDENCE_SOLID);
        assert!(grid.evidence(11, 25, 25) >= EVIDENCE_SOLID);

        let sensor = row(10);
        grid.insert_cloud(&row(20), &sensor);
        assert_eq!(
            grid.get_voxel(20, 25, 25),
            OCCUPIED,
            "an evidenced sensor cell / second cell must not stop the ray"
        );
        for ix in 12..20 {
            assert_eq!(grid.get_voxel(ix, 25, 25), FREE);
        }
        assert_eq!(grid.get_voxel(10, 25, 25), OCCUPIED);
        assert_eq!(grid.get_voxel(11, 25, 25), OCCUPIED);
        assert_eq!(grid.evidence(10, 25, 25), 2 * EVIDENCE_HIT - EVIDENCE_MISS);
        assert_eq!(grid.evidence(11, 25, 25), 2 * EVIDENCE_HIT - EVIDENCE_MISS);

        plant(&mut grid, 12);
        grid.insert_cloud(&row(21), &sensor);
        assert_eq!(grid.get_voxel(12, 25, 25), OCCUPIED);
        assert_eq!(
            grid.get_voxel(21, 25, 25),
            UNKNOWN,
            "the third ray cell must stop the ray when evidenced"
        );
        assert_eq!(
            grid.get_voxel(20, 25, 25),
            OCCUPIED,
            "cells beyond the stop are untouched"
        );
        for ix in 13..20 {
            assert_eq!(grid.get_voxel(ix, 25, 25), FREE);
        }
    }

    #[test]
    fn test_recenter_fill_restores_occupied_as_evidenced() {
        let mut grid = mem_grid();
        let sensor = [5.1_f32, 10.1, 5.1];
        let e_world = [7.1_f32, 10.1, 5.1];
        let beyond = [7.3_f32, 10.1, 5.1];
        grid.insert_cloud(&e_world, &sensor);
        let e = grid.world_to_grid(7.1, 10.1, 5.1).unwrap();
        let b = grid.world_to_grid(7.3, 10.1, 5.1).unwrap();
        assert_eq!(
            grid.evidence(e.0, e.1, e.2),
            EVIDENCE_HIT,
            "precondition: weak"
        );

        scroll_away_and_back_x(&mut grid);
        assert_eq!(state_at(&grid, e_world), OCCUPIED, "restore regressed");
        assert_eq!(
            grid.evidence(e.0, e.1, e.2),
            EVIDENCE_SOLID,
            "remembered OCCUPIED must restore at exactly EVIDENCE_SOLID"
        );
        assert_eq!(
            grid.evidence(25, 50, 25),
            0,
            "a restored FREE cell must carry no evidence"
        );
        grid.insert_cloud(&beyond, &sensor);
        assert_eq!(state_at(&grid, e_world), OCCUPIED);
        assert_eq!(
            grid.get_voxel(b.0, b.1, b.2),
            UNKNOWN,
            "planted beyond a remembered wall"
        );
        grid.insert_cloud(&beyond, &sensor);
        assert_eq!(state_at(&grid, e_world), OCCUPIED);
        assert_eq!(grid.get_voxel(b.0, b.1, b.2), OCCUPIED);
        grid.insert_cloud(&beyond, &sensor);
        assert_eq!(state_at(&grid, e_world), FREE);

        let mut grid = mem_grid();
        for _ in 0..4 {
            grid.insert_cloud(&e_world, &sensor);
        }
        let e = grid.world_to_grid(7.1, 10.1, 5.1).unwrap();
        assert_eq!(
            grid.evidence(e.0, e.1, e.2),
            EVIDENCE_MAX,
            "precondition: capped"
        );
        grid.recenter(12.0, 10.0, 5.0); // +10 voxels x: the cell stays in-window
        let e = grid.world_to_grid(7.1, 10.1, 5.1).unwrap();
        let b = grid.world_to_grid(7.3, 10.1, 5.1).unwrap();
        assert_eq!(e, (25, 50, 25), "fixture: cell index after the shift");
        for miss in 1..=5 {
            grid.insert_cloud(&beyond, &sensor);
            assert_eq!(
                state_at(&grid, e_world),
                OCCUPIED,
                "cap-8 wall erased after {miss} misses: the overlap copy \
                 lost evidence"
            );
            assert_eq!(
                grid.get_voxel(b.0, b.1, b.2),
                UNKNOWN,
                "miss {miss} was not stopped"
            );
        }
        assert_eq!(
            grid.evidence(e.0, e.1, e.2),
            EVIDENCE_MAX - 5 * EVIDENCE_MISS
        );
    }

    // Timing bench, ignored by default: run with --release -- --ignored.

    /// 320x240 depth cloud of a box room from `sensor`, looking +x.
    fn decimated_room_cloud(sensor: [f32; 3]) -> Vec<f32> {
        const COLS: usize = 320;
        const ROWS: usize = 240;
        let hfov = 73.0_f32.to_radians();
        let vfov = 58.0_f32.to_radians();
        let fx = (COLS as f32 / 2.0) / (hfov / 2.0).tan();
        let fy = (ROWS as f32 / 2.0) / (vfov / 2.0).tan();
        let mut cloud = Vec::with_capacity(COLS * ROWS * 3);
        for r in 0..ROWS {
            for c in 0..COLS {
                // Camera ray in world axes: forward +x, left +y, up +z.
                let dx = 1.0_f32;
                let dy = -((c as f32 + 0.5) - COLS as f32 / 2.0) / fx;
                let dz = -((r as f32 + 0.5) - ROWS as f32 / 2.0) / fy;
                let mut t = 19.0_f32;
                t = t.min(6.0);
                if dz < 0.0 {
                    t = t.min(-2.0 / dz);
                } else if dz > 0.0 {
                    t = t.min(3.0 / dz);
                }
                if dy.abs() > 1e-6 {
                    t = t.min(5.0 / dy.abs());
                }
                cloud.push(sensor[0] + t * dx);
                cloud.push(sensor[1] + t * dy);
                cloud.push(sensor[2] + t * dz);
            }
        }
        cloud
    }

    #[test]
    #[ignore]
    fn bench_insert_cloud_decimated_cloud_timing() {
        let mut grid = VoxelGrid::new(100, 100, 50, 0.2);
        grid.set_origin(-10.0, -10.0, -5.0);
        grid.enable_world_memory();
        let sensor = [-3.0_f32, 0.1, 0.1];
        let cloud = decimated_room_cloud(sensor);
        assert_eq!(cloud.len(), 320 * 240 * 3);

        // Same cloud each time: every endpoint is already evidenced, as for a hovering sensor.
        grid.insert_cloud(&cloud, &sensor);
        let mut samples_us: Vec<u128> = Vec::new();
        for _ in 0..40 {
            let t0 = std::time::Instant::now();
            let dirty = grid.insert_cloud(&cloud, &sensor);
            samples_us.push(t0.elapsed().as_micros());
            assert!(dirty.is_some());
        }
        samples_us.sort_unstable();
        let p95 = samples_us[(samples_us.len() * 95) / 100];
        // Release only: debug builds run about 10x slower.
        if !cfg!(debug_assertions) {
            assert!(
                p95 < 50_000,
                "insert_cloud p95 {p95} us exceeds the 50 ms planning-cycle budget"
            );
        }
    }

    fn parity_grid(res: f32) -> VoxelGrid {
        let dims = |m: f32| (m / res).round() as usize;
        let mut grid = VoxelGrid::new(dims(40.0), dims(40.0), dims(10.0), res);
        grid.set_origin(-20.0, -20.0, -5.0);
        grid
    }

    /// Set a cell by world-voxel index, not window index.
    fn set_world_cell(grid: &mut VoxelGrid, gv: [i32; 3], state: u8) {
        let ov = grid.origin_voxel();
        let ix = gv[0] - ov[0];
        let iy = gv[1] - ov[1];
        let iz = gv[2] - ov[2];
        assert!(
            ix >= 0 && iy >= 0 && iz >= 0,
            "fixture cell {gv:?} below the window"
        );
        grid.set_voxel(ix as usize, iy as usize, iz as usize, state);
    }

    const DILATED: CorridorPolicy = CorridorPolicy {
        clearance_cells: 2,
        start_exempt_cells: 2.0,
        target_anchor: true,
        reach: CorridorReach::Window,
    };

    fn clear(grid: &VoxelGrid, a: [f32; 3], b: [f32; 3], p: CorridorPolicy) -> bool {
        grid.corridor_clear(a, b, p)
    }

    #[test]
    fn test_corridor_doorway_15_cells_passes_jamb_adjacent_blocks() {
        let mut grid = parity_grid(0.2);
        for iy in -20..=20 {
            if (0..=14).contains(&iy) {
                continue;
            }
            for iz in 0..16 {
                set_world_cell(&mut grid, [4, iy, iz], OCCUPIED);
            }
        }
        let passing = [
            ([0.1, 1.5, 1.1], [1.9, 1.5, 1.1]),
            ([0.1, 0.7, 0.9], [1.9, 2.3, 1.3]),
            ([0.1, 0.45, 1.1], [1.9, 0.45, 1.1]),
        ];
        for (a, b) in passing {
            assert!(
                clear(&grid, a, b, DILATED),
                "doorway crossing {a:?}->{b:?} over-blocked"
            );
        }
        assert!(!clear(
            &grid,
            passing[2].0,
            passing[2].1,
            CorridorPolicy::dilated(3, 2.0)
        ));
        let (a, b) = ([0.1, 0.3, 1.1], [1.9, 0.3, 1.1]);
        assert!(
            clear(&grid, a, b, CorridorPolicy::UNDILATED),
            "iy=1 must be un-pierced"
        );
        let named = grid.corridor_first_block(a, b, DILATED);
        assert!(named.is_some(), "iy=1 must block at R=2");
        let n = named.unwrap();
        assert_eq!(n[0], 4, "the named cell is a wall cell, {n:?}");
        assert!(n[1] < 0 || n[1] > 14);
        let (a, b) = ([0.1, 0.1, 1.1], [1.9, 0.1, 1.1]);
        assert!(clear(&grid, a, b, CorridorPolicy::UNDILATED));
        assert!(!clear(&grid, a, b, DILATED));
    }

    #[test]
    fn test_corridor_start_hug_wall_pinned_target_anchor_vetoes_self_target_fixed() {
        let mut grid = parity_grid(0.2);
        for ix in [-14, -13] {
            for iy in -37..-27 {
                for iz in 10..18 {
                    set_world_cell(&mut grid, [ix, iy, iz], OCCUPIED);
                }
            }
        }
        let pose = [-3.008_f32, -6.352, 2.867];
        let target = [-2.95_f32, -6.35, 2.87];
        assert!(
            clear(&grid, pose, target, CorridorPolicy::UNDILATED),
            "nothing pierced"
        );
        let radius_free = CorridorPolicy {
            target_anchor: false,
            ..DILATED
        };
        assert!(
            clear(&grid, pose, target, radius_free),
            "the parent-accepts arm: with start-anchored K only, every walk <= K"
        );
        let named = grid.corridor_first_block(pose, target, DILATED);
        assert!(
            named.is_some(),
            "S2 must veto the in-shadow wall-hugging target"
        );
        let n = named.unwrap();
        assert!(
            (n[0] == -14 || n[0] == -13) && (-37..-27).contains(&n[1]) && (10..18).contains(&n[2]),
            "named cell must be a real wall cell, got {n:?}"
        );
        assert_eq!(grid.corridor_first_block(pose, pose, DILATED), None);
        let hop = [-3.01_f32, -6.36, 2.86];
        assert_eq!(grid.corridor_first_block(pose, hop, DILATED), None);
    }

    #[test]
    fn test_corridor_exemption_boundary_at_two_cells_and_k_parameter() {
        let a = [0.1_f32, 0.1, 0.1];
        let b = [1.9_f32, 0.1, 0.1];
        let mut grid = parity_grid(0.2);
        set_world_cell(&mut grid, [0, 1, 0], OCCUPIED);
        assert!(clear(&grid, a, b, DILATED));
        assert!(!clear(&grid, a, b, CorridorPolicy::dilated(2, 0.0)));
        set_world_cell(&mut grid, [0, 1, 0], UNKNOWN);
        set_world_cell(&mut grid, [1, 1, 0], OCCUPIED);
        assert_eq!(grid.corridor_first_block(a, b, DILATED), Some([1, 1, 0]));
        assert!(clear(&grid, a, b, CorridorPolicy::dilated(2, 3.0)));
    }

    #[test]
    fn test_corridor_diagonal_corner_squeeze_blocked() {
        let mut grid = parity_grid(0.5);
        for iy in -6..=6 {
            for iz in 0..9 {
                if [4, iy, iz] != [4, 2, 4] {
                    set_world_cell(&mut grid, [4, iy, iz], OCCUPIED);
                }
            }
        }
        for dy in [0.0_f32, 1e-9, -1e-9] {
            let a = [1.0, 0.0 + dy, 2.25];
            let b = [3.0, 2.0 + dy, 2.25];
            let named = grid.corridor_first_block(a, b, CorridorPolicy::UNDILATED);
            assert!(named.is_some(), "corner squeeze not blocked (dy={dy})");
            assert_eq!(named.unwrap()[0], 4, "named cell must be on the wall plane");
            assert!(!clear(&grid, a, b, DILATED));
        }
        assert!(!clear(
            &grid,
            [1.5, 0.0, 2.25],
            [2.5, 2.0, 2.25],
            CorridorPolicy::UNDILATED
        ));
    }

    #[test]
    fn test_corridor_first_block_tie_rules_and_layered_naming() {
        let mut grid = parity_grid(0.5);
        set_world_cell(&mut grid, [1, 0, 0], OCCUPIED);
        set_world_cell(&mut grid, [-3, 0, 0], OCCUPIED);
        assert_eq!(
            grid.corridor_first_block([2.25, 0.25, 0.25], [-1.75, 0.25, 0.25], DILATED),
            Some([1, 0, 0]),
            "B1: the near wall on a -x walk"
        );
        let mut grid = parity_grid(0.5);
        for order in [[[1, 0, 0], [0, 1, 0]], [[0, 1, 0], [1, 0, 0]]] {
            for c in order {
                set_world_cell(&mut grid, c, OCCUPIED);
            }
            for _ in 0..8 {
                assert_eq!(
                    grid.corridor_first_block([0.25, 0.25, 0.25], [0.75, 0.75, 0.25], DILATED),
                    Some([0, 1, 0]),
                    "B6: corner tie must name the lexicographic min among the tied cells"
                );
            }
        }
        let mut grid = parity_grid(0.5);
        set_world_cell(&mut grid, [0, 0, 5], OCCUPIED);
        set_world_cell(&mut grid, [0, 0, 2], OCCUPIED);
        assert_eq!(
            grid.corridor_first_block([0.25, 0.25, 4.25], [0.25, 0.25, 0.25], DILATED),
            Some([0, 0, 5]),
            "B7: a descent names the upper slab first"
        );
        let mut grid = parity_grid(0.5);
        for iy in -6..=6 {
            for iz in 0..9 {
                if [4, iy, iz] != [4, 2, 4] {
                    set_world_cell(&mut grid, [4, iy, iz], OCCUPIED);
                }
            }
        }
        let (a, b) = ([0.25_f32, 1.25, 2.25], [4.25_f32, 1.25, 2.25]);
        assert!(
            clear(&grid, a, b, CorridorPolicy::UNDILATED),
            "N1: dilation-only geometry"
        );
        assert_eq!(
            grid.corridor_first_block(a, b, DILATED),
            Some([4, 0, 2]),
            "N1: the rim cell — lexicographic min of the first sponsor's shell hits"
        );
    }

    #[test]
    fn test_corridor_run5_contact_chain_dilated_blocked_undilated_clear() {
        let chain: [([f32; 3], [f32; 3], [i32; 3]); 8] = [
            ([-3.008, -6.352, 2.867], [-8.3, -9.7, 2.3], [-37, -42, 10]),
            (
                [-3.332, -6.393, 2.886],
                [-2.95, -11.66, 1.46],
                [-14, -44, 9],
            ),
            (
                [-3.197, -6.347, 2.936],
                [-7.63, -10.28, 1.47],
                [-36, -46, 7],
            ),
            (
                [-6.21, -17.279, 2.445],
                [-12.97, -18.89, 3.27],
                [-55, -95, 13],
            ),
            (
                [-8.186, -17.326, 2.41],
                [-12.06, -19.2, 3.45],
                [-52, -94, 12],
            ),
            (
                [-14.423, -12.608, 2.275],
                [-15.36, -10.37, 2.73],
                [-73, -55, 10],
            ),
            (
                [-13.176, -11.645, 1.189],
                [-15.62, -15.57, 2.7],
                [-81, -76, 11],
            ),
            (
                [-14.903, -16.606, 1.897],
                [-15.86, -15.49, 3.42],
                [-79, -84, 9],
            ),
        ];
        let mut grid = parity_grid(0.2);
        for (i, (a, b, occ)) in chain.iter().enumerate() {
            set_world_cell(&mut grid, *occ, OCCUPIED);
            assert_eq!(
                grid.corridor_first_block(*a, *b, DILATED),
                Some(*occ),
                "contact-chain accept {i}: dilated must veto naming the sponsor"
            );
            assert_eq!(
                grid.corridor_first_block(*a, *b, CorridorPolicy::UNDILATED),
                None,
                "contact-chain accept {i}: the undilated parent accepts (the flown accept)"
            );
            set_world_cell(&mut grid, *occ, UNKNOWN);
        }
        // (start, target, OCC cells, expected first block, core-pierced?)
        type Pair = ([f32; 3], [f32; 3], &'static [[i32; 3]], [i32; 3], bool);
        let pairs: [Pair; 5] = [
            (
                [-10.56, -6.79, -0.62],
                [-8.95, -9.32, 1.0],
                &[
                    [-53, -38, -2],
                    [-53, -38, -1],
                    [-53, -37, -2],
                    [-53, -37, -1],
                    [-53, -36, -3],
                    [-52, -39, -2],
                    [-52, -39, -1],
                    [-52, -38, -2],
                    [-52, -38, -1],
                    [-52, -37, -2],
                    [-52, -37, -1],
                    [-52, -36, -3],
                    [-52, -36, -2],
                    [-51, -39, -1],
                    [-51, -38, -2],
                    [-51, -38, -1],
                    [-51, -37, -2],
                    [-50, -39, -1],
                ],
                [-53, -36, -3],
                true,
            ),
            (
                [-10.58, -6.65, -0.52],
                [-15.92, -3.62, 3.09],
                &[
                    [-65, -28, 5],
                    [-57, -34, -3],
                    [-57, -33, -3],
                    [-56, -31, -2],
                    [-55, -31, -3],
                ],
                [-57, -34, -3],
                false,
            ),
            (
                [-10.61, -6.65, -0.53],
                [-14.81, -3.32, 2.38],
                &[
                    [-57, -33, -3],
                    [-56, -31, -2],
                    [-55, -31, -3],
                    [-55, -30, -2],
                ],
                [-57, -33, -3],
                false,
            ),
            (
                [-10.57, -6.7, -0.51],
                [-14.41, -2.59, 2.67],
                &[[-56, -31, -2], [-55, -31, -3], [-55, -30, -2]],
                [-56, -31, -2],
                false,
            ),
            (
                [-10.62, -6.75, -0.47],
                [-14.65, -3.16, 2.93],
                &[[-56, -31, -2]],
                [-56, -31, -2],
                false,
            ),
        ];
        for (i, (a, b, occ, fbc, pierced)) in pairs.iter().enumerate() {
            for c in occ.iter() {
                set_world_cell(&mut grid, *c, OCCUPIED);
            }
            assert_eq!(
                grid.corridor_first_block(*a, *b, DILATED),
                Some(*fbc),
                "replay pair {i}: dilated must name the pilot's first_blocking_cell"
            );
            let undilated = grid.corridor_first_block(*a, *b, CorridorPolicy::UNDILATED);
            if *pierced {
                assert_eq!(undilated, Some(*fbc), "replay pair {i}: core-pierced");
            } else {
                assert_eq!(undilated, None, "replay pair {i}: the F4 parent read CLEAR");
            }
            for c in occ.iter() {
                set_world_cell(&mut grid, *c, UNKNOWN);
            }
        }
    }

    #[test]
    fn test_corridor_unknown_and_out_of_window_transparent_non_finite_blocked() {
        let mut grid = VoxelGrid::new(20, 20, 4, 0.2); // window [0,4)×[0,4)×[0,0.8) m
        assert!(clear(&grid, [0.3, 1.1, 0.3], [3.7, 2.9, 0.5], DILATED));
        grid.set_voxel(19, 7, 1, OCCUPIED);
        let a = [0.3_f32, 1.1, 0.3];
        let b = [6.0_f32, 1.1, 0.3];
        assert!(clear(&grid, a, b, CorridorPolicy::UNDILATED));
        assert_eq!(grid.corridor_first_block(a, b, DILATED), Some([19, 7, 1]));
        assert!(clear(&grid, [4.5, 1.1, 0.3], [6.0, 1.1, 0.3], DILATED));
        for (a, b) in [
            ([f32::NAN, 1.1, 0.3], [1.9, 2.1, 0.3]),
            ([1.1, 2.1, 0.3], [f32::INFINITY, 1.1, 0.3]),
        ] {
            assert_eq!(
                grid.corridor_first_block(a, b, DILATED),
                Some(CORRIDOR_NON_FINITE_BLOCK)
            );
            assert!(!clear(&grid, a, b, CorridorPolicy::UNDILATED));
        }
        assert!(grid.occupied_within([19, 7, 1], 0, CorridorReach::Window));
        assert!(!grid.occupied_within([18, 7, 1], 0, CorridorReach::Window));
        assert!(grid.occupied_within([17, 5, 3], 2, CorridorReach::Window));
        assert!(!grid.occupied_within([16, 5, 3], 2, CorridorReach::Window));
        assert!(!grid.occupied_within([16, 4, 1], 2, CorridorReach::Window));
        assert!(!grid.occupied_within([0, 0, 0], 2, CorridorReach::Window));
    }

    struct GoldenCase {
        name: String,
        res: f32,
        start: [f32; 3],
        target: [f32; 3],
        occupied: Vec<[i32; 3]>,
        first_block: Vec<Option<[i32; 3]>>,
    }

    /// (R, K) policies, window origin and size in metres, and the cases.
    type Golden = (Vec<(u32, f64)>, [f32; 3], [f32; 3], Vec<GoldenCase>);

    fn load_golden() -> Golden {
        let golden: serde_json::Value =
            serde_json::from_str(include_str!("../testdata/corridor_parity_golden.json"))
                .expect("golden parses");
        let defaults = &golden["defaults"];
        assert_eq!(defaults["clearance_cells"].as_u64(), Some(2));
        assert_eq!(defaults["start_exempt_cells"].as_f64(), Some(2.0));
        // K stays f64 to match the pilot's float exactly.
        let policies: Vec<(u32, f64)> = golden["policies"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (p[0].as_u64().unwrap() as u32, p[1].as_f64().unwrap()))
            .collect();
        assert_eq!(policies[0], (2, 2.0), "policy 0 is the demo default");
        assert_eq!(policies[1], (0, 0.0), "policy 1 is the undilated row");
        let vec3 = |v: &serde_json::Value| -> [f32; 3] {
            let a = v.as_array().unwrap();
            [
                a[0].as_f64().unwrap() as f32,
                a[1].as_f64().unwrap() as f32,
                a[2].as_f64().unwrap() as f32,
            ]
        };
        let cell = |v: &serde_json::Value| -> [i32; 3] {
            let a = v.as_array().unwrap();
            [
                a[0].as_i64().unwrap() as i32,
                a[1].as_i64().unwrap() as i32,
                a[2].as_i64().unwrap() as i32,
            ]
        };
        let origin = vec3(&golden["window"]["origin_m"]);
        let size = vec3(&golden["window"]["size_m"]);
        let cases = golden["cases"]
            .as_array()
            .unwrap()
            .iter()
            .map(|case| GoldenCase {
                name: case["name"].as_str().unwrap().to_string(),
                res: case["resolution"].as_f64().unwrap() as f32,
                start: vec3(&case["start"]),
                target: vec3(&case["target"]),
                occupied: case["occupied"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(cell)
                    .collect(),
                first_block: case["first_block"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| if v.is_null() { None } else { Some(cell(v)) })
                    .collect(),
            })
            .collect();
        (policies, origin, size, cases)
    }

    fn for_each_golden_case(mut check: impl FnMut(&VoxelGrid, &GoldenCase, &[(u32, f64)])) {
        let (policies, origin, size, cases) = load_golden();
        let mut grids: std::collections::HashMap<u32, VoxelGrid> = std::collections::HashMap::new();
        for case in &cases {
            let key = (case.res * 1000.0).round() as u32;
            let grid = grids.entry(key).or_insert_with(|| {
                let dims = |m: f32| (m / case.res).round() as usize;
                let mut g = VoxelGrid::new(dims(size[0]), dims(size[1]), dims(size[2]), case.res);
                g.set_origin(origin[0], origin[1], origin[2]);
                g
            });
            for c in &case.occupied {
                set_world_cell(grid, *c, OCCUPIED);
            }
            check(grid, case, &policies);
            for c in &case.occupied {
                set_world_cell(grid, *c, UNKNOWN);
            }
        }
    }

    #[test]
    fn test_corridor_parity_golden_matches_pilot_cell_for_cell() {
        let mut checked = 0_usize;
        let mut cases = 0_usize;
        let mut lattice = 0_usize;
        let mut mismatches: Vec<String> = Vec::new();
        for_each_golden_case(|grid, case, policies| {
            cases += 1;
            if case.name.starts_with("lattice_") {
                lattice += 1;
            }
            for (i, &(r, k)) in policies.iter().enumerate() {
                let got = grid.corridor_first_block(
                    case.start,
                    case.target,
                    CorridorPolicy::dilated(r, k),
                );
                checked += 1;
                if got != case.first_block[i] {
                    mismatches.push(format!(
                        "{} R={r} K={k}: pilot {:?} vs core {got:?}",
                        case.name, case.first_block[i]
                    ));
                }
            }
        });
        assert!(
            mismatches.is_empty(),
            "{} of {checked} verdicts differ from the pilot:\n{}",
            mismatches.len(),
            mismatches.join("\n")
        );
        assert!(
            cases >= 200,
            "golden must carry the 200-case sweep + edge cases"
        );
        assert_eq!(lattice, 3, "the three lattice-exact arithmetic pins");
        assert!(checked >= 1200);
    }

    #[test]
    fn test_corridor_first_tied_window_stays_anchored_at_t_min() {
        let w = 1e-6 / 7.0;
        let (a, b, c) = ([5, 0, 0], [4, 9, 9], [4, 0, 0]);
        assert_eq!(
            first_tied(
                [(a, 0.25), (b, 0.25 + 0.5 * w), (c, 0.25 + 1.2 * w)].into_iter(),
                w
            ),
            Some(b)
        );
        assert_eq!(first_tied([(a, 0.5), (c, 0.5)].into_iter(), w), Some(c));
        assert_eq!(
            first_tied([(a, 0.5), ([-9, -9, -9], 0.5 + 2.0 * w)].into_iter(), w),
            Some(a)
        );
        assert_eq!(first_tied(std::iter::empty(), w), None);
    }

    #[test]
    fn test_corridor_clear_fast_path_equals_first_block_verdict() {
        let mut compared = 0_usize;
        for_each_golden_case(|grid, case, policies| {
            for &(r, k) in policies {
                for anchor in [true, false] {
                    let policy = CorridorPolicy {
                        target_anchor: anchor,
                        ..CorridorPolicy::dilated(r, k)
                    };
                    assert_eq!(
                        grid.corridor_clear(case.start, case.target, policy),
                        grid.corridor_first_block(case.start, case.target, policy)
                            .is_none(),
                        "{} R={r} K={k} anchor={anchor}",
                        case.name
                    );
                    compared += 1;
                }
            }
        });
        assert!(compared >= 2400);
        let mut grid = parity_grid(0.2);
        let mut lcg = Lcg(0xC0_44_1D_00_u64);
        let u = |l: &mut Lcg| l.next_u32() as f32 / u32::MAX as f32;
        for _ in 0..600 {
            let cell = [
                (u(&mut lcg) * 40.0) as i32 - 20,
                (u(&mut lcg) * 40.0) as i32 - 20,
                (u(&mut lcg) * 20.0) as i32,
            ];
            set_world_cell(&mut grid, cell, OCCUPIED);
        }
        let (mut blocked, mut boxed) = (0_usize, 0_usize);
        for i in 0..4000 {
            let a = [
                u(&mut lcg) * 8.0 - 4.0,
                u(&mut lcg) * 8.0 - 4.0,
                u(&mut lcg) * 3.5 + 0.2,
            ];
            let len = match i % 4 {
                0 => 0.0,
                1 => u(&mut lcg) * 0.5,
                _ => u(&mut lcg) * 6.0,
            };
            let dir = [
                u(&mut lcg) - 0.5,
                u(&mut lcg) - 0.5,
                (u(&mut lcg) - 0.5) * 0.4,
            ];
            let n = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2])
                .sqrt()
                .max(1e-6);
            let b = [
                a[0] + dir[0] / n * len,
                a[1] + dir[1] / n * len,
                a[2] + dir[2] / n * len,
            ];
            let r = [0_u32, 1, 2, 3][i % 4];
            let policy = CorridorPolicy::dilated(r, 2.0);
            let clear_fast = grid.corridor_clear(a, b, policy);
            assert_eq!(
                clear_fast,
                grid.corridor_first_block(a, b, policy).is_none(),
                "random {i}: {a:?}->{b:?} R={r}"
            );
            if !clear_fast {
                blocked += 1;
                let tc = grid.corridor_cell(b);
                if tc != grid.corridor_cell(a)
                    && grid.occupied_within(
                        [tc[0] as i32, tc[1] as i32, tc[2] as i32],
                        r,
                        CorridorReach::Window,
                    )
                {
                    boxed += 1;
                }
            }
        }
        assert!(
            blocked > 400 && boxed > 100,
            "sweep must exercise the fast path: blocked {blocked}, boxed {boxed}"
        );
    }

    #[test]
    fn test_corridor_clear_avoiding_reads_extra_cells_as_occupied() {
        let mut lcg = Lcg(0x5_33_A1_00_u64);
        let u = |l: &mut Lcg| l.next_u32() as f32 / u32::MAX as f32;
        let mut grid = parity_grid(0.2);
        let mut twin = parity_grid(0.2);
        for _ in 0..500 {
            let cell = [
                (u(&mut lcg) * 40.0) as i32 - 20,
                (u(&mut lcg) * 40.0) as i32 - 20,
                (u(&mut lcg) * 20.0) as i32,
            ];
            set_world_cell(&mut grid, cell, OCCUPIED);
            set_world_cell(&mut twin, cell, OCCUPIED);
        }
        let extra: Vec<[i32; 3]> = (0..250)
            .map(|_| {
                [
                    (u(&mut lcg) * 40.0) as i32 - 20,
                    (u(&mut lcg) * 40.0) as i32 - 20,
                    (u(&mut lcg) * 20.0) as i32,
                ]
            })
            .collect();
        for &c in &extra {
            set_world_cell(&mut twin, c, OCCUPIED);
        }
        let mut flipped = 0_usize;
        for i in 0..3000 {
            let a = [
                u(&mut lcg) * 8.0 - 4.0,
                u(&mut lcg) * 8.0 - 4.0,
                u(&mut lcg) * 3.5 + 0.2,
            ];
            let b = [
                a[0] + (u(&mut lcg) - 0.5) * 8.0,
                a[1] + (u(&mut lcg) - 0.5) * 8.0,
                a[2] + (u(&mut lcg) - 0.5) * 1.0,
            ];
            let policy = CorridorPolicy::dilated([0_u32, 1, 2, 3][i % 4], 2.0);
            let avoiding = grid.corridor_clear_avoiding(a, b, policy, &extra);
            assert_eq!(
                avoiding,
                twin.corridor_clear(a, b, policy),
                "{i}: {a:?}->{b:?}"
            );
            assert_eq!(
                grid.corridor_clear_avoiding(a, b, policy, &[]),
                grid.corridor_clear(a, b, policy),
                "{i}: empty extra"
            );
            if avoiding != grid.corridor_clear(a, b, policy) {
                flipped += 1;
            }
        }
        assert!(flipped > 50, "the extra cells must bite: {flipped} flips");
    }

    #[test]
    fn test_grefb_corridor_clear_observed_avoiding_reads_extra_cells_as_unobserved() {
        let mut lcg = Lcg(0x6E_EF_B0_01_u64);
        let u = |l: &mut Lcg| l.next_u32() as f32 / (1u64 << 31) as f32;
        let mut grid = parity_grid(0.2);
        grid.data.fill(FREE);
        let mut twin = parity_grid(0.2);
        twin.data.fill(FREE);
        for _ in 0..800 {
            let cell = [
                (u(&mut lcg) * 40.0) as i32 - 20,
                (u(&mut lcg) * 40.0) as i32 - 20,
                (u(&mut lcg) * 20.0) as i32,
            ];
            let st = if u(&mut lcg) < 0.5 { UNKNOWN } else { OCCUPIED };
            set_world_cell(&mut grid, cell, st);
            set_world_cell(&mut twin, cell, st);
        }
        let extra: Vec<[i32; 3]> = (0..250)
            .map(|_| {
                [
                    (u(&mut lcg) * 40.0) as i32 - 20,
                    (u(&mut lcg) * 40.0) as i32 - 20,
                    (u(&mut lcg) * 20.0) as i32,
                ]
            })
            .collect();
        for &c in &extra {
            set_world_cell(&mut twin, c, UNKNOWN);
        }
        let (mut flipped, mut clear) = (0_usize, 0_usize);
        for i in 0..3000 {
            let a = [
                u(&mut lcg) * 8.0 - 4.0,
                u(&mut lcg) * 8.0 - 4.0,
                u(&mut lcg) * 3.5 + 0.2,
            ];
            let b = [
                a[0] + (u(&mut lcg) - 0.5) * 6.0,
                a[1] + (u(&mut lcg) - 0.5) * 6.0,
                a[2] + (u(&mut lcg) - 0.5) * 1.0,
            ];
            let policy = CorridorPolicy::dilated([0_u32, 1, 2, 3][i % 4], 2.0);
            let avoiding = grid.corridor_clear_observed_avoiding(a, b, policy, &extra);
            assert_eq!(
                avoiding,
                twin.corridor_clear_observed(a, b, policy),
                "{i}: {a:?}->{b:?}"
            );
            assert_eq!(
                grid.corridor_clear_observed_avoiding(a, b, policy, &[]),
                grid.corridor_clear_observed(a, b, policy),
                "{i}: empty extra"
            );
            assert!(
                !avoiding
                    || (grid.corridor_clear_observed(a, b, policy)
                        && grid.corridor_clear_avoiding(a, b, policy, &extra)),
                "{i}: avoiding-clear implies observed-clear and the pilot's avoiding rule"
            );
            clear += usize::from(avoiding);
            if avoiding != grid.corridor_clear_observed(a, b, policy) {
                flipped += 1;
            }
        }
        assert!(
            flipped > 50 && clear > 100,
            "the extra cells must bite: {flipped} flips, {clear} clear"
        );
    }

    #[test]
    fn test_corridor_arithmetic_is_the_pilots_world_over_resolution() {
        assert_eq!(pilot_f64(0.2), 0.2_f64);
        assert_ne!(0.2_f32 as f64, 0.2_f64, "the widening this exists to avoid");
        assert_eq!(pilot_f64(2.3), 2.3_f64);
        assert_eq!(pilot_f64(0.5), 0.5_f64);
        assert_eq!(pilot_f64(2.0), 2.0_f64);
        assert_eq!(VoxelGrid::new(4, 4, 4, 0.2).corridor_res, 0.2_f64);
        assert_eq!(VoxelGrid::new(4, 4, 4, 0.1).corridor_res, 0.1_f64);
        for origin in [[-20.0_f32, -20.0, -5.0], [-7.4, 3.2, -1.0], [0.0, 0.0, 0.0]] {
            let mut grid = VoxelGrid::new(200, 200, 60, 0.2);
            grid.set_origin(origin[0], origin[1], origin[2]);
            assert_eq!(
                grid.corridor_cell([1.0, 1.0, 1.0]),
                [5, 5, 5],
                "origin {origin:?}"
            );
            assert_eq!(grid.corridor_cell([3.0, 2.0, 1.0]), [15, 10, 5]);
            assert_eq!(grid.corridor_cell([-0.0, -0.1875, 0.1875]), [0, -1, 0]);
        }
    }

    #[test]
    fn test_corridor_k_is_f64_exact_at_the_exemption_boundary() {
        let a = [0.1_f32, 0.1, 0.1];
        let b = [1.9_f32, 0.1, 0.1];
        let mut grid = parity_grid(0.2);
        set_world_cell(&mut grid, [1, 1, 0], OCCUPIED);
        let res = grid.corridor_res;
        let ua = [a[0] as f64 / res, a[1] as f64 / res, a[2] as f64 / res];
        let d = [
            b[0] as f64 / res - ua[0],
            b[1] as f64 / res - ua[1],
            b[2] as f64 / res - ua[2],
        ];
        let norm = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let w = entry_parameter([3, 0, 0], ua, d, CORRIDOR_TIE_EPS) * norm;
        assert!(
            (w - 2.5).abs() < 1e-5,
            "fixture: the sponsor sits at walk ~2.5, got {w}"
        );
        let below = f64::from_bits(w.to_bits() - 1);
        assert!(
            clear(&grid, a, b, CorridorPolicy::dilated(2, w)),
            "K == w: the sponsor is exempt, nothing else sees the wall"
        );
        assert_eq!(
            grid.corridor_first_block(a, b, CorridorPolicy::dilated(2, below)),
            Some([1, 1, 0]),
            "K one ulp below w: the sponsor is not exempt"
        );
        assert_eq!(
            w as f32, below as f32,
            "the narrowing this pins against collapses both K values"
        );
    }

    #[test]
    fn test_corridor_500_dilated_walks_cost() {
        let mut grid = VoxelGrid::new(100, 100, 50, 0.2);
        grid.set_origin(-10.0, -10.0, -5.0);
        // Room shell + four pillars + a partition with a doorway.
        for i in 0..100 {
            for iz in 0..50 {
                grid.set_voxel(i, 2, iz, OCCUPIED);
                grid.set_voxel(i, 97, iz, OCCUPIED);
                grid.set_voxel(2, i, iz, OCCUPIED);
                grid.set_voxel(97, i, iz, OCCUPIED);
                if !(45..=55).contains(&i) {
                    grid.set_voxel(50, i, iz, OCCUPIED);
                }
            }
        }
        for (px, py) in [(25, 25), (25, 75), (75, 25), (75, 75)] {
            for dx in 0..3 {
                for dy in 0..3 {
                    for iz in 0..50 {
                        grid.set_voxel(px + dx, py + dy, iz, OCCUPIED);
                    }
                }
            }
        }
        let drone = [-2.0_f32, 0.0, 1.5];
        let mut lcg = Lcg(0x5EED_4C00_u64);
        let candidates: Vec<[f32; 3]> = (0..500)
            .map(|_| {
                let u = |l: &mut Lcg| l.next_u32() as f32 / u32::MAX as f32;
                let r = 8.0 * u(&mut lcg).cbrt();
                let th = std::f32::consts::TAU * u(&mut lcg);
                let ph = (2.0 * u(&mut lcg) - 1.0).acos();
                [
                    drone[0] + r * ph.sin() * th.cos(),
                    drone[1] + r * ph.sin() * th.sin(),
                    (drone[2] + r * ph.cos()).clamp(1.0, 3.5),
                ]
            })
            .collect();
        let t0 = std::time::Instant::now();
        let mut blocked = 0_usize;
        for c in &candidates {
            if !grid.corridor_clear(drone, *c, DILATED) {
                blocked += 1;
            }
        }
        let elapsed = t0.elapsed();
        assert!(
            blocked > 50 && blocked < 450,
            "fixture must mix verdicts, got {blocked}"
        );
        let budget_ms = if cfg!(debug_assertions) { 2000.0 } else { 25.0 };
        assert!(
            elapsed.as_secs_f64() * 1e3 < budget_ms,
            "500 dilated walks took {:.1} ms (bound {budget_ms} ms)",
            elapsed.as_secs_f64() * 1e3
        );
    }

    #[test]
    fn test_s31_graph_walks_are_the_pilot_walk_with_the_predicate_swapped() {
        let (policies, origin, size, cases) = load_golden();
        let res = 0.2_f32;
        let dims = |m: f32| (m / res).round() as usize;
        let (mut same_obs, mut blocked_lit, mut weak_clear, mut solid_same) = (0, 0, 0, 0);
        for case in cases.iter().filter(|c| (c.res - res).abs() < 1e-6) {
            let mut grid = VoxelGrid::new(dims(size[0]), dims(size[1]), dims(size[2]), res);
            grid.set_origin(origin[0], origin[1], origin[2]);
            grid.data.fill(FREE);
            for c in &case.occupied {
                set_world_cell(&mut grid, *c, OCCUPIED);
            }
            let ov = grid.origin_voxel();
            let (dx, dy, dz) = grid.dims();
            let inside = |gv: [i32; 3], pad: i32| {
                (0..3).all(|k| {
                    let lo = ov[k] + pad;
                    let hi = ov[k] + [dx, dy, dz][k] as i32 - 1 - pad;
                    gv[k] >= lo && gv[k] <= hi
                })
            };
            let ca = crate::h1_fixtures::cell_of(case.start, res);
            let cb = crate::h1_fixtures::cell_of(case.target, res);
            for &(r, k) in &policies {
                for anchor in [true, false] {
                    let p = CorridorPolicy {
                        target_anchor: anchor,
                        ..CorridorPolicy::dilated(r, k)
                    };
                    let lit = grid.corridor_clear(case.start, case.target, p);
                    if !lit {
                        blocked_lit += 1;
                    }
                    if inside(ca, r as i32 + 1) && inside(cb, r as i32 + 1) {
                        assert_eq!(
                            grid.corridor_clear_observed(case.start, case.target, p),
                            lit,
                            "{} R={r} K={k} anchor={anchor}: observed on an all-observed window",
                            case.name
                        );
                        same_obs += 1;
                    }
                    assert!(
                        grid.corridor_clear_evidenced(case.start, case.target, p),
                        "{}: a weak OCCUPIED never blocks the evidenced walk",
                        case.name
                    );
                    weak_clear += 1;
                }
            }
            for c in &case.occupied {
                let l = [c[0] - ov[0], c[1] - ov[1], c[2] - ov[2]];
                assert!(grid.set_evidence(
                    l[0] as usize,
                    l[1] as usize,
                    l[2] as usize,
                    EVIDENCE_SOLID
                ));
            }
            for &(r, k) in &policies {
                for anchor in [true, false] {
                    let p = CorridorPolicy {
                        target_anchor: anchor,
                        ..CorridorPolicy::dilated(r, k)
                    };
                    assert_eq!(
                        grid.corridor_clear_evidenced(case.start, case.target, p),
                        grid.corridor_clear(case.start, case.target, p),
                        "{} R={r} K={k} anchor={anchor}: all-evidenced == literal",
                        case.name
                    );
                    solid_same += 1;
                }
            }
        }
        assert!(
            same_obs > 500 && blocked_lit > 100 && weak_clear > 500 && solid_same > 500,
            "non-vacuous: observed {same_obs}, literal-blocked {blocked_lit}, weak {weak_clear}, solid {solid_same}"
        );
    }

    #[test]
    fn test_s31_observed_implies_clear_implies_evidenced_clear() {
        let mut grid = parity_grid(0.2);
        let mut lcg = Lcg(0x0531_C0DE_u64);
        // next_u32 yields 31 bits: normalise to [0, 1).
        let u = |l: &mut Lcg| l.next_u32() as f32 / (1u64 << 31) as f32;
        let ov = grid.origin_voxel();
        for gx in -30..30 {
            for gy in -30..30 {
                for gz in -10..10 {
                    let x = u(&mut lcg);
                    let st = if x < 0.55 {
                        FREE
                    } else if x < 0.90 {
                        UNKNOWN
                    } else {
                        OCCUPIED
                    };
                    let l = [gx - ov[0], gy - ov[1], gz - ov[2]];
                    let (ix, iy, iz) = (l[0] as usize, l[1] as usize, l[2] as usize);
                    grid.set_voxel(ix, iy, iz, st);
                    if st == OCCUPIED && u(&mut lcg) < 0.5 {
                        grid.set_evidence(ix, iy, iz, EVIDENCE_SOLID);
                    }
                }
            }
        }
        let (mut obs_gap, mut weak_gap, mut los_gap, mut obs_clear) = (0, 0, 0, 0);
        for i in 0..3000 {
            let a = [
                (u(&mut lcg) - 0.5) * 10.0,
                (u(&mut lcg) - 0.5) * 10.0,
                (u(&mut lcg) - 0.5) * 3.0,
            ];
            let len = 0.2 + u(&mut lcg) * 3.0;
            let dir = [
                u(&mut lcg) - 0.5,
                u(&mut lcg) - 0.5,
                (u(&mut lcg) - 0.5) * 0.3,
            ];
            let n = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2])
                .sqrt()
                .max(1e-6);
            let b = [0, 1, 2].map(|k| a[k] + dir[k] / n * len);
            let p = CorridorPolicy {
                target_anchor: i % 2 == 0,
                ..CorridorPolicy::dilated((i % 4) as u32, 2.0)
            };
            let (obs, lit, ev) = (
                grid.corridor_clear_observed(a, b, p),
                grid.corridor_clear(a, b, p),
                grid.corridor_clear_evidenced(a, b, p),
            );
            assert!(!obs || lit, "{i}: observed-clear must be pilot-clear");
            assert!(!lit || ev, "{i}: pilot-clear must be evidenced-clear");
            obs_clear += usize::from(obs);
            obs_gap += usize::from(lit && !obs);
            weak_gap += usize::from(ev && !lit);
            let (lo, l) = (grid.line_of_sight_observed(a, b), grid.line_of_sight(a, b));
            assert!(!lo || l, "{i}: observed LOS must be LOS");
            los_gap += usize::from(l && !lo);
        }
        assert!(
            obs_clear > 20 && obs_gap > 100 && weak_gap > 100 && los_gap > 100,
            "every gap exercised: observed-clear {obs_clear}, obs gap {obs_gap}, weak gap {weak_gap}, LOS gap {los_gap}"
        );
    }

    #[test]
    fn test_s31_observed_walk_refuses_an_unobserved_shell_cell() {
        let mut grid = parity_grid(0.2);
        grid.data.fill(FREE);
        let (a, b) = ([0.1_f32, 0.1, 0.1], [3.1_f32, 0.1, 0.1]);
        assert!(grid.corridor_clear_observed(a, b, DILATED));
        set_world_cell(&mut grid, [7, 2, 0], UNKNOWN);
        assert!(
            grid.corridor_clear(a, b, DILATED),
            "the pilot reads UNKNOWN as clear"
        );
        assert!(
            !grid.corridor_clear_observed(a, b, DILATED),
            "creation refuses an unobserved shell cell"
        );
        set_world_cell(&mut grid, [7, 2, 0], FREE);
        set_world_cell(&mut grid, [-1, 2, 0], UNKNOWN);
        assert!(grid.corridor_clear_observed(a, b, DILATED));
        assert!(!grid.corridor_clear_observed(b, a, DILATED));
    }

    #[test]
    fn test_s31_line_of_sight_observed_refuses_unknown_and_out_of_window() {
        let mut grid = VoxelGrid::new(60, 20, 10, 0.2);
        let (a, b) = ([0.5_f32, 2.1, 1.1], [10.5_f32, 2.1, 1.1]);
        for p in [a, b] {
            let (ix, iy, iz) = grid.world_to_grid(p[0], p[1], p[2]).unwrap();
            grid.set_voxel(ix, iy, iz, FREE);
        }
        assert!(
            grid.line_of_sight(a, b),
            "parent rule: UNKNOWN is transparent"
        );
        assert!(
            !grid.line_of_sight_observed(a, b),
            "S3-1: UNKNOWN refuses creation"
        );
        for ix in 2..=52 {
            grid.set_voxel(ix, 10, 5, FREE);
        }
        assert!(
            grid.line_of_sight_observed(a, b),
            "an observed span is an edge"
        );
        grid.set_voxel(30, 10, 5, UNKNOWN);
        assert!(
            !grid.line_of_sight_observed(a, b),
            "one UNKNOWN cell refuses"
        );
        assert!(grid.line_of_sight(a, b));
        grid.set_voxel(30, 10, 5, OCCUPIED);
        assert!(!grid.line_of_sight_observed(a, b) && !grid.line_of_sight(a, b));
        grid.set_voxel(30, 10, 5, FREE);
        grid.set_voxel(52, 10, 5, UNKNOWN);
        assert!(
            !grid.line_of_sight_observed(a, b),
            "the endpoint cell itself must be observed"
        );
        grid.set_voxel(52, 10, 5, FREE);
        assert!(grid.line_of_sight_observed(a, b));
        assert!(
            !grid.line_of_sight_observed(a, [13.5, 2.1, 1.1]),
            "a walk leaving the window is not an observation"
        );
        assert!(!grid.line_of_sight_observed(a, [f32::NAN, 2.1, 1.1]));
    }

    fn s35_mem_grid(ov: [i32; 3]) -> VoxelGrid {
        let mut g = VoxelGrid::new(40, 40, 10, 0.2);
        g.set_origin(ov[0] as f32 * 0.2, ov[1] as f32 * 0.2, ov[2] as f32 * 0.2);
        g.enable_world_memory();
        g
    }

    fn s35_recenter_to(g: &mut VoxelGrid, ov: [i32; 3]) {
        let (dx, dy, dz) = g.dims();
        let d = [dx, dy, dz];
        let c = [0, 1, 2].map(|a| (ov[a] as f32 + d[a] as f32 / 2.0) * 0.2);
        g.recenter(c[0], c[1], c[2]);
        assert_eq!(g.origin_voxel(), ov, "recenter fixture");
    }

    #[test]
    fn test_s35_resolver_reads_the_window_in_it_and_memory_beyond_it() {
        let mut g = s35_mem_grid([0, 0, 0]);
        let (occ, free, never) = ([5, 5, 5], [6, 5, 5], [7, 5, 5]);
        g.set_voxel(5, 5, 5, OCCUPIED);
        g.set_voxel(6, 5, 5, FREE);
        let inside = [20, 20, 5];
        g.set_voxel(20, 20, 5, FREE);
        g.set_voxel(29, 7, 5, OCCUPIED); // just beyond the next window's edge
        s35_recenter_to(&mut g, [30, 0, 0]);
        let mem = g.world_memory().expect("memory");
        let (chunks, snap) = (mem.chunk_count(), mem.snapshot_for_test());
        assert_eq!(g.get_voxel_world(occ), None, "get_voxel_world is unchanged");
        assert_eq!(g.remembered_state(occ), Some(OCCUPIED));
        assert_eq!(g.remembered_state(free), Some(FREE));
        assert_eq!(g.remembered_state(never), Some(UNKNOWN), "never observed");
        assert_eq!(
            g.remembered_state([35, 20, 5]),
            g.get_voxel_world([35, 20, 5])
        );
        assert!(!g.beyond_window_unobserved(occ) && !g.beyond_window_unobserved(free));
        assert!(g.beyond_window_unobserved(never));
        assert!(
            !g.beyond_window_unobserved([35, 20, 5]),
            "in the window: no"
        );
        assert!(g.occupied_within([30, 7, 5], 2, CorridorReach::Remembered));
        assert!(!g.occupied_within([30, 7, 5], 2, CorridorReach::Window));
        let mem = g.world_memory().expect("memory");
        assert_eq!(mem.chunk_count(), chunks, "a resolver read allocated");
        assert_eq!(
            mem.snapshot_for_test(),
            snap,
            "a resolver read changed memory"
        );
        let probes: Vec<[i32; 3]> = (0..30)
            .flat_map(|x| [[x, 5, 5], [x, 20, 5], [x, 39, 9]])
            .collect();
        let before: Vec<Option<u8>> = probes.iter().map(|&c| g.remembered_state(c)).collect();
        assert!(before.iter().all(Option::is_some));
        s35_recenter_to(&mut g, [0, 0, 0]);
        let after: Vec<Option<u8>> = probes.iter().map(|&c| g.get_voxel_world(c)).collect();
        assert_eq!(before, after, "the resolver == what the fill restores");
        assert_eq!(g.remembered_state(inside), Some(FREE));
        g.set_voxel(5, 5, 5, FREE);
        assert_eq!(
            g.remembered_state(occ),
            Some(FREE),
            "in-window is authoritative"
        );
        let mut plain = VoxelGrid::new(40, 40, 10, 0.2);
        plain.set_voxel(5, 5, 5, OCCUPIED);
        assert_eq!(plain.remembered_state([-3, 5, 5]), None);
        assert!(!plain.beyond_window_unobserved([-3, 5, 5]));
        assert_eq!(plain.remembered_state(occ), Some(OCCUPIED));
    }

    fn s35_world(gv: [i32; 3]) -> (u8, bool) {
        let h = (gv[0].wrapping_mul(73_856_093)
            ^ gv[1].wrapping_mul(19_349_663)
            ^ gv[2].wrapping_mul(83_492_791)) as u32;
        let h = h.wrapping_mul(2_654_435_761) >> 8;
        match h % 1000 {
            0..=7 => (OCCUPIED, true),
            8..=15 => (OCCUPIED, false),
            16..=45 => (UNKNOWN, false),
            _ => (FREE, false),
        }
    }

    fn s35_observe_window(g: &mut VoxelGrid) {
        let ov = g.origin_voxel();
        let (dx, dy, dz) = g.dims();
        for iz in 0..dz {
            for iy in 0..dy {
                for ix in 0..dx {
                    let gv = [ov[0] + ix as i32, ov[1] + iy as i32, ov[2] + iz as i32];
                    let (state, solid) = s35_world(gv);
                    g.set_voxel(ix, iy, iz, state);
                    if state == OCCUPIED {
                        g.set_evidence(ix, iy, iz, if solid { EVIDENCE_SOLID } else { 0 });
                    }
                }
            }
        }
    }

    #[test]
    fn test_s35_remembered_walk_before_a_recenter_is_the_window_walk_after_it() {
        let mut g = s35_mem_grid([0, 0, 0]);
        s35_observe_window(&mut g);
        s35_recenter_to(&mut g, [20, 0, 0]);
        s35_observe_window(&mut g);
        let mut rng = crate::sampler::Pcg32::new(0x5335_0002);
        let mut walks: Vec<([f32; 3], [f32; 3], CorridorPolicy)> = Vec::new();
        for i in 0..2000 {
            let pt = |rng: &mut crate::sampler::Pcg32, x0: f32, x1: f32| {
                [
                    x0 + (x1 - x0) * rng.next_f32(),
                    0.8 + 6.4 * rng.next_f32(),
                    0.8 + 0.4 * rng.next_f32(),
                ]
            };
            let a = pt(&mut rng, 4.8, 7.0); // A ∩ B (x 4.0 .. 7.8 m)
            let b = pt(&mut rng, 0.8, 3.6); // A \ B (x 0 .. 4.0 m)
            let p = CorridorPolicy::dilated((i % 3) as u32, 2.0);
            walks.push((a, b, p));
        }
        type Verdicts = (Option<[i32; 3]>, bool, bool);
        let read = |g: &VoxelGrid, reach: CorridorReach| -> Vec<Verdicts> {
            walks
                .iter()
                .map(|&(a, b, p)| {
                    let p = CorridorPolicy { reach, ..p };
                    (
                        g.corridor_first_block(a, b, p),
                        g.corridor_clear(a, b, p),
                        g.corridor_clear_evidenced(a, b, p),
                    )
                })
                .collect()
        };
        let remembered_before = read(&g, CorridorReach::Remembered);
        let parent_before = read(&g, CorridorReach::Window);
        s35_recenter_to(&mut g, [0, 0, 0]);
        let window_after = read(&g, CorridorReach::Window);
        assert_eq!(
            remembered_before, window_after,
            "a Remembered verdict differs from the Window verdict after the recenter"
        );
        let parent_flips = parent_before
            .iter()
            .zip(&window_after)
            .filter(|(b, a)| b.1 && !a.1)
            .count();
        assert!(
            parent_flips >= 200,
            "RED on the parent: its window-only verdict flips on the recenter ({parent_flips})"
        );
        assert!(remembered_before.iter().all(|v| v.0.is_none() == v.1));
    }

    #[test]
    fn test_s35_remembered_reach_is_stricter_and_without_memory_is_the_window() {
        let mut g = s35_mem_grid([0, 0, 0]);
        s35_observe_window(&mut g);
        s35_recenter_to(&mut g, [20, 15, 0]);
        s35_observe_window(&mut g);
        let mut plain = VoxelGrid::new(40, 40, 10, 0.2);
        plain.set_origin(4.0, 3.0, 0.0);
        s35_observe_window(&mut plain);
        assert_eq!(plain.data(), g.data(), "fixture: same window content");
        let mut rng = crate::sampler::Pcg32::new(0x5335_0003);
        let (mut stricter, mut inside) = (0, 0);
        for i in 0..3000 {
            let mut pt = || {
                [
                    -2.0 + 16.0 * rng.next_f32(),
                    -2.0 + 15.0 * rng.next_f32(),
                    0.4 + 1.2 * rng.next_f32(),
                ]
            };
            let (a, b) = (pt(), pt());
            let w = CorridorPolicy::dilated((i % 4) as u32, 2.0);
            let r = w.remembered();
            let (wc, rc) = (g.corridor_clear(a, b, w), g.corridor_clear(a, b, r));
            assert!(!rc || wc, "remembered-clear must imply window-clear");
            assert_eq!(rc, g.corridor_first_block(a, b, r).is_none());
            assert!(
                !g.corridor_clear_evidenced(a, b, r) || g.corridor_clear_evidenced(a, b, w),
                "evidenced: remembered-clear must imply window-clear"
            );
            if wc && !rc {
                stricter += 1;
                assert!(!g.corridor_clear_avoiding(a, b, r, &[[-999, -999, -999]]));
                assert!(g.corridor_clear_avoiding(a, b, w, &[[-999, -999, -999]]));
            }
            let in_window =
                |p: [f32; 3]| p[0] >= 4.8 && p[0] <= 11.2 && p[1] >= 3.8 && p[1] <= 10.2;
            if in_window(a) && in_window(b) {
                inside += 1;
                assert_eq!(
                    g.corridor_first_block(a, b, r),
                    g.corridor_first_block(a, b, w)
                );
            }
            assert_eq!(
                plain.corridor_first_block(a, b, r),
                plain.corridor_first_block(a, b, w),
                "no memory: Remembered IS Window"
            );
            assert_eq!(plain.corridor_clear(a, b, r), plain.corridor_clear(a, b, w));
            assert_eq!(
                plain.corridor_clear_evidenced(a, b, r),
                plain.corridor_clear_evidenced(a, b, w)
            );
            assert_eq!(
                plain.corridor_first_block(a, b, r),
                g.corridor_first_block(a, b, w),
                "no memory: Remembered on the plain grid IS the parent's walk"
            );
        }
        assert!(
            stricter >= 100 && inside >= 50,
            "non-vacuous: {stricter} / {inside}"
        );
    }

    #[test]
    fn test_s35_departure_of_a_weak_cell_flips_the_evidenced_remembered_walk() {
        let mut g = s35_mem_grid([0, 0, 0]);
        for iz in 0..10 {
            for iy in 0..40 {
                for ix in 0..40 {
                    g.set_voxel(ix, iy, iz, FREE);
                }
            }
        }
        g.set_voxel(8, 21, 5, OCCUPIED);
        g.set_evidence(8, 21, 5, 1);
        let r = CorridorPolicy::dilated(2, 2.0).remembered();
        let w = CorridorPolicy::dilated(2, 2.0);
        let (a, b) = ([1.1_f32, 4.1, 1.1], [7.1_f32, 4.1, 1.1]);
        let evidenced = |g: &VoxelGrid, p: CorridorPolicy| {
            g.corridor_clear_evidenced(a, b, p) && g.corridor_clear_evidenced(b, a, p)
        };
        let pilot = |g: &VoxelGrid, p: CorridorPolicy| {
            g.corridor_clear(a, b, p) && g.corridor_clear(b, a, p)
        };
        assert!(evidenced(&g, r), "in the window a weak cell is transparent");
        assert!(!pilot(&g, r), "the pilot's rule is blocked by it");
        // Memory keeps the departing cell as OCCUPIED but drops its evidence.
        s35_recenter_to(&mut g, [10, 0, 0]);
        assert_eq!(g.get_voxel_world([8, 21, 5]), None);
        assert_eq!(g.remembered_state([8, 21, 5]), Some(OCCUPIED));
        assert!(
            !evidenced(&g, r),
            "THE DEPARTURE RESIDUAL: the evidenced Remembered walk flips on the recenter"
        );
        assert!(evidenced(&g, w), "parent: out of view, transparent");
        assert!(!pilot(&g, r), "the pilot-rule walk does not flip");
        s35_recenter_to(&mut g, [0, 0, 0]);
        assert_eq!(g.evidence(8, 21, 5), EVIDENCE_SOLID);
        assert!(!evidenced(&g, w) && !evidenced(&g, r));
    }

    #[test]
    fn test_occupied_within_counted_is_occupied_within_with_its_reads() {
        let mut g = VoxelGrid::new(30, 30, 12, 0.2);
        g.enable_world_memory();
        let mut rng = crate::sampler::Pcg32::new(0x0cc_c0de);
        let mut r = |n: u32| rng.next_u32() % n;
        for x in 0..30 {
            for y in 0..30 {
                for z in 0..12 {
                    let s = match r(10) {
                        0 => OCCUPIED,
                        1..=6 => FREE,
                        _ => UNKNOWN,
                    };
                    g.set_voxel(x, y, z, s);
                }
            }
        }
        s35_recenter_to(&mut g, [10, 0, 0]);
        let (mut hits, mut misses) = (0, 0);
        for _ in 0..400 {
            let gv = [r(45) as i32 - 5, r(35) as i32 - 3, r(14) as i32 - 1];
            let rad = r(4);
            for reach in [CorridorReach::Window, CorridorReach::Remembered] {
                let (occ, read) = g.occupied_within_counted(gv, rad, reach);
                assert_eq!(occ, g.occupied_within(gv, rad, reach), "{gv:?} r {rad}");
                let full = u64::from(2 * rad + 1).pow(3);
                if occ {
                    assert!((1..=full).contains(&read), "{read} of {full}");
                    hits += 1;
                } else {
                    assert_eq!(read, full);
                    misses += 1;
                }
            }
        }
        assert!(hits > 50 && misses > 50, "{hits} / {misses}");
    }
}
