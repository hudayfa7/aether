// SPDX-License-Identifier: Apache-2.0
// Bounded 2.5D grid search for a route's final approach when no straight hop clears.
// Backward Dijkstra on one voxel layer, string-pulled into corridor-clear waypoints.
// Also bridges a new graph node to the flown path (`find_chain_bridge`).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use crate::voxel_grid::{CorridorPolicy, VoxelGrid, FREE, OCCUPIED};

pub(crate) const GRIDPATH_MAX_WAYPOINTS: usize = 3;
pub(crate) const GRIDPATH_VIA_MAX: usize = GRIDPATH_MAX_WAYPOINTS - 1;
/// Metres the targets' xy hull is padded by to form the search box.
pub(crate) const GRIDPATH_REACH_M: f32 = 12.0;
pub(crate) const GRIDPATH_ANCHOR_TRIES: usize = 8;
pub(crate) const GRIDPATH_PULL_WALKS: usize = 48;
/// Work units (~0.1 µs each) a ranking's searches may spend before later ones are deferred.
pub(crate) const GRIDPATH_RANK_BUDGET: u64 = 12_000;
const LEG_WORK: u64 = 150;
/// Chebyshev xy cells within which an anchor may join a settled cell (start exemption).
const JOIN_CELLS: i32 = 2;

const STEP: u32 = 1000;
const DIAG: u32 = 1414;

/// A final approach's intermediate waypoints; empty means a straight hop.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct Via {
    pts: [[f32; 3]; GRIDPATH_VIA_MAX],
    n: u8,
    pub(crate) metres: f32,
    pub(crate) margin: bool,
}

impl Via {
    pub(crate) fn points(&self) -> &[[f32; 3]] {
        &self.pts[..usize::from(self.n)]
    }

    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub(crate) fn new(anchor: [f32; 3], points: &[[f32; 3]], goal: [f32; 3], margin: bool) -> Self {
        let mut v = Via {
            margin,
            ..Via::default()
        };
        for &p in points.iter().take(GRIDPATH_VIA_MAX) {
            v.pts[usize::from(v.n)] = p;
            v.n += 1;
        }
        let mut prev = anchor;
        let mut m = 0.0_f32;
        for &p in v.points().iter().chain(std::iter::once(&goal)) {
            m += dist3(prev, p);
            prev = p;
        }
        v.metres = m;
        v
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Pick {
    pub(crate) anchor: usize,
    pub(crate) target: usize,
    pub(crate) via: Via,
}

#[derive(Clone, Copy)]
pub(crate) struct Query<'a> {
    pub(crate) grid: &'a VoxelGrid,
    pub(crate) rule: CorridorPolicy,
    pub(crate) margin: CorridorPolicy,
    pub(crate) flight_band: Option<(f32, f32)>,
    pub(crate) blocks: &'a [[i32; 3]],
}

fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let (dx, dy, dz) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Outcome {
    Found(Pick),
    NoPath,
    Deferred,
}

impl Outcome {
    #[cfg(test)]
    pub(crate) fn found(self) -> Option<Pick> {
        match self {
            Outcome::Found(p) => Some(p),
            _ => None,
        }
    }
}

/// Per-ranking map and scratch shared by searches; it changes the cost, never the answer.
#[derive(Default)]
pub(crate) struct Cache {
    layers: Vec<Layer>,
    budget: Option<u64>,
    spent: u64,
    searches: u32,
    /// Set once the first searching cluster ends; only later searches can be deferred.
    first_done: bool,
}

impl Cache {
    pub(crate) fn budgeted(budget: u64) -> Self {
        Cache {
            budget: Some(budget),
            ..Cache::default()
        }
    }

    #[cfg(test)]
    pub(crate) fn spent(&self) -> u64 {
        self.spent
    }

    pub(crate) fn end_cluster(&mut self) {
        self.first_done |= self.searches > 0;
    }

    fn exhausted(&self) -> bool {
        self.budget
            .is_some_and(|b| self.first_done && self.spent >= b)
    }
}

const CACHE_LAYERS: usize = 4;
const CACHE_LAYER_CELLS: i64 = 1 << 19;

struct Layer {
    z: i32,
    x0: i32,
    y0: i32,
    w: i32,
    h: i32,
    col: Vec<u8>,
    row: Vec<u8>,
    /// 0 unread, 1 inadmissible, 2 clear at R only, 3 clear at M.
    adm: Vec<u8>,
    stamp: Vec<u32>,
    epoch: u32,
    /// (R-only steps << 32 | length) from a target.
    dist: Vec<u64>,
    parent: Vec<u32>,
    head: Vec<u32>,
}

/// FinalApproach: one way, ends at the cell centre; CrumbJoin: both ways, ends at the node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Legs {
    FinalApproach,
    CrumbJoin,
}

struct Ctx<'a, F: Fn([i32; 3]) -> u8> {
    q: &'a Query<'a>,
    read: F,
    r: i32,
    m: i32,
    work: std::cell::Cell<u64>,
    legs: Legs,
    targets: &'a [[f32; 3]],
}

impl<F: Fn([i32; 3]) -> u8> Ctx<'_, F> {
    fn blocked(&self, c: [i32; 3]) -> bool {
        self.q.blocks.contains(&c)
    }

    fn spend(&self, units: u64) {
        self.work.set(self.work.get() + units);
    }
}

impl Layer {
    fn new(z: i32, x0: i32, y0: i32, w: i32, h: i32) -> Self {
        let n = (w * h) as usize;
        Layer {
            z,
            x0,
            y0,
            w,
            h,
            col: vec![0; n],
            row: vec![0; n],
            adm: vec![0; n],
            stamp: vec![0; n],
            epoch: 0,
            dist: vec![0; n],
            parent: vec![0; n],
            head: vec![0; n],
        }
    }

    fn grow(self, x0: i32, y0: i32, w: i32, h: i32) -> Self {
        let (ox1, oy1) = (self.x0 + self.w, self.y0 + self.h);
        if x0 >= self.x0 && y0 >= self.y0 && x0 + w <= ox1 && y0 + h <= oy1 {
            return self;
        }
        let (nx0, ny0) = (x0.min(self.x0), y0.min(self.y0));
        let (nx1, ny1) = ((x0 + w).max(ox1), (y0 + h).max(oy1));
        let (nw, nh) = (nx1 - nx0, ny1 - ny0);
        if i64::from(nw) * i64::from(nh) > CACHE_LAYER_CELLS {
            return Layer::new(self.z, x0, y0, w, h);
        }
        let mut l = Layer::new(self.z, nx0, ny0, nw, nh);
        l.epoch = self.epoch;
        for y in self.y0..oy1 {
            let (from, to) = (self.idx(self.x0, y), l.idx(self.x0, y));
            let n = self.w as usize;
            l.col[to..to + n].copy_from_slice(&self.col[from..from + n]);
            l.row[to..to + n].copy_from_slice(&self.row[from..from + n]);
            l.adm[to..to + n].copy_from_slice(&self.adm[from..from + n]);
        }
        l
    }

    fn inner(&self, x: i32, y: i32, pad: i32) -> bool {
        x >= self.x0 + pad
            && y >= self.y0 + pad
            && x < self.x0 + self.w - pad
            && y < self.y0 + self.h - pad
    }

    fn idx(&self, x: i32, y: i32) -> usize {
        ((y - self.y0) * self.w + (x - self.x0)) as usize
    }

    fn xy(&self, i: usize) -> (i32, i32) {
        let i = i as i32;
        (self.x0 + i % self.w, self.y0 + i / self.w)
    }

    fn column<F: Fn([i32; 3]) -> u8>(&mut self, c: &Ctx<'_, F>, x: i32, y: i32) -> u8 {
        let i = self.idx(x, y);
        if self.col[i] != 0 {
            return self.col[i];
        }
        let mut f = 1u8;
        for dz in -c.m..=c.m {
            let v = [x, y, self.z + dz];
            if (c.read)(v) == OCCUPIED || c.blocked(v) {
                f |= 4;
                if dz.abs() <= c.r {
                    f |= 2;
                }
            }
        }
        self.col[i] = f;
        f
    }

    fn row_flags<F: Fn([i32; 3]) -> u8>(&mut self, c: &Ctx<'_, F>, x: i32, y: i32) -> u8 {
        let i = self.idx(x, y);
        if self.row[i] != 0 {
            return self.row[i];
        }
        let mut f = 1u8;
        for dx in -c.m..=c.m {
            let col = self.column(c, x + dx, y);
            if col & 4 != 0 {
                f |= 4;
            }
            if col & 2 != 0 && dx.abs() <= c.r {
                f |= 2;
            }
        }
        self.row[i] = f;
        f
    }

    fn class<F: Fn([i32; 3]) -> u8>(&mut self, c: &Ctx<'_, F>, x: i32, y: i32) -> u8 {
        if !self.inner(x, y, c.m) {
            return 1;
        }
        let i = self.idx(x, y);
        if self.adm[i] != 0 {
            return self.adm[i];
        }
        c.spend(1);
        let v = [x, y, self.z];
        let mut cls = 1u8;
        if (c.read)(v) == FREE && !c.blocked(v) {
            cls = 3;
            for dy in -c.m..=c.m {
                let f = self.row_flags(c, x, y + dy);
                if f & 2 != 0 && dy.abs() <= c.r {
                    cls = 1;
                    break;
                }
                if f & 4 != 0 {
                    cls = 2;
                }
            }
        }
        self.adm[i] = cls;
        cls
    }

    fn begin(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamp.fill(0);
            self.epoch = 1;
        }
    }

    fn touch(&mut self, i: usize) {
        if self.stamp[i] != self.epoch {
            self.stamp[i] = self.epoch;
            self.dist[i] = u64::MAX;
            self.parent[i] = u32::MAX;
            self.head[i] = u32::MAX;
        }
    }
}

const NEIGHBOURS: [(i32, i32); 8] = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
];

#[derive(Clone, Copy)]
struct SearchBox {
    x0: i32,
    y0: i32,
    w: i32,
    h: i32,
}

impl SearchBox {
    fn contains(&self, x: i32, y: i32) -> bool {
        x >= self.x0 && y >= self.y0 && x < self.x0 + self.w && y < self.y0 + self.h
    }
}

fn centre(res: f32, z: i32, x: i32, y: i32) -> [f32; 3] {
    [
        (x as f32 + 0.5) * res,
        (y as f32 + 0.5) * res,
        (z as f32 + 0.5) * res,
    ]
}

/// Searches only the first target's layer; a spent budget answers `Outcome::Deferred`.
pub(crate) fn find_cached(
    q: &Query<'_>,
    anchors: &[[f32; 3]],
    targets: &[[f32; 3]],
    waypoint_ok: impl Fn([f32; 3]) -> bool,
    cache: &mut Cache,
) -> Outcome {
    find_impl(
        q,
        anchors,
        targets,
        waypoint_ok,
        Some(cache),
        Legs::FinalApproach,
    )
}

#[cfg(test)]
pub(crate) fn find(
    q: &Query<'_>,
    anchors: &[[f32; 3]],
    targets: &[[f32; 3]],
    waypoint_ok: impl Fn([f32; 3]) -> bool,
) -> Option<Pick> {
    match find_impl(q, anchors, targets, waypoint_ok, None, Legs::FinalApproach) {
        Outcome::Found(p) => Some(p),
        _ => None,
    }
}

pub(crate) fn find_chain_bridge(
    q: &Query<'_>,
    from: [f32; 3],
    to: [f32; 3],
    waypoint_ok: impl Fn([f32; 3]) -> bool,
) -> Option<Via> {
    match find_impl(q, &[from], &[to], waypoint_ok, None, Legs::CrumbJoin) {
        Outcome::Found(p) => Some(p.via),
        _ => None,
    }
}

fn find_impl(
    q: &Query<'_>,
    anchors: &[[f32; 3]],
    targets: &[[f32; 3]],
    waypoint_ok: impl Fn([f32; 3]) -> bool,
    mut cache: Option<&mut Cache>,
    legs: Legs,
) -> Outcome {
    match search_layer(q, anchors, targets, waypoint_ok, &mut cache, legs) {
        Some(Some(p)) => Outcome::Found(p),
        Some(None) => Outcome::NoPath,
        None => Outcome::Deferred,
    }
}

fn search_layer(
    q: &Query<'_>,
    anchors: &[[f32; 3]],
    targets: &[[f32; 3]],
    waypoint_ok: impl Fn([f32; 3]) -> bool,
    cache: &mut Option<&mut Cache>,
    legs: Legs,
) -> Option<Option<Pick>> {
    let res = q.grid.resolution();
    let cell = |p: [f32; 3]| p.map(|v| (v / res).floor() as i32);
    if anchors.is_empty()
        || !targets
            .iter()
            .chain(anchors)
            .all(|p| p.iter().all(|v| v.is_finite()))
    {
        return Some(None);
    }
    let Some(&first) = targets.first() else {
        return Some(None);
    };
    let z = cell(first)[2];
    let zc = (z as f32 + 0.5) * res;
    if let Some((lo, hi)) = q.flight_band {
        if !(lo..=hi).contains(&zc) {
            return Some(None);
        }
    }
    let tcells: Vec<(usize, [i32; 3])> = targets
        .iter()
        .enumerate()
        .map(|(i, &t)| (i, cell(t)))
        .filter(|(_, c)| c[2] == z)
        .collect();
    let reach = (GRIDPATH_REACH_M / res).ceil() as i32;
    let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    for (_, c) in &tcells {
        (x0, y0) = (x0.min(c[0]), y0.min(c[1]));
        (x1, y1) = (x1.max(c[0]), y1.max(c[1]));
    }
    let (x0, y0, x1, y1) = (x0 - reach, y0 - reach, x1 + reach, y1 + reach);
    let bx = SearchBox {
        x0,
        y0,
        w: x1 - x0 + 1,
        h: y1 - y0 + 1,
    };
    let anchor_cells: Vec<[i32; 3]> = anchors.iter().map(|&p| cell(p)).collect();
    let near = |c: &[i32; 3]| {
        (c[0] - x0 >= -JOIN_CELLS)
            && (c[1] - y0 >= -JOIN_CELLS)
            && (x1 - c[0] >= -JOIN_CELLS)
            && (y1 - c[1] >= -JOIN_CELLS)
    };
    if !anchor_cells.iter().any(near) {
        return Some(None);
    }
    if cache.as_ref().is_some_and(|c| c.exhausted()) {
        return None;
    }
    let ctx = Ctx {
        q,
        read: q.grid.reach_reader(q.rule.reach),
        r: q.rule.clearance_cells as i32,
        m: q.margin.clearance_cells.max(q.rule.clearance_cells) as i32,
        work: std::cell::Cell::new(0),
        legs,
        targets,
    };
    let pad = ctx.m + 1;
    let region = (x0 - pad, y0 - pad, bx.w + 2 * pad, bx.h + 2 * pad);
    let kept = cache
        .as_ref()
        .and_then(|c| c.layers.iter().position(|l| l.z == z));
    let mut layer = match (kept, cache.as_mut()) {
        (Some(k), Some(c)) => c
            .layers
            .remove(k)
            .grow(region.0, region.1, region.2, region.3),
        _ => Layer::new(z, region.0, region.1, region.2, region.3),
    };
    layer.begin();
    let out = search_from(
        &mut layer,
        &ctx,
        bx,
        (anchors, &anchor_cells, &near),
        &tcells,
        &waypoint_ok,
    );
    if let Some(c) = cache {
        c.layers.insert(0, layer);
        c.layers.truncate(CACHE_LAYERS);
        c.spent += ctx.work.get();
        c.searches += 1;
    }
    Some(out)
}

fn search_from<F: Fn([i32; 3]) -> u8>(
    layer: &mut Layer,
    ctx: &Ctx<'_, F>,
    bx: SearchBox,
    (anchors, anchor_cells, near): (&[[f32; 3]], &[[i32; 3]], &impl Fn(&[i32; 3]) -> bool),
    tcells: &[(usize, [i32; 3])],
    waypoint_ok: &impl Fn([f32; 3]) -> bool,
) -> Option<Pick> {
    // Per-cell anchor join lists, built back to front so each keeps the caller's order.
    let mut joins = Joins {
        next: Vec::new(),
        anchor: Vec::new(),
    };
    for (a, c) in anchor_cells.iter().enumerate().rev() {
        if !near(c) {
            continue;
        }
        for dy in (-JOIN_CELLS..=JOIN_CELLS).rev() {
            for dx in (-JOIN_CELLS..=JOIN_CELLS).rev() {
                let (x, y) = (c[0] + dx, c[1] + dy);
                if bx.contains(x, y) {
                    let i = layer.idx(x, y);
                    layer.touch(i);
                    joins.next.push(layer.head[i]);
                    joins.anchor.push(a as u32);
                    layer.head[i] = (joins.anchor.len() - 1) as u32;
                }
            }
        }
    }
    if joins.anchor.is_empty() {
        return None;
    }
    search(layer, ctx, bx, (&joins, anchors), tcells, waypoint_ok)
}

/// Join-list entries: `next` links a cell's list from `Layer::head`; `u32::MAX` ends it.
struct Joins {
    next: Vec<u32>,
    anchor: Vec<u32>,
}

/// Backward Dijkstra over R-clear cells; cost is fewest R-only steps, then length.
/// A path with no R-only step is walked at R + 1, any other at R.
fn search<F: Fn([i32; 3]) -> u8>(
    layer: &mut Layer,
    ctx: &Ctx<'_, F>,
    bx: SearchBox,
    (joins, anchors): (&Joins, &[[f32; 3]]),
    tcells: &[(usize, [i32; 3])],
    waypoint_ok: &impl Fn([f32; 3]) -> bool,
) -> Option<Pick> {
    let q = ctx.q;
    let res = q.grid.resolution();
    let z = layer.z;
    let cls = |l: &mut Layer, x: i32, y: i32| {
        if bx.contains(x, y) {
            l.class(ctx, x, y)
        } else {
            1
        }
    };
    let mut root: HashMap<usize, usize> = HashMap::new();
    let mut heap: BinaryHeap<Reverse<(u64, u32)>> = BinaryHeap::new();
    let r_only = |c: u8| u64::from(c == 2) << 32;
    for &(ti, c) in tcells {
        let k = cls(layer, c[0], c[1]);
        if k < 2 {
            continue;
        }
        let i = layer.idx(c[0], c[1]);
        layer.touch(i);
        let d = r_only(k);
        if layer.dist[i] <= d {
            continue;
        }
        layer.dist[i] = d;
        layer.parent[i] = i as u32;
        root.insert(i, ti);
        heap.push(Reverse((d, i as u32)));
    }
    let mut tried = vec![false; anchors.len()];
    let mut tries = 0;
    let margin_on = ctx.m > ctx.r;
    let leg_at = |a: [f32; 3], b: [f32; 3], margin: bool| {
        let policy = if margin { q.margin } else { q.rule };
        match ctx.legs {
            Legs::FinalApproach => {
                ctx.spend(LEG_WORK);
                q.grid.corridor_clear_free_core(a, b, policy, q.blocks)
            }
            Legs::CrumbJoin => {
                ctx.spend(2 * LEG_WORK);
                q.grid
                    .corridor_clear_observed_avoiding(a, b, policy, q.blocks)
                    && q.grid
                        .corridor_clear_observed_avoiding(b, a, policy, q.blocks)
            }
        }
    };
    while let Some(Reverse((d, i))) = heap.pop() {
        let i = i as usize;
        if d > layer.dist[i] {
            continue;
        }
        ctx.spend(1);
        let (x, y) = layer.xy(i);
        let mut e = layer.head[i];
        let clean = margin_on && d >> 32 == 0;
        while e != u32::MAX {
            let a = joins.anchor[e as usize] as usize;
            e = joins.next[e as usize];
            if tried[a] {
                continue;
            }
            let c = centre(res, z, x, y);
            let margin = if clean && leg_at(anchors[a], c, true) {
                true
            } else if leg_at(anchors[a], c, false) {
                false
            } else {
                continue;
            };
            tried[a] = true;
            tries += 1;
            let mut cells = vec![(x, y)];
            let mut k = i;
            while layer.parent[k] as usize != k {
                k = layer.parent[k] as usize;
                cells.push(layer.xy(k));
            }
            let target = root[&k];
            let leg = |a: [f32; 3], b: [f32; 3]| leg_at(a, b, margin);
            let end = (ctx.legs == Legs::CrumbJoin).then(|| ctx.targets[target]);
            if let Some(via) = pull(res, z, (anchors[a], end), &cells, &leg, waypoint_ok, margin) {
                return Some(Pick {
                    anchor: a,
                    target,
                    via,
                });
            }
            if tries >= GRIDPATH_ANCHOR_TRIES {
                return None;
            }
            if ctx.legs == Legs::CrumbJoin && tried.iter().all(|&t| t) {
                return None;
            }
        }
        for (dx, dy) in NEIGHBOURS {
            let (nx, ny) = (x + dx, y + dy);
            let k = cls(layer, nx, ny);
            if k < 2 {
                continue;
            }
            let diagonal = dx != 0 && dy != 0;
            let step = if diagonal { DIAG } else { STEP };
            let mut worst = k;
            if diagonal {
                // Never cut a corner: both side cells pass too.
                let (sa, sb) = (cls(layer, x + dx, y), cls(layer, x, y + dy));
                if sa < 2 || sb < 2 {
                    continue;
                }
                worst = worst.min(sa).min(sb);
            }
            let nd = d + u64::from(step) + r_only(worst);
            let j = layer.idx(nx, ny);
            layer.touch(j);
            if nd < layer.dist[j] {
                layer.dist[j] = nd;
                layer.parent[j] = i as u32;
                heap.push(Reverse((nd, j as u32)));
            }
        }
    }
    None
}

/// String-pulls `cells` (anchor to target) to the farthest turning point each leg clears.
fn pull(
    res: f32,
    z: i32,
    (anchor, end): ([f32; 3], Option<[f32; 3]>),
    cells: &[(i32, i32)],
    leg: &impl Fn([f32; 3], [f32; 3]) -> bool,
    waypoint_ok: &impl Fn([f32; 3]) -> bool,
    margin: bool,
) -> Option<Via> {
    let last = cells.len() - 1;
    let mut cand: Vec<usize> = vec![0];
    for k in 1..last {
        let d0 = (cells[k].0 - cells[k - 1].0, cells[k].1 - cells[k - 1].1);
        let d1 = (cells[k + 1].0 - cells[k].0, cells[k + 1].1 - cells[k].1);
        if d0 != d1 {
            cand.push(k);
        }
    }
    if last > 0 {
        cand.push(last);
    }
    let pt = |k: usize| match end {
        Some(e) if k == last => e,
        _ => centre(res, z, cells[k].0, cells[k].1),
    };
    let mut cur = anchor;
    let mut at: Option<usize> = None;
    let mut out: Vec<[f32; 3]> = Vec::new();
    let mut walks = 0;
    loop {
        let mut picked = None;
        // The budget's last waypoint can only be the target itself.
        let final_leg = out.len() + 1 == GRIDPATH_MAX_WAYPOINTS;
        for &k in cand.iter().rev() {
            if at.is_some_and(|a| k <= a) || (final_leg && k != last) {
                break;
            }
            let p = pt(k);
            if k != last && !waypoint_ok(p) {
                continue;
            }
            walks += 1;
            if walks > GRIDPATH_PULL_WALKS {
                return None;
            }
            if leg(cur, p) {
                picked = Some(k);
                break;
            }
        }
        let k = picked?;
        out.push(pt(k));
        if k == last {
            break;
        }
        if out.len() >= GRIDPATH_MAX_WAYPOINTS {
            return None;
        }
        cur = pt(k);
        at = Some(k);
    }
    let goal = *out.last()?;
    Some(Via::new(anchor, &out[..out.len() - 1], goal, margin))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel_grid::{CorridorReach, UNKNOWN};

    const BAND: Option<(f32, f32)> = Some((1.0, 3.5));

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

    fn wall(g: &mut VoxelGrid, x: [usize; 2], y: [usize; 2], s: u8) {
        let (_, _, dz) = g.dims();
        for xx in x[0]..=x[1] {
            for yy in y[0]..=y[1] {
                for z in 0..dz {
                    g.set_voxel(xx, yy, z, s);
                }
            }
        }
    }

    fn rule() -> CorridorPolicy {
        CorridorPolicy::dilated(2, 2.0)
    }

    fn query<'a>(g: &'a VoxelGrid, blocks: &'a [[i32; 3]]) -> Query<'a> {
        Query {
            grid: g,
            rule: rule(),
            margin: CorridorPolicy::dilated(3, 2.0),
            flight_band: BAND,
            blocks,
        }
    }

    fn c(x: i32, y: i32, z: i32) -> [f32; 3] {
        [
            (x as f32 + 0.5) * 0.2,
            (y as f32 + 0.5) * 0.2,
            (z as f32 + 0.5) * 0.2,
        ]
    }

    fn legs(anchor: [f32; 3], via: &Via, goal: [f32; 3]) -> Vec<([f32; 3], [f32; 3])> {
        let mut pts = vec![anchor];
        pts.extend_from_slice(via.points());
        pts.push(goal);
        pts.windows(2).map(|w| (w[0], w[1])).collect()
    }

    fn leg_observed(g: &VoxelGrid, a: [f32; 3], b: [f32; 3]) -> bool {
        let n = ((dist3(a, b) / 0.02).ceil() as usize).max(1);
        (0..=n).all(|k| {
            let t = k as f32 / n as f32;
            let p = [0, 1, 2].map(|i| a[i] + (b[i] - a[i]) * t);
            g.get_voxel_world(p.map(|v| (v / 0.2).floor() as i32)) == Some(FREE)
        })
    }

    fn l_world() -> (VoxelGrid, [f32; 3], [f32; 3]) {
        let mut g = free_world([60, 60, 20]);
        wall(&mut g, [0, 43], [16, 59], OCCUPIED);
        (g, c(5, 7, 11), c(52, 52, 11))
    }

    #[test]
    fn test_gridpath_l_shaped_approach_found_and_every_leg_clears_the_pilot_rule() {
        let (g, anchor, goal) = l_world();
        assert!(
            !g.corridor_clear(anchor, goal, rule()),
            "premise: no straight hop"
        );
        let p = find(&query(&g, &[]), &[anchor], &[goal], |_| true).expect("a path");
        assert_eq!((p.anchor, p.target), (0, 0));
        assert!(!p.via.is_empty() && p.via.points().len() < GRIDPATH_MAX_WAYPOINTS);
        let mut sum = 0.0;
        for (a, b) in legs(anchor, &p.via, goal) {
            assert!(
                g.corridor_clear(a, b, rule()),
                "the pilot's rule: {a:?} → {b:?}"
            );
            assert!(g.corridor_clear_free_core(a, b, rule(), &[]));
            sum += dist3(a, b);
        }
        assert!((sum - p.via.metres).abs() < 1e-3);
        // The L: east 9.4 m then north 9.0 m; the pull cuts the corner.
        assert!(p.via.metres >= dist3(anchor, goal) && p.via.metres <= 9.4 + 9.0 + 0.5);
        for &w in p.via.points() {
            let cw = w.map(|v| (v / 0.2).floor() as i32);
            assert_eq!(g.get_voxel_world(cw), Some(FREE));
            assert!((1.0..=3.5).contains(&w[2]));
            assert!(!g.occupied_within(cw, 2, CorridorReach::Window));
        }
        assert_eq!(find(&query(&g, &[]), &[anchor], &[goal], |_| true), Some(p));
    }

    #[test]
    fn test_gridpath_never_crosses_unobserved_cells() {
        let (mut g, anchor, goal) = l_world();
        wall(&mut g, [40, 59], [0, 15], UNKNOWN);
        assert!(find(&query(&g, &[]), &[anchor], &[goal], |_| true).is_none());
        let mut g = free_world([60, 60, 20]);
        wall(&mut g, [20, 39], [0, 39], UNKNOWN);
        let (anchor, goal) = (c(5, 10, 11), c(55, 10, 11));
        assert!(
            g.corridor_clear(anchor, goal, rule()),
            "premise: transparent"
        );
        let p = find(&query(&g, &[]), &[anchor], &[goal], |_| true).expect("the detour");
        assert!(
            !p.via.is_empty(),
            "the straight leg crosses UNKNOWN: waypoints"
        );
        for (a, b) in legs(anchor, &p.via, goal) {
            assert!(
                g.corridor_clear_free_core(a, b, rule(), &[]),
                "{a:?} → {b:?}"
            );
            assert!(leg_observed(&g, a, b), "observed FREE: {a:?} → {b:?}");
        }
        assert!(p.via.points().iter().all(|w| w[1] > 8.0), "{:?}", p.via);
    }

    #[test]
    fn test_gridpath_gap_width_and_the_margin_tier() {
        for (gap, want) in [(4usize, None), (5, Some(false)), (9, Some(true))] {
            let mut g = free_world([60, 60, 20]);
            wall(&mut g, [0, 27], [30, 30], OCCUPIED);
            wall(&mut g, [28 + gap, 59], [30, 30], OCCUPIED);
            let (anchor, goal) = (c(10, 10, 11), c(30, 45, 11));
            assert!(
                !g.corridor_clear(anchor, goal, rule()),
                "premise: gap {gap}"
            );
            let p = find(&query(&g, &[]), &[anchor], &[goal], |_| true);
            assert_eq!(p.map(|p| p.via.margin), want, "gap {gap}");
            if let Some(p) = p {
                let pol = if p.via.margin {
                    CorridorPolicy::dilated(3, 2.0)
                } else {
                    rule()
                };
                for (a, b) in legs(anchor, &p.via, goal) {
                    assert!(g.corridor_clear(a, b, pol), "gap {gap}: {a:?} → {b:?}");
                }
            }
        }
    }

    #[test]
    fn test_gridpath_never_cuts_a_corner() {
        for gap in [false, true] {
            let mut g = free_world([40, 40, 20]);
            wall(&mut g, [0, 19], [20, 20], OCCUPIED);
            wall(&mut g, [20, 39], [19, 19], OCCUPIED);
            if gap {
                wall(&mut g, [2, 3], [20, 20], FREE);
            }
            let r0 = CorridorPolicy::dilated(0, 0.0);
            let q0 = Query {
                grid: &g,
                rule: r0,
                margin: r0,
                flight_band: BAND,
                blocks: &[],
            };
            let (anchor, goal) = (c(19, 10, 11), c(20, 30, 11));
            let p = find(&q0, &[anchor], &[goal], |_| true);
            assert_eq!(p.is_some(), gap, "gap {gap}");
            if let Some(p) = p {
                for (a, b) in legs(anchor, &p.via, goal) {
                    assert!(g.corridor_clear(a, b, r0), "{a:?} → {b:?}");
                }
                assert!(p.via.points().iter().any(|w| w[0] < 1.0), "{:?}", p.via);
            }
            assert!(find(&query(&g, &[]), &[anchor], &[goal], |_| true).is_none());
        }
    }

    #[test]
    fn test_gridpath_at_most_three_waypoints() {
        let mut g = free_world([60, 60, 20]);
        wall(&mut g, [0, 59], [0, 59], OCCUPIED);
        wall(&mut g, [5, 19], [5, 54], FREE);
        wall(&mut g, [5, 54], [40, 54], FREE);
        wall(&mut g, [40, 54], [5, 54], FREE);
        let (anchor, goal) = (c(12, 8, 11), c(47, 8, 11));
        let p = find(&query(&g, &[]), &[anchor], &[goal], |_| true).expect("the U");
        assert!(p.via.points().len() < GRIDPATH_MAX_WAYPOINTS, "{:?}", p.via);
        let mut g = free_world([80, 60, 20]);
        wall(&mut g, [0, 79], [0, 59], OCCUPIED);
        wall(&mut g, [5, 19], [5, 54], FREE);
        wall(&mut g, [5, 39], [40, 54], FREE);
        wall(&mut g, [25, 39], [5, 54], FREE);
        wall(&mut g, [25, 74], [5, 19], FREE);
        wall(&mut g, [60, 74], [5, 54], FREE);
        let (anchor, goal) = (c(12, 8, 11), c(67, 50, 11));
        assert!(find(&query(&g, &[]), &[anchor], &[goal], |_| true).is_none());
        let goal = c(67, 12, 11);
        assert!(find(&query(&g, &[]), &[anchor], &[goal], |_| true).is_none());
        let p = find(&query(&g, &[]), &[c(12, 47, 11)], &[goal], |_| true).expect("two turns");
        assert_eq!(p.via.points().len(), GRIDPATH_VIA_MAX, "{:?}", p.via);
    }

    #[test]
    fn test_gridpath_reads_the_remembered_map_beyond_the_window() {
        let mut g = VoxelGrid::new(40, 40, 20, 0.2);
        g.set_origin(0.0, 0.0, 0.0);
        g.enable_world_memory();
        wall(&mut g, [0, 39], [0, 39], FREE);
        g.recenter(10.0, 4.0, 2.0);
        wall(&mut g, [0, 39], [0, 39], FREE);
        wall(&mut g, [0, 29], [16, 39], OCCUPIED);
        g.recenter(4.0, 4.0, 2.0);
        let (anchor, goal) = (c(5, 7, 11), c(66, 30, 11));
        assert_eq!(g.get_voxel_world([66, 30, 11]), None);
        assert_eq!(g.remembered_state([66, 30, 11]), Some(FREE));
        let window = find(&query(&g, &[]), &[anchor], &[goal], |_| true);
        assert!(window.is_none(), "window reach: no answer beyond it");
        let routing = Query {
            rule: rule().remembered(),
            margin: CorridorPolicy::dilated(3, 2.0).remembered(),
            ..query(&g, &[])
        };
        let p = find(&routing, &[anchor], &[goal], |_| true).expect("through memory");
        for (a, b) in legs(anchor, &p.via, goal) {
            assert!(g.corridor_clear(a, b, rule().remembered()), "{a:?} → {b:?}");
        }
    }

    #[test]
    fn test_gridpath_target_layer_out_of_band_is_never_searched() {
        let (g, anchor, _) = l_world();
        assert!(find(&query(&g, &[]), &[anchor], &[c(52, 52, 18)], |_| true).is_none());
        assert!(find(&query(&g, &[]), &[anchor], &[c(52, 52, 17)], |_| true).is_some());
    }

    #[test]
    fn test_gridpath_reads_ban_cells_occupied_and_keeps_waypoints_out() {
        let (g, anchor, goal) = l_world();
        let free = find(&query(&g, &[]), &[anchor], &[goal], |_| true).expect("a path");
        let blocks: Vec<[i32; 3]> = (44..60).map(|x| [x, 20, 11]).collect();
        assert!(find(&query(&g, &blocks), &[anchor], &[goal], |_| true).is_none());
        let mut g2 = free_world([60, 60, 20]);
        wall(&mut g2, [0, 59], [30, 30], OCCUPIED);
        wall(&mut g2, [5, 17], [30, 30], FREE);
        wall(&mut g2, [45, 57], [30, 30], FREE);
        let (a2, goal2) = (c(10, 10, 11), c(12, 50, 11));
        let near = find(&query(&g2, &[]), &[a2], &[goal2], |_| true).expect("the near gap");
        assert!(
            near.via.points().iter().all(|w| w[0] < 4.0),
            "{:?}",
            near.via
        );
        let seal: Vec<[i32; 3]> = (5..18).map(|x| [x, 30, 11]).collect();
        let far = find(&query(&g2, &seal), &[a2], &[goal2], |_| true).expect("the far gap");
        assert!(far.via.points().iter().any(|w| w[0] > 8.0), "{:?}", far.via);
        for (a, b) in legs(a2, &far.via, goal2) {
            assert!(
                g2.corridor_clear_free_core(a, b, rule(), &seal),
                "{a:?} → {b:?}"
            );
        }
        let w0 = free.via.points()[0];
        let keep = |p: [f32; 3]| dist3(p, w0) > 1.0;
        if let Some(p) = find(&query(&g, &[]), &[anchor], &[goal], keep) {
            assert!(p.via.points().iter().all(|&w| keep(w)), "{:?}", p.via);
        }
    }

    #[test]
    fn test_gridpath_joins_the_anchor_nearest_by_grid_path() {
        let (g, _, goal) = l_world();
        let behind = c(40, 52, 11);
        let along = c(52, 10, 11);
        let p = find(&query(&g, &[]), &[behind, along], &[goal], |_| true).expect("a path");
        assert_eq!(p.anchor, 1);
        let mut g2 = free_world([200, 60, 20]);
        wall(&mut g2, [0, 199], [30, 30], OCCUPIED);
        assert!(
            find(&query(&g2, &[]), &[c(190, 10, 11)], &[c(5, 50, 11)], |_| {
                true
            })
            .is_none()
        );
    }

    #[test]
    fn test_gridpath_separable_shell_test_equals_the_cube() {
        use crate::sampler::Pcg32;
        let mut rng = Pcg32::new(0x6E1D_0011);
        let mut r = |n: u32| rng.next_u32() % n;
        let (mut seen2, mut seen3) = (0, 0);
        for _ in 0..40 {
            let mut g = free_world([40, 40, 24]);
            for _ in 0..(20 + r(60)) {
                let v = [r(40) as usize, r(40) as usize, (6 + r(12)) as usize];
                g.set_voxel(v[0], v[1], v[2], OCCUPIED);
            }
            let (ux, uy) = (r(34) as usize, r(34) as usize);
            for x in ux..ux + 5 {
                for y in uy..uy + 5 {
                    g.set_voxel(x, y, 11, UNKNOWN);
                }
            }
            let blocks: Vec<[i32; 3]> = (0..r(4))
                .map(|_| [r(40) as i32, r(40) as i32, 9 + r(5) as i32])
                .collect();
            let q = query(&g, &blocks);
            let ctx = Ctx {
                q: &q,
                read: g.reach_reader(q.rule.reach),
                r: 2,
                m: 3,
                work: std::cell::Cell::new(0),
                legs: Legs::FinalApproach,
                targets: &[],
            };
            let z = 11;
            let mut layer = Layer::new(z, 0, 0, 40, 40);
            let mut cells: Vec<(i32, i32)> =
                (0..40).flat_map(|x| (0..40).map(move |y| (x, y))).collect();
            for i in (1..cells.len()).rev() {
                cells.swap(i, r(i as u32 + 1) as usize);
            }
            let occ = |c: [i32; 3]| (ctx.read)(c) == OCCUPIED || blocks.contains(&c);
            let within = |x: i32, y: i32, k: i32| {
                (-k..=k)
                    .any(|dx| (-k..=k).any(|dy| (-k..=k).any(|dz| occ([x + dx, y + dy, z + dz]))))
            };
            for (x, y) in cells {
                let border = !(3..37).contains(&x) || !(3..37).contains(&y);
                let unfree = (ctx.read)([x, y, z]) != FREE || blocks.contains(&[x, y, z]);
                let want = if border || unfree || within(x, y, 2) {
                    1
                } else if within(x, y, 3) {
                    2
                } else {
                    3
                };
                assert_eq!(layer.class(&ctx, x, y), want, "({x}, {y})");
                seen2 += usize::from(want == 2);
                seen3 += usize::from(want == 3);
            }
        }
        assert!(
            seen2 > 1000 && seen3 > 1000,
            "non-vacuous: {seen2} / {seen3}"
        );
    }

    #[test]
    fn test_gridpath_a_budgeted_cache_defers_after_its_budget_never_its_first_clusters_search() {
        let (g, anchor, goal) = l_world();
        let q = query(&g, &[]);
        let run = |cache: &mut Cache| find_cached(&q, &[anchor], &[goal], |_| true, cache);
        let mut free = Cache::default();
        for _ in 0..4 {
            assert!(matches!(run(&mut free), Outcome::Found(_)));
        }
        let unit = {
            let mut c = Cache::budgeted(u64::MAX);
            assert!(matches!(run(&mut c), Outcome::Found(_)));
            c.spent()
        };
        let again = {
            let mut c = Cache::budgeted(u64::MAX);
            let _ = run(&mut c);
            c.spent()
        };
        assert_eq!(unit, again, "deterministic work");
        assert!(unit > 100, "non-vacuous: {unit} units");
        let mut one = Cache::budgeted(1);
        one.end_cluster();
        assert!(
            matches!(run(&mut one), Outcome::Found(_)),
            "the first always runs"
        );
        assert!(
            matches!(run(&mut one), Outcome::Found(_)),
            "so does every search of the first searching cluster"
        );
        one.end_cluster();
        let spent = one.spent();
        assert_eq!(run(&mut one), Outcome::Deferred);
        assert_eq!(one.spent(), spent, "a deferral spends nothing");
        assert_eq!(
            find_cached(&q, &[anchor], &[c(52, 52, 18)], |_| true, &mut one),
            Outcome::NoPath,
            "a cost-free verdict is still answered"
        );
        let mut fits = Cache::budgeted(unit + 1);
        assert!(matches!(run(&mut fits), Outcome::Found(_)));
        fits.end_cluster();
        assert!(
            matches!(run(&mut fits), Outcome::Found(_)),
            "the budget not yet spent"
        );
        assert_eq!(run(&mut fits), Outcome::Deferred);
        assert!(matches!(run(&mut Cache::default()), Outcome::Found(_)));
    }

    #[test]
    fn test_gridpath_cost_per_call() {
        gp_cost();
    }

    /// Run with `--release -- --ignored`: the 5 ms bound holds only in release.
    #[test]
    #[ignore]
    fn test_gridpath_release_cost_per_call() {
        gp_cost();
    }

    fn gp_cost() {
        let mut g = free_world([140, 140, 20]);
        for k in 0..4 {
            let x = 30 + 20 * k;
            if k % 2 == 0 {
                wall(&mut g, [x, x], [0, 110], OCCUPIED);
            } else {
                wall(&mut g, [x, x], [30, 139], OCCUPIED);
            }
        }
        let goal = c(60, 70, 11);
        let targets: Vec<[f32; 3]> = (0..12)
            .map(|k| c(56 + k % 4 * 2, 66 + k / 4 * 2, 11))
            .collect();
        let mut tg = vec![goal];
        tg.extend(targets);
        let anchors = [c(12, 12, 11), c(130, 130, 11)];
        // Best of 5: the search is deterministic, so the minimum drops preemption noise.
        let ms = (0..5)
            .map(|_| {
                let t0 = std::time::Instant::now();
                let _ = find(&query(&g, &[]), &anchors, &tg, |_| true);
                t0.elapsed().as_secs_f64() * 1e3
            })
            .fold(f64::INFINITY, f64::min);
        let bound = if cfg!(debug_assertions) { 500.0 } else { 5.0 };
        assert!(ms <= bound, "{ms:.2} ms > {bound} ms");
    }

    #[test]
    fn test_gridpath_the_shared_cache_never_changes_an_answer() {
        use crate::sampler::Pcg32;
        let mut rng = Pcg32::new(0x6E1D_0010);
        let mut r = |lo: i32, hi: i32| lo + (rng.next_u32() % (hi - lo + 1) as u32) as i32;
        let (mut found, mut missed, mut grown, mut reused) = (0, 0, 0, 0);
        for _ in 0..120 {
            let mut g = free_world([90, 90, 24]);
            for _ in 0..r(3, 10) {
                let (x, y) = (r(0, 86), r(0, 86));
                if r(0, 1) == 0 {
                    let len = r(4, 50);
                    if r(0, 1) == 0 {
                        wall(
                            &mut g,
                            [x as usize, (x + len).min(89) as usize],
                            [y as usize, y as usize],
                            OCCUPIED,
                        );
                    } else {
                        wall(
                            &mut g,
                            [x as usize, x as usize],
                            [y as usize, (y + len).min(89) as usize],
                            OCCUPIED,
                        );
                    }
                } else {
                    wall(
                        &mut g,
                        [x as usize, (x + 2) as usize],
                        [y as usize, (y + 2) as usize],
                        OCCUPIED,
                    );
                }
            }
            let (ux, uy) = (r(0, 80), r(0, 80));
            wall(
                &mut g,
                [ux as usize, (ux + 8) as usize],
                [uy as usize, (uy + 8) as usize],
                UNKNOWN,
            );
            let q = query(&g, &[]);
            let mut cache = Cache::default();
            let layers: Vec<i32> = (0..r(2, 3)).map(|_| r(6, 16)).collect();
            for _ in 0..12 {
                let anchors: Vec<[f32; 3]> = (0..r(1, 5))
                    .map(|_| c(r(2, 87), r(2, 87), r(6, 16)))
                    .collect();
                let (tx, ty) = (r(4, 85), r(4, 85));
                let tz = layers[r(0, layers.len() as i32 - 1) as usize];
                let targets: Vec<[f32; 3]> = (0..r(1, 6))
                    .map(|k| c(tx + k % 3 * r(1, 4), ty + k / 3 * r(1, 4), tz))
                    .collect();
                let before = cache
                    .layers
                    .iter()
                    .find(|l| l.z == tz)
                    .map(|l| (l.x0, l.y0, l.w, l.h));
                let fresh = find(&q, &anchors, &targets, |_| true);
                let shared = find_cached(&q, &anchors, &targets, |_| true, &mut cache);
                assert_eq!(shared.found(), fresh);
                assert_ne!(
                    shared,
                    Outcome::Deferred,
                    "an unbudgeted cache never defers"
                );
                let after = cache.layers.first().map(|l| (l.x0, l.y0, l.w, l.h));
                match before {
                    Some(b) if Some(b) == after => reused += 1,
                    Some(_) => grown += 1,
                    None => {}
                }
                if fresh.is_some() {
                    found += 1;
                } else {
                    missed += 1;
                }
            }
        }
        assert!(
            found >= 50 && missed >= 50 && grown >= 50 && reused >= 50,
            "non-vacuous: {found} found, {missed} missed, {grown} grown, {reused} reused"
        );
    }

    /// Mirrors `leg_verified` in graph.rs: the leg observed clear both ways.
    fn crumb_join(g: &VoxelGrid, a: [f32; 3], b: [f32; 3], pol: CorridorPolicy) -> bool {
        g.corridor_clear_observed(a, b, pol) && g.corridor_clear_observed(b, a, pol)
    }

    #[test]
    fn test_chain_bridge_mode_joins_round_the_corner_to_the_node_itself() {
        let (g, _, _) = l_world();
        let (a, n) = ([1.07_f32, 1.52, 2.21], [10.43_f32, 10.37, 2.27]);
        assert!(!crumb_join(&g, a, n, rule()), "premise: no straight leg");
        let q = query(&g, &[]);
        let via = find_chain_bridge(&q, a, n, |_| true).expect("a bridge");
        assert!(
            !via.is_empty() && via.points().len() <= GRIDPATH_VIA_MAX,
            "{via:?}"
        );
        assert!(via.margin, "the margin tier: the L is wide");
        let pol = CorridorPolicy::dilated(3, 2.0);
        let mut pts = vec![a];
        pts.extend_from_slice(via.points());
        pts.push(n);
        assert!(pts.len() - 1 <= GRIDPATH_MAX_WAYPOINTS);
        let mut sum = 0.0;
        for w in pts.windows(2) {
            assert!(crumb_join(&g, w[0], w[1], pol), "{:?} → {:?}", w[0], w[1]);
            assert!(crumb_join(&g, w[0], w[1], rule()), "R + 1 implies R");
            sum += dist3(w[0], w[1]);
        }
        assert!(
            (sum - via.metres).abs() < 1e-3,
            "to N itself: {sum} vs {}",
            via.metres
        );
        for &w in via.points() {
            let cw = w.map(|v| (v / 0.2).floor() as i32);
            assert_eq!(g.get_voxel_world(cw), Some(FREE));
            assert!((1.0..=3.5).contains(&w[2]));
            assert!(!g.occupied_within(cw, 2, CorridorReach::Window));
        }
        let fa = find(&q, &[a], &[n], |_| true).expect("the final approach");
        let centre = n.map(|v| ((v / 0.2).floor() + 0.5) * 0.2);
        let mut fpts = vec![a];
        fpts.extend_from_slice(fa.via.points());
        fpts.push(centre);
        let fsum: f32 = fpts.windows(2).map(|w| dist3(w[0], w[1])).sum();
        assert!(
            (fsum - fa.via.metres).abs() < 1e-3 && (fsum - sum).abs() > 1e-3,
            "the final approach ends at the cell's centre: {fsum} vs {sum}"
        );
        assert_eq!(
            find_chain_bridge(&q, a, n, |_| true),
            Some(via),
            "deterministic"
        );
    }

    #[test]
    fn test_chain_bridge_mode_needs_every_cell_a_leg_reads_observed() {
        for jambs in [UNKNOWN, FREE] {
            let mut g = free_world([60, 60, 20]);
            wall(&mut g, [0, 26], [30, 30], OCCUPIED);
            wall(&mut g, [34, 59], [30, 30], OCCUPIED);
            wall(&mut g, [27, 28], [30, 30], jambs);
            wall(&mut g, [32, 33], [30, 30], jambs);
            let (a, n) = (c(30, 10, 11), c(30, 50, 11));
            let q = query(&g, &[]);
            assert!(
                find(&q, &[a], &[n], |_| true).is_some(),
                "jambs {jambs}: the final approach"
            );
            assert!(jambs == FREE || !crumb_join(&g, a, n, rule()), "premise");
            let b = find_chain_bridge(&q, a, n, |_| true);
            assert_eq!(b.is_some(), jambs == FREE, "jambs {jambs}: {b:?}");
        }
    }

    #[test]
    fn test_chain_bridge_mode_walks_every_leg_both_ways() {
        let mut g = free_world([60, 60, 20]);
        g.set_voxel(10, 8, 11, OCCUPIED);
        let (a, n) = (c(10, 10, 11), c(10, 50, 11));
        assert!(
            g.corridor_clear_observed(a, n, rule()) && !g.corridor_clear_observed(n, a, rule()),
            "premise: one way only"
        );
        let q = query(&g, &[]);
        assert!(find(&q, &[a], &[n], |_| true).is_some(), "one way: found");
        assert_eq!(
            find_chain_bridge(&q, a, n, |_| true),
            None,
            "both ways: none"
        );
    }

    #[test]
    fn test_chain_bridge_mode_keeps_the_leg_budget_and_the_waypoint_rule() {
        let mut g = free_world([80, 60, 20]);
        wall(&mut g, [0, 79], [0, 59], OCCUPIED);
        wall(&mut g, [5, 19], [5, 54], FREE);
        wall(&mut g, [5, 39], [40, 54], FREE);
        wall(&mut g, [25, 39], [5, 54], FREE);
        wall(&mut g, [25, 74], [5, 19], FREE);
        wall(&mut g, [60, 74], [5, 54], FREE);
        let n = c(67, 12, 11);
        let q = query(&g, &[]);
        assert_eq!(
            find_chain_bridge(&q, c(12, 8, 11), n, |_| true),
            None,
            "four legs"
        );
        let a = c(12, 47, 11);
        let via = find_chain_bridge(&q, a, n, |_| true).expect("three legs");
        assert_eq!(via.points().len(), GRIDPATH_VIA_MAX, "{via:?}");
        let pol = if via.margin {
            CorridorPolicy::dilated(3, 2.0)
        } else {
            rule()
        };
        let mut pts = vec![a];
        pts.extend_from_slice(via.points());
        pts.push(n);
        assert!(pts.windows(2).all(|w| crumb_join(&g, w[0], w[1], pol)));
        let first = via.points()[0];
        assert_eq!(
            find_chain_bridge(&q, a, n, |w| w != first),
            None,
            "its first waypoint refused"
        );
    }
}
