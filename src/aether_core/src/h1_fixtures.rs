// SPDX-License-Identifier: Apache-2.0
// Test-only loader for the recorded flight-replay fixtures; it verifies their checksums.
// Fixture coordinates are in the map (odom) frame.

use serde_json::Value;

use crate::frontier::FrontierSet;
use crate::graph::{NodeId, TopologicalGraph};
use crate::voxel_grid::{VoxelGrid, EVIDENCE_SOLID, FREE, OCCUPIED, UNKNOWN};

pub(crate) const SCHEMA: &str = "aether-h1-fixture/2";

pub(crate) const H1_BAND: (f32, f32) = (1.0, 3.5);
pub(crate) const H1_CLUSTER_MIN: usize = 25;
pub(crate) const H1_SPLIT_XY: f32 = 3.0;

pub(crate) const FIXTURES: [&str; 7] = [
    "r1_graph",
    "r1_r003",
    "r1_hub_east_seq",
    "r2_n0_track",
    "r2_flips",
    "r2_retired",
    "r2_hub_west_seq",
];

pub(crate) const H1B_FIXTURES: [&str; 1] = ["h1b_r1_gmin_tail"];

pub(crate) const H1B_GRID_FIXTURES: [&str; 10] = [
    "h1b_r1_node2_leg",
    "h1b_r2_goal_leg",
    "h1b_r2_obstacle18_train",
    "h1b_r1_rstart",
    "h1b_r2_rstart",
    "h1b_r1_grefb",
    "h1b_r2_adopt",
    "h1b_r2_adopt_final_hop",
    "h1b_r1_turnstop",
    "h1bp_r2_turnstop",
];

pub(crate) const H1_VIEW_FIXTURES: [&str; 6] = [
    "h1bpp_r2_view",
    "h1bpp_r1_view",
    "h1bp_r1_view",
    "h1bp_r2_view",
    "h1b_r2_view",
    "h1bpp_r1_dwell",
];

pub(crate) const H1_UNOBS_FIXTURES: [&str; 2] = ["h1b_r1_unobs", "h1bp_r1_unobs"];

pub(crate) const H2_HOLD_FIXTURES: [&str; 2] = ["h2r2_hold_324", "h2r2_hold_679"];

pub(crate) const H2_GRIDPATH_FIXTURES: [&str; 2] = ["h2r1_gridpath", "h2r2_gridpath"];

pub(crate) const H2B_VIS_FIXTURES: [&str; 3] =
    ["h2b_r1_vis", "h2b_r1_vis_dwell", "h2b_r2_vis_dwell"];

pub(crate) const H2B_RESELECT_FIXTURES: [&str; 2] = ["h2b_r1_reselect", "h2b_r2_reselect"];

pub(crate) const H2C_RESELECT_FIXTURES: [&str; 2] = ["h2c_r1_reselect", "h2c_r2_reselect"];

pub(crate) const H2C_GEXIT_FIXTURES: [&str; 2] = ["h2c_r1_gexit", "h2c_r2_gexit"];

pub(crate) const H2D_SKIN_FIXTURES: [&str; 2] = ["h2d_r1_skin", "h2d_r1_skin986"];

pub(crate) const H2C_SKIN_NEG_FIXTURES: [&str; 2] = ["h2c_r2_skin1044", "h2c_r2_skin1045"];

pub(crate) const H2D_CHAIN_FIXTURES: [&str; 1] = ["h2d_r2_chain"];

pub(crate) const H2B_SLICE_FIXTURES: [&str; 1] = ["h2b_r2_slice"];

fn fixture_path(name: &str) -> String {
    format!(
        "{}/tests/fixtures/h1/{}.json",
        env!("CARGO_MANIFEST_DIR"),
        name
    )
}

pub(crate) fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// How OCCUPIED fixture cells get evidence: a published grid carries none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EvidencePolicy {
    None,
    AllSolid,
    /// Solid only if OCCUPIED on this grid and on the n-1 grids before it.
    ConsecutiveOcc(u16),
}

#[derive(Clone, Debug)]
pub(crate) struct FixtureGrid {
    pub(crate) label: String,
    pub(crate) bag_index: u32,
    pub(crate) t_rel: f64,
    pub(crate) origin_voxel: [i32; 3],
    pub(crate) roi_lo: [i32; 3],
    pub(crate) roi_hi: [i32; 3],
    /// ROI states (UNKNOWN / FREE / OCCUPIED), z outer, y, x inner.
    pub(crate) states: Vec<u8>,
    pub(crate) checksum: u64,
}

impl FixtureGrid {
    pub(crate) fn roi_dims(&self) -> [usize; 3] {
        [
            (self.roi_hi[0] - self.roi_lo[0] + 1) as usize,
            (self.roi_hi[1] - self.roi_lo[1] + 1) as usize,
            (self.roi_hi[2] - self.roi_lo[2] + 1) as usize,
        ]
    }

    pub(crate) fn roi_voxel(&self, i: usize) -> [i32; 3] {
        let d = self.roi_dims();
        [
            self.roi_lo[0] + (i % d[0]) as i32,
            self.roi_lo[1] + ((i / d[0]) % d[1]) as i32,
            self.roi_lo[2] + (i / (d[0] * d[1])) as i32,
        ]
    }

    pub(crate) fn in_window(&self, gv: [i32; 3], dims: [usize; 3]) -> bool {
        (0..3)
            .all(|a| gv[a] >= self.origin_voxel[a] && gv[a] < self.origin_voxel[a] + dims[a] as i32)
    }

    pub(crate) fn state_at(&self, gv: [i32; 3]) -> Option<u8> {
        if (0..3).any(|a| gv[a] < self.roi_lo[a] || gv[a] > self.roi_hi[a]) {
            return None;
        }
        let d = self.roi_dims();
        let x = (gv[0] - self.roi_lo[0]) as usize;
        let y = (gv[1] - self.roi_lo[1]) as usize;
        let z = (gv[2] - self.roi_lo[2]) as usize;
        Some(self.states[z * d[1] * d[0] + y * d[0] + x])
    }

    pub(crate) fn occupied(&self) -> Vec<[i32; 3]> {
        self.states
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s == OCCUPIED)
            .map(|(i, _)| self.roi_voxel(i))
            .collect()
    }

    pub(crate) fn to_voxel_grid(&self, dims: [usize; 3], res: f32) -> VoxelGrid {
        self.to_voxel_grid_with(dims, res, EvidencePolicy::None, None)
    }

    pub(crate) fn to_voxel_grid_with(
        &self,
        dims: [usize; 3],
        res: f32,
        policy: EvidencePolicy,
        occ_run: Option<&[u16]>,
    ) -> VoxelGrid {
        if let EvidencePolicy::ConsecutiveOcc(_) = policy {
            assert_eq!(
                occ_run.map(<[u16]>::len),
                Some(self.states.len()),
                "{}: ConsecutiveOcc needs the per-cell run lengths",
                self.label
            );
        }
        let mut g = VoxelGrid::new(dims[0], dims[1], dims[2], res);
        g.set_origin(
            self.origin_voxel[0] as f32 * res,
            self.origin_voxel[1] as f32 * res,
            self.origin_voxel[2] as f32 * res,
        );
        for (i, &s) in self.states.iter().enumerate() {
            if s == UNKNOWN {
                continue;
            }
            let gv = self.roi_voxel(i);
            if !self.in_window(gv, dims) {
                continue;
            }
            let (ix, iy, iz) = (
                (gv[0] - self.origin_voxel[0]) as usize,
                (gv[1] - self.origin_voxel[1]) as usize,
                (gv[2] - self.origin_voxel[2]) as usize,
            );
            g.set_voxel(ix, iy, iz, s);
            if s == OCCUPIED {
                let solid = match policy {
                    EvidencePolicy::None => false,
                    EvidencePolicy::AllSolid => true,
                    EvidencePolicy::ConsecutiveOcc(n) => {
                        occ_run.expect("checked above")[i] >= n.max(1)
                    }
                };
                if solid {
                    g.set_evidence(ix, iy, iz, EVIDENCE_SOLID);
                }
            }
        }
        g
    }
}

pub(crate) fn grid_checksum(origin: [i32; 3], lo: [i32; 3], hi: [i32; 3], states: &[u8]) -> u64 {
    let mut buf: Vec<u8> = Vec::with_capacity(37 + states.len());
    buf.push(b'G');
    for v in origin.iter().chain(lo.iter()).chain(hi.iter()) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(states);
    fnv1a64(&buf)
}

/// Run-length decode ('U'/'F'/'O' + count; '.' = unchanged from `base`).
pub(crate) fn decode_rle(s: &str, n: usize, base: Option<&[u8]>) -> Result<Vec<u8>, String> {
    let mut out = match base {
        Some(b) if b.len() == n => b.to_vec(),
        Some(b) => return Err(format!("delta base has {} cells, ROI has {}", b.len(), n)),
        None => vec![UNKNOWN; n],
    };
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut pos = 0usize;
    while i < bytes.len() {
        let ch = bytes[i];
        i += 1;
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        let count: usize = s[start..i]
            .parse()
            .map_err(|_| format!("bad run length after {:?} at byte {}", ch as char, start))?;
        if pos + count > n {
            return Err(format!("runs overflow the ROI ({} > {})", pos + count, n));
        }
        let state = match ch {
            b'U' => Some(UNKNOWN),
            b'F' => Some(FREE),
            b'O' => Some(OCCUPIED),
            b'.' if base.is_some() => None,
            _ => return Err(format!("bad state char {:?}", ch as char)),
        };
        if let Some(st) = state {
            out[pos..pos + count].fill(st);
        }
        pos += count;
    }
    if pos != n {
        return Err(format!("runs cover {} of {} ROI cells", pos, n));
    }
    Ok(out)
}

pub(crate) fn encode_rle(states: &[u8]) -> String {
    let mut out = String::new();
    let mut i = 0;
    while i < states.len() {
        let mut j = i;
        while j < states.len() && states[j] == states[i] {
            j += 1;
        }
        let ch = match states[i] {
            UNKNOWN => 'U',
            FREE => 'F',
            _ => 'O',
        };
        out.push(ch);
        out.push_str(&(j - i).to_string());
        i = j;
    }
    out
}

#[derive(Clone, Debug)]
pub(crate) struct FixtureCycle {
    pub(crate) line: u32,
    pub(crate) t_rel: f64,
    pub(crate) mode: char,
    pub(crate) pos: [f32; 3],
    pub(crate) target: [f32; 3],
    pub(crate) yaw: f32,
    pub(crate) gain: u32,
    pub(crate) streak: u32,
    pub(crate) committed: Option<f64>,
    pub(crate) pub_rel: Option<f64>,
    /// Target header stamp (sim s), set at publish: later than the cycle's cloud stamp.
    pub(crate) t_sim: Option<f64>,
    /// Drone heading (rad, ENU) from the odom sample nearest the publish.
    pub(crate) odom_yaw: Option<f32>,
    pub(crate) odom_pos: Option<[f32; 3]>,
}

#[derive(Clone, Debug)]
pub(crate) struct FixtureNode {
    pub(crate) id: NodeId,
    pub(crate) pos: [f32; 3],
    pub(crate) line: u32,
    pub(crate) t_rel: f64,
    pub(crate) grid: String,
}

#[derive(Clone, Debug)]
pub(crate) struct FixtureGraph {
    pub(crate) node_spacing: f32,
    pub(crate) edge_max_length: f32,
    pub(crate) flight_band: (f32, f32),
    pub(crate) nodes: Vec<FixtureNode>,
    pub(crate) edges: Vec<(NodeId, NodeId)>,
}

#[derive(Clone, Debug)]
pub(crate) struct ClusterFact {
    pub(crate) id: u64,
    pub(crate) approach: [f32; 3],
    pub(crate) source: String,
    pub(crate) grid: Option<String>,
}

pub(crate) struct Fixture {
    pub(crate) name: String,
    pub(crate) run: String,
    pub(crate) resolution: f32,
    pub(crate) window_dims: [usize; 3],
    /// world = map + world_offset.
    pub(crate) world_offset: [f64; 3],
    pub(crate) t0: f64,
    pub(crate) liftoff_rel: f64,
    pub(crate) grids: Vec<FixtureGrid>,
    pub(crate) cycles: Vec<FixtureCycle>,
    pub(crate) graph: Option<FixtureGraph>,
    pub(crate) clusters: Vec<ClusterFact>,
    pub(crate) events: Vec<Value>,
    pub(crate) markers: Vec<Value>,
    /// Odom at 20 Hz: [t_rel, t_sim, x, y, z, vx, vy, vz, yaw].
    pub(crate) odom: Vec<[f64; 9]>,
    pub(crate) facts: Value,
    pub(crate) checksum: u64,
}

fn f32x3(v: &Value, what: &str) -> [f32; 3] {
    let a = v
        .as_array()
        .unwrap_or_else(|| panic!("{what}: not an array"));
    assert_eq!(a.len(), 3, "{what}: need 3 components");
    [0, 1, 2].map(|k| {
        a[k].as_f64()
            .unwrap_or_else(|| panic!("{what}[{k}] not a number")) as f32
    })
}

fn i32x3(v: &Value, what: &str) -> [i32; 3] {
    let a = v
        .as_array()
        .unwrap_or_else(|| panic!("{what}: not an array"));
    assert_eq!(a.len(), 3, "{what}: need 3 components");
    [0, 1, 2].map(|k| {
        a[k].as_i64()
            .unwrap_or_else(|| panic!("{what}[{k}] not an integer")) as i32
    })
}

fn hex_u64(v: &Value, what: &str) -> u64 {
    u64::from_str_radix(
        v.as_str().unwrap_or_else(|| panic!("{what}: not a string")),
        16,
    )
    .unwrap_or_else(|_| panic!("{what}: not hex"))
}

// Mirrors the fixture writer's checksum byte for byte.
// Floats hash as round(v * 1e4) so a 1-ULP float parsing difference cannot change it.

fn put_q4(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&((v * 1e4 + 0.5).floor() as i64).to_le_bytes());
}

fn put_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn put_opt_q4(buf: &mut Vec<u8>, v: Option<f64>) {
    match v {
        None => buf.push(0),
        Some(x) => {
            buf.push(1);
            put_q4(buf, x);
        }
    }
}

pub(crate) fn put_canonical(buf: &mut Vec<u8>, v: &Value) {
    match v {
        Value::Null => buf.push(b'n'),
        Value::Bool(b) => buf.push(if *b { b't' } else { b'f' }),
        Value::Number(n) => {
            buf.push(b'd');
            put_q4(buf, n.as_f64().expect("finite JSON number"));
        }
        Value::String(s) => {
            buf.push(b's');
            put_str(buf, s);
        }
        Value::Array(a) => {
            buf.push(b'a');
            buf.extend_from_slice(&(a.len() as u32).to_le_bytes());
            for x in a {
                put_canonical(buf, x);
            }
        }
        Value::Object(o) => {
            buf.push(b'o');
            buf.extend_from_slice(&(o.len() as u32).to_le_bytes());
            let mut keys: Vec<&String> = o.keys().collect();
            keys.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
            for k in keys {
                put_str(buf, k);
                put_canonical(buf, &o[k.as_str()]);
            }
        }
    }
}

impl Fixture {
    pub(crate) fn grid(&self, label: &str) -> &FixtureGrid {
        self.grids
            .iter()
            .find(|g| g.label == label)
            .unwrap_or_else(|| panic!("fixture {}: no grid {label:?}", self.name))
    }

    pub(crate) fn voxel_grid(&self, label: &str) -> VoxelGrid {
        self.grid(label)
            .to_voxel_grid(self.window_dims, self.resolution)
    }

    pub(crate) fn for_each_voxel_grid(
        &self,
        policy: EvidencePolicy,
        mut f: impl FnMut(usize, &FixtureGrid, &VoxelGrid),
    ) {
        let mut run: Vec<u16> = Vec::new();
        for (k, g) in self.grids.iter().enumerate() {
            let runs = if let EvidencePolicy::ConsecutiveOcc(_) = policy {
                if k == 0 {
                    run = vec![0; g.states.len()];
                } else {
                    let p = &self.grids[k - 1];
                    assert!(
                        p.roi_lo == g.roi_lo
                            && p.roi_hi == g.roi_hi
                            && g.bag_index == p.bag_index + 1,
                        "{}: ConsecutiveOcc needs one ROI over bag-consecutive grids",
                        self.name
                    );
                }
                for (i, &s) in g.states.iter().enumerate() {
                    run[i] = if s == OCCUPIED {
                        run[i].saturating_add(1)
                    } else {
                        0
                    };
                }
                Some(run.as_slice())
            } else {
                None
            };
            let vg = g.to_voxel_grid_with(self.window_dims, self.resolution, policy, runs);
            f(k, g, &vg);
        }
    }

    pub(crate) fn remembered_grid(&self, labels: &[&str], policy: EvidencePolicy) -> VoxelGrid {
        let first = self.grid(labels.first().expect("at least one label"));
        let mut vg = self.window_grid(first, true);
        for label in labels {
            self.advance_remembered_grid(&mut vg, label, policy);
        }
        vg
    }

    pub(crate) fn window_grid(&self, g: &FixtureGrid, memory: bool) -> VoxelGrid {
        let (d, res) = (self.window_dims, self.resolution);
        let mut v = VoxelGrid::new(d[0], d[1], d[2], res);
        v.set_origin(
            g.origin_voxel[0] as f32 * res,
            g.origin_voxel[1] as f32 * res,
            g.origin_voxel[2] as f32 * res,
        );
        if memory {
            v.enable_world_memory();
        }
        v
    }

    pub(crate) fn for_each_remembered_grid(
        &self,
        policy: EvidencePolicy,
        mut f: impl FnMut(usize, &FixtureGrid, &VoxelGrid, bool),
    ) {
        let Some(first) = self.grids.first() else {
            return;
        };
        let mut vg = self.window_grid(first, true);
        for (k, g) in self.grids.iter().enumerate() {
            let recentered = k > 0 && vg.origin_voxel() != g.origin_voxel;
            self.advance_remembered_grid(&mut vg, &g.label, policy);
            f(k, g, &vg, recentered);
        }
    }

    pub(crate) fn advance_remembered_grid(
        &self,
        grid: &mut VoxelGrid,
        label: &str,
        policy: EvidencePolicy,
    ) {
        assert!(
            !matches!(policy, EvidencePolicy::ConsecutiveOcc(_)),
            "remembered grids support None / AllSolid"
        );
        let g = self.grid(label);
        let d = self.window_dims;
        let res = self.resolution;
        let ov = grid.origin_voxel();
        if ov != g.origin_voxel {
            for a in 0..3 {
                assert!(
                    (g.origin_voxel[a] - ov[a]).unsigned_abs() < d[a] as u32,
                    "{}/{}: a zero-overlap step skips the capture",
                    self.name,
                    g.label
                );
            }
            // Centre = origin + half the window, so the recenter lands on the lattice.
            let c = [0, 1, 2].map(|a| (g.origin_voxel[a] as f32 + d[a] as f32 / 2.0) * res);
            grid.recenter(c[0], c[1], c[2]);
            assert_eq!(
                grid.origin_voxel(),
                g.origin_voxel,
                "{}: recenter target",
                g.label
            );
        }
        for (i, &s) in g.states.iter().enumerate() {
            let gv = g.roi_voxel(i);
            if !g.in_window(gv, d) {
                continue;
            }
            let l = [0, 1, 2].map(|a| (gv[a] - g.origin_voxel[a]) as usize);
            let was = grid.get_voxel(l[0], l[1], l[2]);
            grid.set_voxel(l[0], l[1], l[2], s);
            if s == OCCUPIED {
                let solid = match policy {
                    EvidencePolicy::AllSolid => true,
                    // Published OCCUPIED is weak unless a fill-restored wall was already solid.
                    _ => was == OCCUPIED && grid.evidence(l[0], l[1], l[2]) >= EVIDENCE_SOLID,
                };
                grid.set_evidence(l[0], l[1], l[2], if solid { EVIDENCE_SOLID } else { 0 });
            }
        }
    }

    pub(crate) fn cycle_at_line(&self, line: u32) -> &FixtureCycle {
        self.cycles
            .iter()
            .find(|c| c.line == line)
            .unwrap_or_else(|| panic!("fixture {}: no cycle at line {line}", self.name))
    }

    pub(crate) fn fresh_frontier_set(&self, label: &str) -> FrontierSet {
        let g = self.voxel_grid(label);
        let ov = g.origin_voxel();
        let d = self.window_dims;
        let hi = [
            ov[0] + d[0] as i32 - 1,
            ov[1] + d[1] as i32 - 1,
            ov[2] + d[2] as i32 - 1,
        ];
        let mut set = FrontierSet::new(H1_CLUSTER_MIN, H1_SPLIT_XY, Some(H1_BAND), Some(H1_BAND));
        set.integrate(&g, Some((ov, hi)));
        set
    }

    pub(crate) fn content_checksum(&self) -> u64 {
        let mut buf: Vec<u8> = vec![b'F'];
        put_str(&mut buf, &self.name);
        put_str(&mut buf, &self.run);
        put_q4(&mut buf, f64::from(self.resolution));
        for d in self.window_dims {
            buf.extend_from_slice(&(d as u32).to_le_bytes());
        }
        for v in self.world_offset {
            put_q4(&mut buf, v);
        }
        put_q4(&mut buf, self.t0);
        put_q4(&mut buf, self.liftoff_rel);
        for g in &self.grids {
            put_str(&mut buf, &g.label);
            buf.extend_from_slice(&g.bag_index.to_le_bytes());
            put_q4(&mut buf, g.t_rel);
            buf.extend_from_slice(&g.checksum.to_le_bytes());
        }
        for c in &self.cycles {
            buf.extend_from_slice(&c.line.to_le_bytes());
            buf.push(c.mode as u8);
            for v in c.pos.iter().chain(c.target.iter()) {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            buf.extend_from_slice(&c.gain.to_le_bytes());
            buf.extend_from_slice(&c.streak.to_le_bytes());
            put_q4(&mut buf, f64::from(c.yaw));
            put_q4(&mut buf, c.t_rel);
            put_opt_q4(&mut buf, c.committed);
            put_opt_q4(&mut buf, c.pub_rel);
            put_opt_q4(&mut buf, c.t_sim);
            put_opt_q4(&mut buf, c.odom_yaw.map(f64::from));
            match c.odom_pos {
                None => buf.push(0),
                Some(p) => {
                    buf.push(1);
                    for v in p {
                        put_q4(&mut buf, f64::from(v));
                    }
                }
            }
        }
        match &self.graph {
            None => buf.push(b'-'),
            Some(gr) => {
                buf.push(b'g');
                put_q4(&mut buf, f64::from(gr.node_spacing));
                put_q4(&mut buf, f64::from(gr.edge_max_length));
                put_q4(&mut buf, f64::from(gr.flight_band.0));
                put_q4(&mut buf, f64::from(gr.flight_band.1));
                for n in &gr.nodes {
                    buf.extend_from_slice(&n.id.to_le_bytes());
                    for v in n.pos {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                    buf.extend_from_slice(&n.line.to_le_bytes());
                    put_q4(&mut buf, n.t_rel);
                    put_str(&mut buf, &n.grid);
                }
                for (a, b) in &gr.edges {
                    buf.extend_from_slice(&a.to_le_bytes());
                    buf.extend_from_slice(&b.to_le_bytes());
                }
            }
        }
        for c in &self.clusters {
            buf.extend_from_slice(&c.id.to_le_bytes());
            for v in c.approach {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            put_str(&mut buf, &c.source);
            match &c.grid {
                None => buf.push(0),
                Some(s) => {
                    buf.push(1);
                    put_str(&mut buf, s);
                }
            }
        }
        buf.extend_from_slice(&(self.odom.len() as u32).to_le_bytes());
        for row in &self.odom {
            for &v in row {
                put_q4(&mut buf, v);
            }
        }
        for raw in [&self.events, &self.markers] {
            buf.push(b'a');
            buf.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            for v in raw.iter() {
                put_canonical(&mut buf, v);
            }
        }
        put_canonical(&mut buf, &self.facts);
        fnv1a64(&buf)
    }

    pub(crate) fn replay_graph(&self) -> (TopologicalGraph, Vec<Option<NodeId>>) {
        let gr = self.graph.as_ref().expect("fixture has no graph");
        let mut graph =
            TopologicalGraph::new(gr.node_spacing, gr.edge_max_length, Some(gr.flight_band));
        let mut ids = Vec::new();
        for n in &gr.nodes {
            let grid = self.voxel_grid(&n.grid);
            ids.push(graph.insert_node_if_needed(n.pos, &grid));
        }
        (graph, ids)
    }
}
pub(crate) fn load(name: &str) -> Fixture {
    let path = fixture_path(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let v: Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {path}: {e}"));
    assert_eq!(v["schema"].as_str(), Some(SCHEMA), "{name}: schema");
    let window_dims = {
        let a = v["window_dims"].as_array().expect("window_dims");
        [0, 1, 2].map(|k| a[k].as_u64().expect("window_dims[k]") as usize)
    };
    let resolution = v["resolution"].as_f64().expect("resolution") as f32;
    let mut grids: Vec<FixtureGrid> = Vec::new();
    for g in v["grids"].as_array().expect("grids") {
        let label = g["label"].as_str().expect("grid label").to_string();
        let roi_lo = i32x3(&g["roi_lo"], "roi_lo");
        let roi_hi = i32x3(&g["roi_hi"], "roi_hi");
        let origin_voxel = i32x3(&g["origin_voxel"], "origin_voxel");
        let n: usize = (0..3)
            .map(|a| (roi_hi[a] - roi_lo[a] + 1) as usize)
            .product();
        let base = if g.get("base").and_then(Value::as_bool).unwrap_or(false) {
            Some(
                grids
                    .last()
                    .unwrap_or_else(|| panic!("{name}/{label}: delta grid without a predecessor"))
                    .states
                    .as_slice(),
            )
        } else {
            None
        };
        let states = decode_rle(g["rle"].as_str().expect("rle"), n, base)
            .unwrap_or_else(|e| panic!("{name}/{label}: {e}"));
        let checksum = hex_u64(&g["fnv1a64"], "grid fnv1a64");
        let got = grid_checksum(origin_voxel, roi_lo, roi_hi, &states);
        assert_eq!(
            got, checksum,
            "{name}/{label}: grid checksum {got:016x} != stored {checksum:016x}"
        );
        grids.push(FixtureGrid {
            label,
            bag_index: g["bag_index"].as_u64().expect("bag_index") as u32,
            t_rel: g["t_rel"].as_f64().expect("t_rel"),
            origin_voxel,
            roi_lo,
            roi_hi,
            states,
            checksum,
        });
    }
    let cycles = v["cycles"]
        .as_array()
        .expect("cycles")
        .iter()
        .map(|c| FixtureCycle {
            line: c["line"].as_u64().expect("line") as u32,
            t_rel: c["t_rel"].as_f64().expect("t_rel"),
            mode: c["mode"]
                .as_str()
                .expect("mode")
                .chars()
                .next()
                .expect("mode char"),
            pos: f32x3(&c["pos"], "pos"),
            target: f32x3(&c["target"], "target"),
            yaw: c["yaw"].as_f64().expect("yaw") as f32,
            gain: c["gain"].as_u64().expect("gain") as u32,
            streak: c["streak"].as_u64().expect("streak") as u32,
            committed: c["committed"].as_f64(),
            pub_rel: c.get("pub_rel").and_then(Value::as_f64),
            t_sim: c.get("t_sim").and_then(Value::as_f64),
            odom_yaw: c.get("odom_yaw").and_then(Value::as_f64).map(|y| y as f32),
            odom_pos: c.get("odom_pos").map(|p| f32x3(p, "odom_pos")),
        })
        .collect();
    let graph = if v["graph"].is_null() {
        None
    } else {
        let g = &v["graph"];
        let band = g["flight_band"].as_array().expect("flight_band");
        Some(FixtureGraph {
            node_spacing: g["node_spacing"].as_f64().expect("node_spacing") as f32,
            edge_max_length: g["edge_max_length"].as_f64().expect("edge_max_length") as f32,
            flight_band: (
                band[0].as_f64().expect("band lo") as f32,
                band[1].as_f64().expect("band hi") as f32,
            ),
            nodes: g["nodes"]
                .as_array()
                .expect("nodes")
                .iter()
                .map(|n| FixtureNode {
                    id: n["id"].as_u64().expect("node id") as NodeId,
                    pos: f32x3(&n["pos"], "node pos"),
                    line: n["line"].as_u64().expect("node line") as u32,
                    t_rel: n["t_rel"].as_f64().expect("node t_rel"),
                    grid: n["grid"].as_str().expect("node grid").to_string(),
                })
                .collect(),
            edges: g["edges"]
                .as_array()
                .expect("edges")
                .iter()
                .map(|e| {
                    (
                        e[0].as_u64().expect("edge a") as NodeId,
                        e[1].as_u64().expect("edge b") as NodeId,
                    )
                })
                .collect(),
        })
    };
    let clusters = v["clusters"]
        .as_array()
        .expect("clusters")
        .iter()
        .map(|c| ClusterFact {
            id: c["id"].as_u64().expect("cluster id"),
            approach: f32x3(&c["approach"], "approach"),
            source: c["source"].as_str().unwrap_or("").to_string(),
            grid: c.get("grid").and_then(Value::as_str).map(str::to_string),
        })
        .collect();
    let odom = v["odom"]
        .as_array()
        .expect("odom")
        .iter()
        .map(|r| {
            let a = r.as_array().expect("odom row");
            let mut row = [0.0_f64; 9];
            for (k, slot) in row.iter_mut().enumerate() {
                *slot = a[k].as_f64().expect("odom value");
            }
            row
        })
        .collect();
    let off = v["world_offset"].as_array().expect("world_offset");
    let fx = Fixture {
        name: v["name"].as_str().expect("name").to_string(),
        run: v["run"].as_str().expect("run").to_string(),
        resolution,
        window_dims,
        world_offset: [0, 1, 2].map(|k| off[k].as_f64().expect("offset")),
        t0: v["t0"].as_f64().expect("t0"),
        liftoff_rel: v["liftoff_rel"].as_f64().expect("liftoff_rel"),
        grids,
        cycles,
        graph,
        clusters,
        events: v["events"].as_array().expect("events").clone(),
        markers: v["markers"].as_array().expect("markers").clone(),
        odom,
        facts: v["facts"].clone(),
        checksum: hex_u64(&v["fnv1a64"], "fixture fnv1a64"),
    };
    assert_eq!(fx.name, name, "{name}: name field");
    let got = fx.content_checksum();
    assert_eq!(
        got, fx.checksum,
        "{name}: fixture checksum {got:016x} != stored {:016x}",
        fx.checksum
    );
    fx
}

pub(crate) fn cell_of(p: [f32; 3], res: f32) -> [i32; 3] {
    [0, 1, 2].map(|k| (p[k] as f64 / res as f64).floor() as i32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel_grid::CorridorPolicy;
    use std::collections::BTreeSet;

    fn facts_cell(v: &Value) -> Option<[i32; 3]> {
        v.as_array()
            .map(|a| [0, 1, 2].map(|k| a[k].as_i64().expect("cell") as i32))
    }

    fn facts_point(v: &Value) -> [f32; 3] {
        f32x3(v, "fact point")
    }

    /// Production corridor policy: 2-cell clearance, 2.0-cell start exemption, target-anchored.
    fn r2k2() -> CorridorPolicy {
        CorridorPolicy::dilated(2, 2.0)
    }

    #[test]
    fn test_h1_fixtures_load_and_round_trip_their_checksums() {
        let mut total_grids = 0;
        for name in FIXTURES {
            let fx = load(name);
            assert!(!fx.grids.is_empty(), "{name}: no grids");
            for g in &fx.grids {
                let d = g.roi_dims();
                assert_eq!(g.states.len(), d[0] * d[1] * d[2], "{name}/{}", g.label);
                let re =
                    decode_rle(&encode_rle(&g.states), g.states.len(), None).expect("re-decode");
                assert_eq!(re, g.states, "{name}/{}: RLE round trip", g.label);
                if g.roi_lo == g.origin_voxel {
                    let occ = g.occupied().len();
                    let free = g.states.iter().filter(|&&s| s == FREE).count();
                    assert!(
                        occ > 0 && free > 0,
                        "{name}/{}: a published window has FREE and OCCUPIED cells",
                        g.label
                    );
                }
            }
            total_grids += fx.grids.len();
            let g = &fx.grids[0];
            let mut tampered = g.states.clone();
            let i = tampered
                .iter()
                .position(|&s| s == FREE)
                .expect("a FREE cell");
            tampered[i] = OCCUPIED;
            assert_ne!(
                grid_checksum(g.origin_voxel, g.roi_lo, g.roi_hi, &tampered),
                g.checksum,
                "{name}: the checksum must see a single flipped cell"
            );
            assert_eq!(
                fx.content_checksum(),
                fx.checksum,
                "{name}: stored checksum"
            );
        }
        let mut fx = load("r1_r003");
        let base = fx.content_checksum();
        let mut tampers = 0;
        let mut check = |fx: &Fixture, what: &str| {
            assert_ne!(fx.content_checksum(), base, "the checksum must see {what}");
            tampers += 1;
        };
        let c = fx
            .cycles
            .iter()
            .position(|c| c.t_sim.is_some())
            .expect("a published cycle");
        let orig = fx.cycles[c].clone();
        fx.cycles[c].t_sim = orig.t_sim.map(|t| t + 0.01);
        check(&fx, "t_sim");
        fx.cycles[c] = orig.clone();
        fx.cycles[c].odom_yaw = orig.odom_yaw.map(|y| y + 0.01);
        check(&fx, "odom_yaw");
        fx.cycles[c] = orig.clone();
        fx.cycles[c].odom_pos = orig.odom_pos.map(|p| [p[0] + 0.01, p[1], p[2]]);
        check(&fx, "odom_pos");
        fx.cycles[c] = orig.clone();
        fx.cycles[c].pub_rel = orig.pub_rel.map(|t| t + 0.01);
        check(&fx, "pub_rel");
        fx.cycles[c] = orig.clone();
        fx.cycles[c].t_rel += 0.01;
        check(&fx, "t_rel");
        fx.cycles[c] = orig.clone();
        fx.cycles[c].yaw += 0.01;
        check(&fx, "yaw");
        fx.cycles[c] = orig;
        let ev = fx.events[0].clone();
        fx.events[0]["line"] = Value::from(ev["line"].as_u64().unwrap() + 1);
        check(&fx, "an event");
        fx.events[0] = ev;
        let facts = fx.facts.clone();
        fx.facts["first_n_line"] = Value::from(1264);
        check(&fx, "a fact");
        fx.facts = facts;
        let m = fx.markers[0].clone();
        fx.markers[0]["t_rel"] = Value::from(m["t_rel"].as_f64().unwrap() + 0.01);
        check(&fx, "a marker frame");
        fx.markers[0] = m;
        fx.clusters[0].source.push('x');
        check(&fx, "a cluster source");
        fx.clusters[0].source.pop();
        fx.liftoff_rel += 0.01;
        check(&fx, "liftoff");
        fx.liftoff_rel -= 0.01;
        let mut fl = load("r2_flips");
        let fl_base = fl.content_checksum();
        fl.odom[0][8] += 0.01;
        assert_ne!(
            fl.content_checksum(),
            fl_base,
            "the checksum must see an odom row"
        );
        let mut gr = load("r2_n0_track");
        let gr_base = gr.content_checksum();
        gr.graph.as_mut().unwrap().nodes[1].grid.push('x');
        assert_ne!(
            gr.content_checksum(),
            gr_base,
            "the checksum must see a node's grid label"
        );
        assert_eq!(tampers, 11);
        assert_eq!(fx.content_checksum(), base, "every tamper was undone");
        assert_eq!(
            total_grids,
            5 + 2 + 762 + 5 + 7 + 5 + 764,
            "fixture grid inventory"
        );
    }

    #[test]
    fn test_h1_fixture_provenance_matches_the_run_records() {
        for name in FIXTURES {
            let fx = load(name);
            let (run, t0, off) = if name.starts_with("r1_") {
                ("h1_df922c9_1", 1_790_738_488.420_328, [-2.33, 0.09, -0.01])
            } else {
                ("h1_df922c9_2", 1_790_739_013.969_846, [-2.51, -0.27, -0.01])
            };
            assert_eq!(fx.run, run, "{name}");
            assert!((fx.t0 - t0).abs() < 1e-6, "{name}: t0");
            assert_eq!(fx.world_offset, off, "{name}: frame offset");
            assert!(
                (fx.liftoff_rel - if run.ends_with('1') { 43.627 } else { 38.678 }).abs() < 0.01,
                "{name}: liftoff"
            );
            for c in &fx.clusters {
                assert!(
                    c.source.starts_with("line "),
                    "{name}: cluster {} source",
                    c.id
                );
            }
            let mut last_pub = f64::MIN;
            for c in &fx.cycles {
                if let Some(p) = c.pub_rel {
                    assert!(
                        p >= c.t_rel - 1e-3 && p >= last_pub,
                        "{name}: L{} published after its Plan line, in order",
                        c.line
                    );
                    last_pub = p;
                }
                assert!(
                    c.committed.is_none() || c.mode == 'L',
                    "{name}: L{} commitment is LOCAL-only",
                    c.line
                );
                if let Some(o) = c.odom_pos {
                    // Odom at publish lags the Plan pose by a cycle: under 1.5 m at ~3 m/s.
                    let d = ((o[0] - c.pos[0]).powi(2)
                        + (o[1] - c.pos[1]).powi(2)
                        + (o[2] - c.pos[2]).powi(2))
                    .sqrt();
                    assert!(
                        d < 1.5,
                        "{name}: L{} odom at publish {d:.2} m from the Plan pose",
                        c.line
                    );
                }
                let (dx, dy) = (c.target[0] - c.pos[0], c.target[1] - c.pos[1]);
                if c.mode != 'D' && (dx * dx + dy * dy).sqrt() > 1.0 {
                    let bearing = dy.atan2(dx);
                    let err = (bearing - c.yaw + std::f32::consts::PI)
                        .rem_euclid(2.0 * std::f32::consts::PI)
                        - std::f32::consts::PI;
                    assert!(
                        err.abs() < 0.02,
                        "{name}: L{} yaw {} vs bearing {bearing}",
                        c.line,
                        c.yaw
                    );
                }
            }
            if let Some(gr) = &fx.graph {
                assert!(gr
                    .nodes
                    .windows(2)
                    .all(|w| w[0].t_rel < w[1].t_rel && w[0].line < w[1].line));
                for n in &gr.nodes {
                    if let Some(c) = fx.cycles.iter().find(|c| c.line == n.line) {
                        assert_eq!(
                            c.pos, n.pos,
                            "{name}: node {} is its insertion cycle's pose",
                            n.id
                        );
                    }
                }
            }
        }
        let r003 = load("r1_r003");
        let kinds: Vec<(u64, &str)> = r003
            .events
            .iter()
            .map(|e| (e["line"].as_u64().unwrap(), e["kind"].as_str().unwrap()))
            .collect();
        assert!(kinds.contains(&(1261, "recenter")) && kinds.contains(&(1262, "reroute")));
        let first_block = r003
            .events
            .iter()
            .find(|e| e["kind"] == "path_blocked" && e["line"].as_u64().unwrap() > 1262)
            .expect("the train's first block");
        assert_eq!(first_block["line"].as_u64(), Some(1264));
        assert_eq!(facts_point(&first_block["target"]), [8.72, -2.66, 1.29]);
        assert_eq!(
            facts_cell(&first_block["cell"]),
            Some([36, -11, 4]),
            "the pilot's logged first-blocking cell"
        );
        assert!(r003.grid("post").occupied().contains(&[36, -11, 6]));
        for name in ["r2_flips", "r2_retired"] {
            let fx = load(name);
            for g in &fx.grids {
                let m = fx
                    .markers
                    .iter()
                    .find(|m| m["grid"] == g.label.as_str())
                    .unwrap_or_else(|| panic!("{name}/{}: marker frame", g.label));
                assert!(
                    (m["t_rel"].as_f64().unwrap() - g.t_rel).abs() < 0.1,
                    "{name}/{}: marker frame is the grid's frame",
                    g.label
                );
                assert!(
                    !m["clusters"].as_array().unwrap().is_empty(),
                    "{name}/{}: live clusters",
                    g.label
                );
            }
        }
    }

    #[test]
    fn test_h1_fixture_grid_rebuilds_the_planner_window() {
        let fx = load("r1_r003");
        for label in ["pre", "post"] {
            let g = fx.grid(label);
            assert_eq!(g.roi_lo, g.origin_voxel, "{label}: a full-window grid");
            let vg = fx.voxel_grid(label);
            assert_eq!(vg.origin_voxel(), g.origin_voxel, "{label}: origin voxel");
            let d = g.roi_dims();
            for (i, &s) in g.states.iter().enumerate().step_by(97) {
                let gv = [
                    g.roi_lo[0] + (i % d[0]) as i32,
                    g.roi_lo[1] + ((i / d[0]) % d[1]) as i32,
                    g.roi_lo[2] + (i / (d[0] * d[1])) as i32,
                ];
                assert_eq!(vg.get_voxel_world(gv), Some(s), "{label}: cell {gv:?}");
            }
            let outside = [g.origin_voxel[0] - 1, g.origin_voxel[1], g.origin_voxel[2]];
            assert_eq!(vg.get_voxel_world(outside), None);
        }
        assert_ne!(fx.grid("pre").origin_voxel, fx.grid("post").origin_voxel);
    }

    #[test]
    fn test_h1_r003_fixture_reproduces_the_bresenham_vs_dilated_parity_hole() {
        let fx = load("r1_r003");
        let f = &fx.facts;
        assert_eq!(f["first_n_line"].as_u64(), Some(1263));
        let drone = facts_point(&f["drone_pos"]);
        let node_n = facts_point(&f["node_n"]);
        let c = fx.cycle_at_line(1263);
        assert_eq!((c.mode, c.pos, c.target), ('G', drone, node_n));
        let g = fx.voxel_grid("post");
        assert_eq!(fx.grid("post").bag_index, 320, "the named grid #320");
        assert!(
            g.line_of_sight(drone, node_n),
            "Bresenham leg clear (the parent's global_path_blocked reads false)"
        );
        assert_eq!(f["bresenham_leg_clear"].as_bool(), Some(true));
        let pilot = facts_cell(&f["pilot_leg_first_block_r2k2"]).expect("the pilot blocks the leg");
        assert_eq!(
            g.corridor_first_block(drone, node_n, r2k2()),
            Some(pilot),
            "planner corridor == pilot golden on flown data"
        );
        assert_eq!(
            g.get_voxel_world([36, -11, 6]),
            Some(OCCUPIED),
            "EAST jamb imaged"
        );
        let approach = fx
            .clusters
            .iter()
            .find(|c| c.id == 272)
            .expect("cluster 272")
            .approach;
        assert!(g.corridor_clear(node_n, approach, r2k2()));
    }

    /// Edge rule the fixtures were recorded under, without the production observed-FREE check.
    fn parent_rule_edges(fx: &Fixture) -> BTreeSet<(NodeId, NodeId)> {
        let gr = fx.graph.as_ref().expect("graph");
        let mut out = BTreeSet::new();
        for (i, n) in gr.nodes.iter().enumerate() {
            let grid = fx.voxel_grid(&n.grid);
            for m in &gr.nodes[..i] {
                let d = (0..3)
                    .map(|k| (n.pos[k] - m.pos[k]).powi(2))
                    .sum::<f32>()
                    .sqrt();
                if d <= gr.edge_max_length && grid.line_of_sight(n.pos, m.pos) {
                    out.insert((m.id.min(n.id), m.id.max(n.id)));
                }
            }
        }
        out
    }

    #[test]
    fn test_h1_graph_fixtures_replay_through_insert_node_if_needed() {
        for name in ["r1_graph", "r2_n0_track"] {
            let fx = load(name);
            let gr = fx.graph.as_ref().expect("graph");
            assert_eq!(
                gr.nodes.len(),
                5,
                "{name}: 5 nodes per flight (diagnostics graph_node_count)"
            );
            let (graph, ids) = fx.replay_graph();
            for (n, id) in gr.nodes.iter().zip(&ids) {
                assert_eq!(
                    *id,
                    Some(n.id),
                    "{name}: node {} minted by production as {:?}",
                    n.id,
                    id
                );
                let p = graph.position(n.id).expect("position");
                assert_eq!([p.x, p.y, p.z], n.pos, "{name}: node {}", n.id);
            }
            let replayed: BTreeSet<(NodeId, NodeId)> = gr
                .nodes
                .iter()
                .flat_map(|n| {
                    graph
                        .edges(n.id)
                        .iter()
                        .map(move |e| (n.id.min(e.to), n.id.max(e.to)))
                })
                .collect();
            let recorded: BTreeSet<(NodeId, NodeId)> = gr
                .edges
                .iter()
                .map(|&(a, b)| (a.min(b), a.max(b)))
                .collect();
            assert_eq!(
                parent_rule_edges(&fx),
                recorded,
                "{name}: the parent rule re-derives the recorded edge set"
            );
            assert!(
                replayed.is_subset(&recorded),
                "{name}: S3-1 never adds a 5 m edge"
            );
            let dropped: Vec<(NodeId, NodeId)> = recorded.difference(&replayed).copied().collect();
            for &(a, b) in &dropped {
                let later = gr.nodes.iter().find(|n| n.id == a.max(b)).unwrap();
                let (pa, pb) = (
                    gr.nodes.iter().find(|n| n.id == a).unwrap().pos,
                    gr.nodes.iter().find(|n| n.id == b).unwrap().pos,
                );
                assert!(
                    !fx.voxel_grid(&later.grid).line_of_sight_observed(pb, pa),
                    "{name}: {a}-{b} dropped although observed"
                );
            }
            let expected_dropped: &[(NodeId, NodeId)] =
                if name == "r1_graph" { &[(0, 1)] } else { &[] };
            assert_eq!(
                dropped, expected_dropped,
                "{name}: edges through unobserved cells"
            );
        }
        let r1 = load("r1_graph");
        assert!(
            r1.graph.as_ref().unwrap().edges.contains(&(0, 2)),
            "run 1: the jamb-grazing n0-n2 edge exists"
        );
        let r2 = load("r2_n0_track");
        let (graph, _) = r2.replay_graph();
        assert!(graph.edges(0).is_empty(), "run 2: n0 (HUB) has no edge");
        assert!(
            (1..5).all(|n| graph.shortest_path(0, n).is_none()),
            "run 2: no path n0 -> WEST"
        );
    }

    #[test]
    fn test_h1_flip_fixtures_final_hop_blocked_only_after_the_recenter() {
        let fx = load("r2_flips");
        for tag in ["A", "A2", "B"] {
            let f = &fx.facts[tag];
            let hop = f["final_hop"].as_array().expect("final_hop");
            let (a, b) = (facts_point(&hop[0]), facts_point(&hop[1]));
            let pre = fx.voxel_grid(&format!("{tag}_pre"));
            let post = fx.voxel_grid(&format!("{tag}_post"));
            assert_eq!(
                pre.corridor_first_block(a, b, r2k2()),
                None,
                "{tag}: clear before the recenter"
            );
            let blk = post
                .corridor_first_block(a, b, r2k2())
                .unwrap_or_else(|| panic!("{tag}: blocked after the recenter"));
            assert_eq!(
                Some(blk),
                facts_cell(&f["final_hop_block_post"]),
                "{tag}: planner corridor == pilot golden"
            );
            let gv = blk;
            assert!(
                !fx.grid(&format!("{tag}_pre")).in_window(gv, fx.window_dims),
                "{tag}: blocker outside the old window"
            );
            assert!(
                fx.grid(&format!("{tag}_post"))
                    .in_window(gv, fx.window_dims),
                "{tag}: blocker inside the new window"
            );
        }
        assert_eq!(fx.facts["A"]["old_cluster"].as_u64(), Some(286));
        assert_eq!(fx.facts["A2"]["old_cluster"].as_u64(), Some(326));
        assert!(fx.odom.len() >= 100, "odom samples for the K1 window");
        let vmax = fx
            .odom
            .iter()
            .map(|r| (r[5] * r[5] + r[6] * r[6]).sqrt())
            .fold(0.0, f64::max);
        assert!(
            vmax > 1.3,
            "the reversal happens at speed (lens: 1.33-1.92 m/s), got {vmax:.2}"
        );
    }

    #[test]
    fn test_h1_gain_trace_fixtures_carry_the_judge_readings() {
        let fx = load("r1_r003");
        let park: Vec<&FixtureCycle> = fx
            .cycles
            .iter()
            .filter(|c| (120.0..=300.0).contains(&c.t_rel))
            .collect();
        assert!(park.len() > 500 && park.iter().all(|c| c.mode == 'G'));
        let mut gains: Vec<u32> = park.iter().map(|c| c.gain).collect();
        gains.sort_unstable();
        assert_eq!(gains[0], 119);
        assert_eq!(gains[gains.len() / 2], 159);
        let global: Vec<&FixtureCycle> = fx.cycles.iter().filter(|c| c.mode == 'G').collect();
        let hot = global.iter().filter(|c| c.gain >= 50).count() as f64 / global.len() as f64;
        assert!((hot - 0.916).abs() < 0.001, "{hot}");
        let blip: Vec<u32> = fx
            .cycles
            .iter()
            .filter(|c| (106.4..=107.0).contains(&c.t_rel))
            .map(|c| c.gain)
            .collect();
        assert_eq!(blip, vec![59, 57, 53]);
        let n = [8.72_f32, -2.66, 1.29];
        let d: Vec<f32> = park
            .iter()
            .map(|c| {
                ((c.pos[0] - n[0]).powi(2) + (c.pos[1] - n[1]).powi(2) + (c.pos[2] - n[2]).powi(2))
                    .sqrt()
            })
            .collect();
        let (lo, hi) = d
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        assert!(
            hi - lo < 0.5,
            "the park holds distance to N within {:.2} m",
            hi - lo
        );
        assert!(
            park.iter().all(|c| c.target == n),
            "N emitted every park cycle"
        );
        assert!(
            park.iter()
                .all(|c| c.t_sim.is_some() && c.odom_yaw.is_some()),
            "publish stamps + heading on every cycle"
        );
        let r2 = load("r2_n0_track");
        let w: Vec<&FixtureCycle> = r2
            .cycles
            .iter()
            .filter(|c| (86.8..=96.45).contains(&c.t_rel))
            .collect();
        assert_eq!(w.len(), 30);
        assert!(w.iter().all(|c| c.mode == 'G' && c.gain >= 50));
        assert_eq!(w.iter().map(|c| c.gain).max(), Some(424));
    }

    #[test]
    fn test_h1_retired_fixture_approaches_are_frontier_cells_in_window() {
        let fx = load("r2_retired");
        let ids: BTreeSet<u64> = fx.clusters.iter().map(|c| c.id).collect();
        assert_eq!(
            ids,
            [40, 276, 295, 300, 302, 316, 323, 324]
                .into_iter()
                .collect()
        );
        let band = (1.0_f32, 3.5_f32);
        let mut in_window = 0;
        for c in &fx.clusters {
            let label = c.grid.as_deref().expect("grid");
            let g = fx.voxel_grid(label);
            let cell = cell_of(c.approach, fx.resolution);
            match g.get_voxel_world(cell) {
                None => assert_eq!(c.id, 40, "only cluster 40 retired out of window"),
                Some(s) => {
                    in_window += 1;
                    assert_eq!(s, FREE, "cluster {}: approach FREE", c.id);
                    let cz = (cell[2] as f32 + 0.5) * fx.resolution;
                    assert!((band.0..=band.1).contains(&cz));
                    let faces = [
                        [-1, 0, 0],
                        [1, 0, 0],
                        [0, -1, 0],
                        [0, 1, 0],
                        [0, 0, -1],
                        [0, 0, 1],
                    ];
                    assert!(
                        faces.iter().any(|d| {
                            let n = [cell[0] + d[0], cell[1] + d[1], cell[2] + d[2]];
                            let nz = (n[2] as f32 + 0.5) * fx.resolution;
                            g.get_voxel_world(n) == Some(UNKNOWN) && (band.0..=band.1).contains(&nz)
                        }),
                        "cluster {}: approach is a frontier cell",
                        c.id
                    );
                }
            }
        }
        assert_eq!(in_window, 7);
    }

    #[test]
    fn test_h1_hub_west_sequence_reproduces_the_crumb_link_flicker() {
        let fx = load("r2_hub_west_seq");
        let link = &fx.facts["crumb_link_rf_flicker"];
        let (a, b) = (facts_point(&link["a"]), facts_point(&link["b"]));
        let first = fx
            .grids
            .iter()
            .position(|g| g.t_rel >= 180.0)
            .expect("grid at t+180");
        let sel: Vec<&FixtureGrid> = fx.grids[first - 1..]
            .iter()
            .filter(|g| g.t_rel <= 300.0)
            .collect();
        assert_eq!(sel.len(), 352);
        let mut clear = 0;
        let mut occ = 0;
        for g in &sel {
            let vg = g.to_voxel_grid(fx.window_dims, fx.resolution);
            if vg.corridor_clear(a, b, r2k2()) {
                clear += 1;
            }
            if g.state_at([-14, 12, 10]) == Some(OCCUPIED) {
                occ += 1;
            }
        }
        assert_eq!(clear, 125, "clear grids");
        assert_eq!(
            (occ as f64 / sel.len() as f64 * 100.0).round(),
            50.0,
            "jamb-end OCC share"
        );
        assert!(fx.grids.first().unwrap().t_rel <= fx.liftoff_rel);
        assert!(fx
            .grids
            .windows(2)
            .all(|w| w[1].bag_index == w[0].bag_index + 1));
    }

    #[test]
    fn test_h1_fixture_in_window_is_the_half_open_planner_window() {
        let fx = load("r1_r003");
        let g = fx.grid("post");
        let vg = fx.voxel_grid("post");
        let d = fx.window_dims;
        for a in 0..3 {
            let mut last = g.origin_voxel;
            last[a] += d[a] as i32 - 1;
            let mut past = g.origin_voxel;
            past[a] += d[a] as i32;
            let mut before = g.origin_voxel;
            before[a] -= 1;
            assert!(g.in_window(g.origin_voxel, d), "axis {a}: origin in");
            assert!(g.in_window(last, d), "axis {a}: origin + dims - 1 in");
            assert!(!g.in_window(past, d), "axis {a}: origin + dims out");
            assert!(!g.in_window(before, d), "axis {a}: origin - 1 out");
            for gv in [g.origin_voxel, last, past, before] {
                assert_eq!(
                    vg.get_voxel_world(gv).is_some(),
                    g.in_window(gv, d),
                    "axis {a}: in_window == the production window at {gv:?}"
                );
            }
        }
    }

    #[test]
    fn test_h1_park_vehicle_faces_away_from_n_so_the_pivot_exemption_pauses_every_cycle() {
        let tr = load("r2_n0_track");
        let cs: Vec<&FixtureCycle> = tr
            .cycles
            .iter()
            .filter(|c| c.odom_pos.is_some() && c.pub_rel.is_some())
            .collect();
        let mut conv: Vec<f64> = Vec::new();
        for w in cs.windows(2) {
            let (a, b) = (w[0], w[1]);
            let dt = b.pub_rel.unwrap() - a.pub_rel.unwrap();
            if !(0.05..=1.0).contains(&dt) {
                continue;
            }
            let (pa, pb) = (a.odom_pos.unwrap(), b.odom_pos.unwrap());
            let (dx, dy) = (f64::from(pb[0] - pa[0]), f64::from(pb[1] - pa[1]));
            if dx.hypot(dy) / dt < 0.8 {
                continue;
            }
            conv.push(wrap_deg(dy.atan2(dx) - f64::from(b.odom_yaw.unwrap())));
        }
        conv.sort_by(f64::total_cmp);
        assert!(conv.len() >= 100, "fast segments: {}", conv.len());
        assert!(
            conv[conv.len() / 2] <= 5.0,
            "yaw convention: median travel-heading error {:.1} deg",
            conv[conv.len() / 2]
        );

        let fx = load("r1_r003");
        let n = [8.72_f32, -2.66, 1.29];
        let park: Vec<&FixtureCycle> = fx
            .cycles
            .iter()
            .filter(|c| (120.0..=300.0).contains(&c.t_rel))
            .collect();
        assert_eq!(park.len(), 530);
        let flown_floor_deg = 60.0;
        let mut lo = f64::MAX;
        let mut hi = f64::MIN;
        for c in &park {
            assert_eq!((c.mode, c.target), ('G', n));
            let yaw = c.odom_yaw.expect("odom on every park cycle");
            let err = wrap_deg(
                f64::from(n[1] - c.pos[1]).atan2(f64::from(n[0] - c.pos[0])) - f64::from(yaw),
            );
            lo = lo.min(err);
            hi = hi.max(err);
            assert!(
                crate::planner::pivot_exempt(c.pos, n, Some(yaw), flown_floor_deg),
                "L{}: the production pivot exemption holds (heading error {err:.1} deg)",
                c.line
            );
        }
        assert!(
            lo >= 170.0,
            "every park cycle faces away from N: min {lo:.2} deg"
        );
        assert!(hi <= 180.0);
        assert!(park
            .iter()
            .all(|c| !crate::planner::pivot_exempt(c.pos, n, c.odom_yaw, 0.0)));
    }

    fn wrap_deg(rad: f64) -> f64 {
        let tau = std::f64::consts::TAU;
        let d = rad.rem_euclid(tau);
        (if d > std::f64::consts::PI { tau - d } else { d }).to_degrees()
    }

    #[test]
    fn test_h1_evidence_policies_write_the_named_evidence() {
        let fx = load("r2_hub_west_seq");
        let d = fx.window_dims;
        let (mut n_occ, mut n_run2, mut checked) = (0usize, 0usize, 0usize);
        let mut run: Vec<u16> = vec![0; fx.grids[0].states.len()];
        let mut k_seen = 0;
        fx.for_each_voxel_grid(EvidencePolicy::ConsecutiveOcc(2), |k, g, vg| {
            assert_eq!(k, k_seen);
            k_seen += 1;
            let all = g.to_voxel_grid_with(d, fx.resolution, EvidencePolicy::AllSolid, None);
            let none = g.to_voxel_grid(d, fx.resolution);
            assert_eq!(vg.data(), none.data(), "evidence never changes a state");
            for (i, &s) in g.states.iter().enumerate() {
                run[i] = if s == OCCUPIED { run[i] + 1 } else { 0 };
                if k % 50 != 0 || s != OCCUPIED {
                    continue;
                }
                let gv = g.roi_voxel(i);
                if !g.in_window(gv, d) {
                    continue;
                }
                let o = g.origin_voxel;
                let (x, y, z) = (
                    (gv[0] - o[0]) as usize,
                    (gv[1] - o[1]) as usize,
                    (gv[2] - o[2]) as usize,
                );
                assert_eq!(none.evidence(x, y, z), 0);
                assert_eq!(all.evidence(x, y, z), EVIDENCE_SOLID);
                let want = if run[i] >= 2 { EVIDENCE_SOLID } else { 0 };
                assert_eq!(
                    vg.evidence(x, y, z),
                    want,
                    "grid {k} cell {gv:?} run {}",
                    run[i]
                );
                n_occ += 1;
                if run[i] >= 2 {
                    n_run2 += 1;
                }
                checked += 1;
            }
        });
        assert_eq!(k_seen, fx.grids.len());
        assert!(
            checked > 1000 && n_run2 > 0 && n_run2 < n_occ,
            "{checked} {n_run2} {n_occ}"
        );
        let mut g = VoxelGrid::new(4, 4, 4, 0.2);
        g.set_voxel(1, 1, 1, FREE);
        assert!(!g.set_evidence(1, 1, 1, 5));
        assert_eq!(g.evidence(1, 1, 1), 0);
        g.set_voxel(2, 2, 2, OCCUPIED);
        assert!(g.set_evidence(2, 2, 2, 200));
        assert_eq!(g.evidence(2, 2, 2), crate::voxel_grid::EVIDENCE_MAX);
        assert!(!g.set_evidence(9, 9, 9, 3), "out of bounds");
    }

    fn blocked_by_evidenced(
        g: &FixtureGrid,
        vg: &VoxelGrid,
        fx: &Fixture,
        a: [f32; 3],
        b: [f32; 3],
    ) -> bool {
        let d = fx.window_dims;
        let mut out = VoxelGrid::new(d[0], d[1], d[2], fx.resolution);
        let (ox, oy, oz) = vg.origin();
        out.set_origin(ox, oy, oz);
        let o = g.origin_voxel;
        for (i, &s) in g.states.iter().enumerate() {
            let gv = g.roi_voxel(i);
            if s != OCCUPIED || !g.in_window(gv, d) {
                continue;
            }
            let (x, y, z) = (
                (gv[0] - o[0]) as usize,
                (gv[1] - o[1]) as usize,
                (gv[2] - o[2]) as usize,
            );
            if vg.evidence(x, y, z) >= EVIDENCE_SOLID {
                out.set_voxel(x, y, z, OCCUPIED);
            }
        }
        !out.corridor_clear(a, b, r2k2())
    }

    #[test]
    fn test_h1_hub_west_link_under_each_evidence_policy_s1_conservative_result() {
        let fx = load("r2_hub_west_seq");
        let link = &fx.facts["crumb_link_rf_flicker"];
        let (a, b) = (facts_point(&link["a"]), facts_point(&link["b"]));
        let mut rows: Vec<(EvidencePolicy, usize, usize, usize, Vec<usize>, f64)> = Vec::new();
        for policy in [
            EvidencePolicy::None,
            EvidencePolicy::AllSolid,
            EvidencePolicy::ConsecutiveOcc(2),
        ] {
            let (mut grids, mut any, mut ev) = (0usize, 0usize, 0usize);
            let mut runs: Vec<(usize, f64, f64)> = Vec::new();
            let mut cur: Option<(usize, f64, f64)> = None;
            fx.for_each_voxel_grid(policy, |_, g, vg| {
                if !(77.6..=300.0).contains(&g.t_rel) {
                    return;
                }
                grids += 1;
                if !vg.corridor_clear(a, b, r2k2()) {
                    any += 1;
                }
                if blocked_by_evidenced(g, vg, &fx, a, b) {
                    ev += 1;
                    cur = Some(match cur {
                        None => (1, g.t_rel, g.t_rel),
                        Some((n, t0, _)) => (n + 1, t0, g.t_rel),
                    });
                } else if let Some(r) = cur.take() {
                    runs.push(r);
                }
            });
            runs.extend(cur);
            runs.sort_by(|p, q| q.0.cmp(&p.0));
            let longest_s = runs.first().map_or(0.0, |r| r.2 - r.1);
            rows.push((
                policy,
                grids,
                any,
                ev,
                runs.iter().map(|r| r.0).collect(),
                longest_s,
            ));
        }
        for r in &rows {
            assert_eq!(r.1, 651, "{:?}: grids from the crumb mint to t+300", r.0);
            assert_eq!(
                r.2, 230,
                "{:?}: the literal map blocks the link on 230 grids",
                r.0
            );
        }
        let (none, all, proxy) = (&rows[0], &rows[1], &rows[2]);
        assert_eq!(
            none.3, 0,
            "None: never evidenced -> the S1 proof is vacuous"
        );
        assert_eq!(all.3, 230, "AllSolid: every literal block is evidenced");
        assert_eq!(
            &all.4[..4],
            &[86, 81, 31, 29],
            "AllSolid: longest runs (grids)"
        );
        assert!(
            (all.5 - 28.788).abs() < 0.01,
            "AllSolid: longest run {:.3} s",
            all.5
        );
        assert_eq!(proxy.3, 225);
        assert_eq!(proxy.4[0], 85, "ConsecutiveOcc(2): longest run (grids)");
        assert!(all.4[0].min(proxy.4[0]) >= 85);
    }

    #[test]
    fn test_h1_fresh_frontier_reintegration_reproduces_the_logged_approaches() {
        let same = |a: [f32; 3], b: [f32; 3]| (0..3).all(|k| (a[k] - b[k]).abs() < 0.006);
        let ret = load("r2_retired");
        let mut exact = Vec::new();
        let mut merged = Vec::new();
        let mut outside = Vec::new();
        for c in &ret.clusters {
            let label = c.grid.as_deref().expect("retirement grid");
            let cell = cell_of(c.approach, ret.resolution);
            if !ret.grid(label).in_window(cell, ret.window_dims) {
                outside.push(c.id);
                continue;
            }
            let set = ret.fresh_frontier_set(label);
            let member = set
                .clusters()
                .iter()
                .find(|k| k.cells.contains(&cell))
                .unwrap_or_else(|| {
                    panic!("cluster {}: approach cell is a fresh frontier member", c.id)
                });
            if same(member.approach, c.approach) {
                exact.push(c.id);
            } else {
                merged.push((c.id, member.cells.len()));
            }
        }
        exact.sort_unstable();
        merged.sort_unstable();
        assert_eq!(exact, vec![302, 316, 323, 324]);
        assert_eq!(merged, vec![(276, 498), (295, 498), (300, 498)]);
        assert_eq!(outside, vec![40]);

        let fl = load("r2_flips");
        let c326 = fl.clusters.iter().find(|c| c.id == 326).expect("326");
        let set = fl.fresh_frontier_set("A_pre");
        let k = set
            .clusters()
            .iter()
            .find(|k| same(k.approach, c326.approach))
            .expect("326's logged approach reproduces on A_pre");
        assert_eq!(k.cells.len(), 299, "the marker frame's 299-cell cluster");
        let mut sizes: Vec<usize> = set.clusters().iter().map(|k| k.cells.len()).collect();
        sizes.sort_unstable();
        assert_eq!(sizes, vec![27, 39, 85, 97, 299, 498]);
        let c286 = fl.clusters.iter().find(|c| c.id == 286).expect("286");
        let cell = cell_of(c286.approach, fl.resolution);
        assert!(fl.grids.iter().all(|g| !g.in_window(cell, fl.window_dims)));
    }

    #[test]
    fn test_h1b_fixtures_load_and_round_trip_their_checksums() {
        for name in H1B_FIXTURES {
            let fx = load(name);
            assert_eq!(fx.run, "h1b_20c1dc0_1", "{name}");
            assert!((fx.t0 - 1_790_834_863.062_012_7).abs() < 1e-6, "{name}: t0");
            assert_eq!(fx.world_offset, [-2.4, 0.08, -0.01], "{name}: frame offset");
            assert!((fx.liftoff_rel - 39.932).abs() < 1e-3, "{name}: liftoff");
            assert!(
                fx.grids.is_empty(),
                "{name}: a no-grid cut (its brief says why)"
            );
            assert_eq!(
                fx.content_checksum(),
                fx.checksum,
                "{name}: stored checksum"
            );
        }
        let mut fx = load("h1b_r1_gmin_tail");
        let span = &fx.facts["line_range"];
        let (lo, hi) = (
            span[0].as_u64().unwrap() as u32,
            span[1].as_u64().unwrap() as u32,
        );
        assert_eq!((lo, hi), (1820, 2499));
        assert!(fx.cycles.iter().all(|c| (lo..=hi).contains(&c.line)));
        assert_eq!(fx.cycles.len(), 129, "L1820..L2497: 129 Plan cycles");
        let base = fx.content_checksum();
        let mut tampers = 0;
        let mut check = |fx: &Fixture, what: &str| {
            assert_ne!(fx.content_checksum(), base, "the checksum must see {what}");
            tampers += 1;
        };
        let orig = fx.cycles[7].clone();
        fx.cycles[7].pos[0] += 0.01;
        check(&fx, "a pose");
        fx.cycles[7] = orig.clone();
        fx.cycles[7].target[1] += 0.01;
        check(&fx, "a winner");
        fx.cycles[7] = orig.clone();
        fx.cycles[7].gain += 1;
        check(&fx, "a gain");
        fx.cycles[7] = orig.clone();
        fx.cycles[7].streak += 1;
        check(&fx, "a streak");
        fx.cycles[7] = orig.clone();
        fx.cycles[7].committed = None;
        check(&fx, "a commitment age");
        fx.cycles[7] = orig.clone();
        fx.cycles[7].t_sim = orig.t_sim.map(|t| t + 0.01);
        check(&fx, "a publish stamp");
        fx.cycles[7] = orig.clone();
        fx.cycles[7].odom_yaw = orig.odom_yaw.map(|y| y + 0.01);
        check(&fx, "an odom yaw");
        fx.cycles[7] = orig;
        let facts = fx.facts.clone();
        fx.facts["releases"][3]["reason"] = Value::from("stalled");
        check(&fx, "a release fact");
        fx.facts = facts.clone();
        fx.facts["staying_local"][0][1] = Value::from(4);
        check(&fx, "a 'staying LOCAL' fact");
        fx.facts = facts;
        assert_eq!(tampers, 9);
        assert_eq!(fx.content_checksum(), base, "every tamper was undone");
    }

    #[test]
    fn test_h1b_grid_fixtures_load_and_round_trip_their_checksums() {
        let runs: [(&str, f64, [f64; 3], f64); 3] = [
            (
                "h1b_20c1dc0_1",
                1_790_834_863.062_012_7,
                [-2.4, 0.08, -0.01],
                39.932,
            ),
            (
                "h1b_20c1dc0_2",
                1_790_835_421.168_061_3,
                [-2.75, -0.26, -0.0],
                38.793,
            ),
            (
                "h1bp_960092b_2",
                1_790_904_124.696_973,
                [-2.57, 0.1, -0.03],
                42.215,
            ),
        ];
        for name in H1B_GRID_FIXTURES {
            let mut fx = load(name);
            let (run, t0, off, lift) = runs
                .iter()
                .copied()
                .find(|r| r.0 == fx.run)
                .unwrap_or_else(|| panic!("{name}: an H1b run, got {}", fx.run));
            assert!((fx.t0 - t0).abs() < 1e-6, "{name}: t0 of {run}");
            assert_eq!(fx.world_offset, off, "{name}: frame offset");
            assert!((fx.liftoff_rel - lift).abs() < 1e-3, "{name}: liftoff");
            assert!(!fx.grids.is_empty(), "{name}: a grid cut");
            let roi = (fx.grids[0].roi_lo, fx.grids[0].roi_hi);
            for g in &fx.grids {
                assert_eq!((g.roi_lo, g.roi_hi), roi, "{name}/{}: one ROI", g.label);
                let d = g.roi_dims();
                assert_eq!(g.states.len(), d[0] * d[1] * d[2], "{name}/{}", g.label);
                let re =
                    decode_rle(&encode_rle(&g.states), g.states.len(), None).expect("re-decode");
                assert_eq!(re, g.states, "{name}/{}: RLE round trip", g.label);
                assert!(
                    g.states.contains(&OCCUPIED) && g.states.contains(&FREE),
                    "{name}/{}: the ROI holds the walls the replay reads",
                    g.label
                );
                let mut tampered = g.states.clone();
                let i = tampered.iter().position(|&s| s == FREE).expect("FREE");
                tampered[i] = OCCUPIED;
                assert_ne!(
                    grid_checksum(g.origin_voxel, g.roi_lo, g.roi_hi, &tampered),
                    g.checksum,
                    "{name}/{}: the grid checksum sees one flipped cell",
                    g.label
                );
            }
            assert_eq!(
                fx.content_checksum(),
                fx.checksum,
                "{name}: stored checksum"
            );
            let base = fx.content_checksum();
            let facts = fx.facts.clone();
            let leg = if name == "h1b_r2_obstacle18_train" {
                &mut fx.facts["train"][4]["legs"][5]["r3"]
            } else {
                let first = fx.facts["legs"]
                    .as_object()
                    .and_then(|o| o.keys().next().cloned())
                    .expect("a leg epoch");
                let key = fx.facts["legs"][&first]
                    .as_object()
                    .and_then(|o| o.keys().next().cloned())
                    .expect("a leg");
                &mut fx.facts["legs"][&first][&key]["r3"]
            };
            *leg = Value::from(vec![0, 0, 0]);
            assert_ne!(
                fx.content_checksum(),
                base,
                "{name}: the checksum sees a leg fact"
            );
            fx.facts = facts;
            assert_eq!(fx.content_checksum(), base, "{name}: tamper undone");
        }
    }
    /// Fields: fixture, run, t0, frame offset, liftoff, plan line, grid index, nodes present.
    type UnobsCut = (
        &'static str,
        &'static str,
        f64,
        [f64; 3],
        f64,
        u64,
        u64,
        u64,
    );

    #[test]
    fn test_unobs_negative_fixtures_load_and_round_trip_their_checksums() {
        let expect: [UnobsCut; 2] = [
            (
                "h1b_r1_unobs",
                "h1b_20c1dc0_1",
                1_790_834_863.062_012_7,
                [-2.4, 0.08, -0.01],
                39.932,
                1125,
                304,
                10,
            ),
            (
                "h1bp_r1_unobs",
                "h1bp_960092b_1",
                1_790_903_190.625_161,
                [-2.57, -0.27, -0.01],
                39.074,
                2738,
                770,
                26,
            ),
        ];
        assert_eq!(H1_UNOBS_FIXTURES.len(), expect.len());
        for (name, (n, run, t0, off, lift, line, grid, nodes)) in
            H1_UNOBS_FIXTURES.iter().zip(expect)
        {
            assert_eq!(*name, n);
            let mut fx = load(name);
            assert_eq!(fx.run, run, "{name}");
            assert!((fx.t0 - t0).abs() < 1e-6, "{name}: t0 of {run}");
            assert_eq!(fx.world_offset, off, "{name}: frame offset");
            assert!((fx.liftoff_rel - lift).abs() < 1e-3, "{name}: liftoff");
            let cut = &fx.facts["cuts"]["phantom"];
            assert_eq!(cut["plan_line"].as_u64(), Some(line), "{name}");
            assert_eq!(cut["grid_index"].as_u64(), Some(grid), "{name}");
            assert_eq!(cut["nodes_present"].as_u64(), Some(nodes), "{name}");
            assert_eq!(fx.grids.len(), 1, "{name}: one cut");
            let g = &fx.grids[0];
            let d = g.roi_dims();
            assert_eq!(g.states.len(), d[0] * d[1] * d[2], "{name}");
            let re = decode_rle(&encode_rle(&g.states), g.states.len(), None).expect("re-decode");
            assert_eq!(re, g.states, "{name}: RLE round trip");
            assert!(g.states.contains(&OCCUPIED) && g.states.contains(&FREE));
            let mut tampered = g.states.clone();
            let i = tampered.iter().position(|&s| s == FREE).expect("FREE");
            tampered[i] = OCCUPIED;
            assert_ne!(
                grid_checksum(g.origin_voxel, g.roi_lo, g.roi_hi, &tampered),
                g.checksum,
                "{name}: the grid checksum sees one flipped cell"
            );
            assert_eq!(fx.content_checksum(), fx.checksum, "{name}: stored");
            let base = fx.content_checksum();
            let facts = fx.facts.clone();
            fx.facts["cuts"]["phantom"]["drone"][0] = Value::from(0.0);
            assert_ne!(fx.content_checksum(), base, "{name}: sees the drone");
            fx.facts = facts;
            assert_eq!(fx.content_checksum(), base, "{name}: tamper undone");
        }
    }

    /// Fields: name, label line, release line, then label, release, retired s after liftoff,
    /// then the last ranking line a test reads.
    type HoldCut = (&'static str, u64, u64, f64, f64, Option<f64>, u64);

    #[test]
    fn test_unobs_hold_fixtures_load_and_round_trip_their_checksums() {
        let expect: [HoldCut; 2] = [
            ("h2r2_hold_324", 1441, 1968, 97.91, 151.4, None, 2072),
            (
                "h2r2_hold_679",
                3739,
                4151,
                327.52,
                368.47,
                Some(453.17),
                4155,
            ),
        ];
        assert_eq!(H2_HOLD_FIXTURES.len(), expect.len());
        for (name, (n, label, release, l_rel, r_rel, retired, through)) in
            H2_HOLD_FIXTURES.iter().zip(expect)
        {
            assert_eq!(*name, n);
            let mut fx = load(name);
            assert_eq!(fx.run, "h2_a7e1f40_2", "{name}");
            assert!((fx.t0 - 1_791_234_252.632_37).abs() < 1e-5, "{name}: t0");
            assert_eq!(
                fx.world_offset,
                [-2.45, 0.09, -0.02],
                "{name}: frame offset"
            );
            assert!((fx.liftoff_rel - 38.32).abs() < 1e-3, "{name}: liftoff");
            let f = &fx.facts;
            assert_eq!(f["label"]["line"].as_u64(), Some(label), "{name}");
            assert_eq!(f["release"]["line"].as_u64(), Some(release), "{name}");
            assert!((f["label"]["lift_rel"].as_f64().expect("t") - l_rel).abs() < 1e-6);
            assert!((f["release"]["lift_rel"].as_f64().expect("t") - r_rel).abs() < 1e-6);
            assert!(f["release"]["why"]
                .as_str()
                .is_some_and(|w| w == "no longer provable (a member outside the window)"));
            if let Some(t) = retired {
                assert!((f["retired"]["lift_rel"].as_f64().expect("t") - t).abs() < 1e-6);
            }
            let lines: Vec<u64> = f["lines"]
                .as_array()
                .expect("lines")
                .iter()
                .map(|v| v.as_u64().expect("line"))
                .collect();
            assert!(lines.windows(2).all(|w| w[0] < w[1]));
            assert!(
                lines.first().is_some_and(|&l| l < label)
                    && lines.last().is_some_and(|&l| l > release)
            );
            assert!(
                lines.last().is_some_and(|&l| l >= through)
                    && f["rank_lines"]
                        .as_array()
                        .expect("rank lines")
                        .iter()
                        .any(|v| v.as_u64() == Some(through)),
                "{name}: replayed through the ranking cycle L{through}"
            );
            let stamps: Vec<f64> = lines
                .iter()
                .map(|l| f["stamps"][&format!("L{l}")].as_f64().expect("stamp"))
                .collect();
            assert!(
                stamps.windows(2).all(|w| w[0] < w[1]),
                "{name}: the clock increases"
            );
            let start = &fx.grids[0];
            assert_eq!(start.label, "start");
            assert_eq!(start.origin_voxel, start.roi_lo, "{name}: a composite");
            for (k, l) in lines.iter().enumerate() {
                let g = &fx.grids[k + 1];
                assert_eq!(g.label, format!("L{l}"));
                assert_eq!(
                    (g.roi_lo, g.roi_hi),
                    (start.roi_lo, start.roi_hi),
                    "{name}: one ROI"
                );
                let d = g.roi_dims();
                assert_eq!(g.states.len(), d[0] * d[1] * d[2]);
                assert!(
                    (0..g.states.len())
                        .filter(|&i| g.states[i] != UNKNOWN)
                        .all(|i| g.in_window(g.roi_voxel(i), fx.window_dims)),
                    "{name}/{}: a published window",
                    g.label
                );
            }
            let g = &fx.grids[1];
            let re = decode_rle(&encode_rle(&g.states), g.states.len(), None).expect("re-decode");
            assert_eq!(re, g.states, "{name}: RLE round trip");
            assert!(g.states.contains(&OCCUPIED) && g.states.contains(&FREE));
            let mut tampered = g.states.clone();
            let i = tampered.iter().position(|&s| s == FREE).expect("FREE");
            tampered[i] = OCCUPIED;
            assert_ne!(
                grid_checksum(g.origin_voxel, g.roi_lo, g.roi_hi, &tampered),
                g.checksum,
                "{name}: the grid checksum sees one flipped cell"
            );
            assert_eq!(fx.content_checksum(), fx.checksum, "{name}: stored");
            let base = fx.content_checksum();
            let key = format!("L{}", lines[3]);
            fx.facts["stamps"][&key] = Value::from(0.0);
            assert_ne!(fx.content_checksum(), base, "{name}: sees a stamp");
        }
    }

    #[test]
    fn test_unobs_slice_fixture_loads_and_round_trips_its_checksums() {
        assert_eq!(H2B_SLICE_FIXTURES, ["h2b_r2_slice"]);
        let mut fx = load("h2b_r2_slice");
        assert_eq!(fx.run, "h2_7349fde_2");
        assert!((fx.t0 - 1_791_311_928.109_731_7).abs() < 1e-5, "t0");
        assert_eq!(fx.world_offset, [-2.33, -0.27, -0.02], "frame offset");
        assert!((fx.liftoff_rel - 38.719).abs() < 1e-3, "liftoff");
        let f = &fx.facts;
        assert_eq!(f["cluster"].as_u64(), Some(1014));
        assert_eq!(f["label"]["line"].as_u64(), Some(7993));
        assert!((f["label"]["lift_rel"].as_f64().expect("t") - 722.66).abs() < 1e-6);
        assert!(f["release"].is_null() && f["retired"].is_null());
        assert_eq!(
            f["node_gaps"],
            serde_json::json!([[30, 28, 4110]]),
            "the recorded node gap"
        );
        let lines: Vec<u64> = f["lines"]
            .as_array()
            .expect("lines")
            .iter()
            .map(|v| v.as_u64().expect("line"))
            .collect();
        assert_eq!(lines.len(), 421);
        assert_eq!((lines[0], *lines.last().expect("last")), (7982, 9425));
        assert!(lines.windows(2).all(|w| w[0] < w[1]));
        let ranked: Vec<u64> = f["rank_lines"]
            .as_array()
            .expect("rank lines")
            .iter()
            .map(|v| v.as_u64().expect("line"))
            .collect();
        assert!(ranked.contains(&7998), "the labels' ranking cycle");
        assert!(
            ranked.iter().filter(|&&l| l > 9022).count() > 60,
            "the DONE hover's cycles"
        );
        let stamps: Vec<f64> = lines
            .iter()
            .map(|l| f["stamps"][&format!("L{l}")].as_f64().expect("stamp"))
            .collect();
        assert!(
            stamps.windows(2).all(|w| w[0] < w[1]),
            "the clock increases"
        );
        let start = &fx.grids[0];
        assert_eq!(start.label, "start");
        assert_eq!(start.origin_voxel, start.roi_lo, "a composite");
        for (k, l) in lines.iter().enumerate() {
            let g = &fx.grids[k + 1];
            assert_eq!(g.label, format!("L{l}"));
            assert_eq!(
                (g.roi_lo, g.roi_hi),
                (start.roi_lo, start.roi_hi),
                "one ROI"
            );
        }
        let g = &fx.grids[1];
        let re = decode_rle(&encode_rle(&g.states), g.states.len(), None).expect("re-decode");
        assert_eq!(re, g.states, "RLE round trip");
        let mut tampered = g.states.clone();
        let i = tampered.iter().position(|&s| s == FREE).expect("FREE");
        tampered[i] = OCCUPIED;
        assert_ne!(
            grid_checksum(g.origin_voxel, g.roi_lo, g.roi_hi, &tampered),
            g.checksum,
            "the grid checksum sees one flipped cell"
        );
        assert_eq!(fx.content_checksum(), fx.checksum, "stored");
        let base = fx.content_checksum();
        fx.facts["stamps"]["L7985"] = Value::from(0.0);
        assert_ne!(fx.content_checksum(), base, "sees a stamp");
    }

    #[test]
    fn test_s38_view_fixtures_load_and_round_trip_their_checksums() {
        let runs: [(&str, f64, [f64; 3], f64); 5] = [
            (
                "h1b_20c1dc0_2",
                1_790_835_421.168_061_3,
                [-2.75, -0.26, -0.0],
                38.793,
            ),
            (
                "h1bp_960092b_1",
                1_790_903_190.625_161,
                [-2.57, -0.27, -0.01],
                39.074,
            ),
            (
                "h1bp_960092b_2",
                1_790_904_124.696_973,
                [-2.57, 0.1, -0.03],
                42.215,
            ),
            (
                "h1bpp_7876177_1",
                1_790_944_828.111_127_9,
                [-2.51, 0.08, -0.01],
                39.41,
            ),
            (
                "h1bpp_7876177_2",
                1_790_945_875.400_502,
                [-2.63, -0.27, -0.01],
                38.573,
            ),
        ];
        for name in H1_VIEW_FIXTURES {
            let mut fx = load(name);
            let (run, t0, off, lift) = runs
                .iter()
                .copied()
                .find(|r| r.0 == fx.run)
                .unwrap_or_else(|| panic!("{name}: a named run, got {}", fx.run));
            assert!((fx.t0 - t0).abs() < 1e-6, "{name}: t0 of {run}");
            assert_eq!(fx.world_offset, off, "{name}: frame offset");
            assert!((fx.liftoff_rel - lift).abs() < 1e-3, "{name}: liftoff");
            assert!(!fx.grids.is_empty(), "{name}: a grid cut");
            for g in &fx.grids {
                let d = g.roi_dims();
                assert_eq!(g.states.len(), d[0] * d[1] * d[2], "{name}/{}", g.label);
                let re =
                    decode_rle(&encode_rle(&g.states), g.states.len(), None).expect("re-decode");
                assert_eq!(re, g.states, "{name}/{}: RLE round trip", g.label);
                assert!(
                    g.states.contains(&OCCUPIED) && g.states.contains(&FREE),
                    "{name}/{}: the composite holds walls and free space",
                    g.label
                );
                let mut tampered = g.states.clone();
                let i = tampered.iter().position(|&s| s == FREE).expect("FREE");
                tampered[i] = OCCUPIED;
                assert_ne!(
                    grid_checksum(g.origin_voxel, g.roi_lo, g.roi_hi, &tampered),
                    g.checksum,
                    "{name}/{}: the grid checksum sees one flipped cell",
                    g.label
                );
            }
            assert_eq!(
                fx.content_checksum(),
                fx.checksum,
                "{name}: stored checksum"
            );
            let base = fx.content_checksum();
            let facts = fx.facts.clone();
            let fact = if let Some(cuts) = fx.facts.get_mut("cuts") {
                let cut = cuts
                    .as_object_mut()
                    .and_then(|o| o.values_mut().next())
                    .expect("a cut");
                let named = cut["named"].as_object_mut().expect("named clusters");
                named.values_mut().next().expect("a named cluster")["approach"][0] =
                    Value::from(0.0);
                "a named cluster's approach"
            } else {
                let w = fx.facts["windows"]
                    .as_object_mut()
                    .and_then(|o| o.values_mut().next())
                    .expect("a dwell window");
                let stamp = w["stamps"]
                    .as_object_mut()
                    .and_then(|o| o.values_mut().next())
                    .expect("a stamp");
                *stamp = Value::from(0.0);
                "a cycle's cloud stamp"
            };
            assert_ne!(
                fx.content_checksum(),
                base,
                "{name}: the checksum sees {fact}"
            );
            fx.facts = facts;
            assert_eq!(fx.content_checksum(), base, "{name}: tamper undone");
        }
    }

    #[test]
    fn test_gridpath_fixtures_load_and_round_trip_their_checksums() {
        type GridpathCut = (&'static str, u64, &'static [u64]);
        let expect: [(&str, &str, &[GridpathCut]); 2] = [
            (
                "h2r1_gridpath",
                "h2_a7e1f40_1",
                &[
                    ("c56_104", 1571, &[56, 104, 115, 132, 133]),
                    ("c418", 2170, &[418]),
                    ("c420", 2175, &[420]),
                    ("c600", 3437, &[600]),
                ],
            ),
            (
                "h2r2_gridpath",
                "h2_a7e1f40_2",
                &[("c709", 3920, &[709]), ("c713", 5993, &[713])],
            ),
        ];
        assert_eq!(H2_GRIDPATH_FIXTURES.len(), expect.len());
        for (name, (n, run, cuts)) in H2_GRIDPATH_FIXTURES.iter().zip(expect) {
            assert_eq!(*name, n);
            let mut fx = load(name);
            assert_eq!(fx.run, run, "{name}");
            assert_eq!(fx.grids.len(), cuts.len(), "{name}: one grid per cut");
            for &(label, line, ids) in cuts {
                let cut = &fx.facts["cuts"][label];
                assert_eq!(cut["plan_line"].as_u64(), Some(line), "{name}/{label}");
                let named = cut["named"].as_object().expect("named");
                let mut got: Vec<u64> = named.keys().map(|k| k.parse().expect("id")).collect();
                got.sort_unstable();
                assert_eq!(got, ids, "{name}/{label}");
                for v in named.values() {
                    assert_eq!(v["approach"].as_array().map(Vec::len), Some(3));
                }
                let g = fx.grid(label);
                let d = g.roi_dims();
                assert_eq!(g.states.len(), d[0] * d[1] * d[2], "{name}/{label}");
                let re =
                    decode_rle(&encode_rle(&g.states), g.states.len(), None).expect("re-decode");
                assert_eq!(re, g.states, "{name}/{label}: RLE round trip");
                let mut tampered = g.states.clone();
                let i = tampered.iter().position(|&s| s == FREE).expect("FREE");
                tampered[i] = OCCUPIED;
                assert_ne!(
                    grid_checksum(g.origin_voxel, g.roi_lo, g.roi_hi, &tampered),
                    g.checksum,
                    "{name}/{label}: the grid checksum sees one flipped cell"
                );
            }
            let c600 = &fx.facts["cuts"].get("c600");
            if let Some(c) = c600 {
                assert_eq!(c["named"]["600"]["reason"].as_str(), Some("region-visits"));
            }
            assert_eq!(fx.content_checksum(), fx.checksum, "{name}: stored");
            let base = fx.content_checksum();
            let facts = fx.facts.clone();
            let label = cuts[0].0;
            let first = cuts[0].2[0].to_string();
            fx.facts["cuts"][label]["named"][first.as_str()]["approach"][0] = Value::from(0.0);
            assert_ne!(fx.content_checksum(), base, "{name}: sees an approach");
            fx.facts = facts;
            assert_eq!(fx.content_checksum(), base, "{name}: tamper undone");
        }
    }

    #[test]
    fn test_vis_fixtures_load_and_round_trip_their_checksums() {
        let runs: [(&str, f64, [f64; 3], f64); 2] = [
            (
                "h2_7349fde_1",
                1_791_309_844.320_159,
                [-2.39, -0.27, -0.01],
                43.574,
            ),
            (
                "h2_7349fde_2",
                1_791_311_928.109_731_7,
                [-2.33, -0.27, -0.02],
                38.719,
            ),
        ];
        for name in H2B_VIS_FIXTURES {
            let mut fx = load(name);
            let (run, t0, off, lift) = runs
                .iter()
                .copied()
                .find(|r| r.0 == fx.run)
                .unwrap_or_else(|| panic!("{name}: a named run, got {}", fx.run));
            assert!((fx.t0 - t0).abs() < 1e-6, "{name}: t0 of {run}");
            assert_eq!(fx.world_offset, off, "{name}: frame offset");
            assert!((fx.liftoff_rel - lift).abs() < 1e-3, "{name}: liftoff");
            for g in &fx.grids {
                let d = g.roi_dims();
                assert_eq!(g.states.len(), d[0] * d[1] * d[2], "{name}/{}", g.label);
                let re =
                    decode_rle(&encode_rle(&g.states), g.states.len(), None).expect("re-decode");
                assert_eq!(re, g.states, "{name}/{}: RLE round trip", g.label);
                let mut tampered = g.states.clone();
                let i = tampered.iter().position(|&s| s == FREE).expect("FREE");
                tampered[i] = OCCUPIED;
                assert_ne!(
                    grid_checksum(g.origin_voxel, g.roi_lo, g.roi_hi, &tampered),
                    g.checksum,
                    "{name}/{}: the grid checksum sees one flipped cell",
                    g.label
                );
            }
            assert_eq!(fx.content_checksum(), fx.checksum, "{name}: stored");
            let base = fx.content_checksum();
            let facts = fx.facts.clone();
            if name == "h2b_r1_vis" {
                for (label, line, id, approach) in [
                    ("c467", 7038_u64, "467", [-11.5, -1.9, 1.9]),
                    ("c1093", 8904, "1093", [7.7, 12.3, 2.3]),
                ] {
                    let cut = &fx.facts["cuts"][label];
                    assert_eq!(cut["plan_line"].as_u64(), Some(line), "{label}");
                    let named = cut["named"].as_object().expect("named");
                    assert_eq!(named.keys().collect::<Vec<_>>(), vec![id], "{label}");
                    let got: Vec<f64> = named[id]["approach"]
                        .as_array()
                        .expect("approach")
                        .iter()
                        .map(|v| v.as_f64().expect("f64"))
                        .collect();
                    assert_eq!(got, approach.to_vec(), "{label}: the logged approach");
                }
                assert_eq!(fx.grids.len(), 2, "one composite per cut");
                fx.facts["cuts"]["c467"]["named"]["467"]["approach"][0] = Value::from(0.0);
            } else {
                let (prefix, lo, hi) = if name == "h2b_r1_vis_dwell" {
                    ("p467", 7035, 7092)
                } else {
                    ("p547", 2244, 2372)
                };
                let w = &fx.facts["windows"][prefix];
                assert_eq!((w["lo"].as_u64(), w["hi"].as_u64()), (Some(lo), Some(hi)));
                let lines = w["lines"].as_array().expect("lines");
                assert_eq!(
                    fx.grids.len(),
                    lines.len(),
                    "{name}: one composite per cycle"
                );
                for l in lines {
                    let l = l.as_u64().expect("line");
                    assert!(
                        w["stamps"][format!("L{l}")].as_f64().is_some(),
                        "{name} L{l}"
                    );
                    assert!(
                        fx.cycles.iter().any(|c| u64::from(c.line) == l),
                        "{name} L{l}"
                    );
                }
                *fx.facts["windows"][prefix]["stamps"]
                    .as_object_mut()
                    .and_then(|o| o.values_mut().next())
                    .expect("a stamp") = Value::from(0.0);
            }
            assert_ne!(fx.content_checksum(), base, "{name}: sees a tampered fact");
            fx.facts = facts;
            assert_eq!(fx.content_checksum(), base, "{name}: tamper undone");
        }
    }

    #[test]
    fn test_reselect_fixtures_load_and_round_trip_their_checksums() {
        struct Want {
            run: &'static str,
            t0: f64,
            off: [f64; 3],
            lift: f64,
            key: &'static str,
            lineage: &'static [u64],
            backstop: u64,
            at: f64,
        }
        for name in H2B_RESELECT_FIXTURES {
            let w = match name {
                "h2b_r1_reselect" => Want {
                    run: "h2_7349fde_1",
                    t0: 1_791_309_844.320_159,
                    off: [-2.39, -0.27, -0.01],
                    lift: 43.574,
                    key: "1093",
                    lineage: &[1088, 1093],
                    backstop: 9491,
                    at: 898.507,
                },
                "h2b_r2_reselect" => Want {
                    run: "h2_7349fde_2",
                    t0: 1_791_311_928.109_731_7,
                    off: [-2.33, -0.27, -0.02],
                    lift: 38.719,
                    key: "1015",
                    lineage: &[1015],
                    backstop: 8434,
                    at: 765.608,
                },
                n => panic!("an unknown RESELECT-EXIT cut {n}"),
            };
            let Want {
                run,
                t0,
                off,
                lift,
                key,
                lineage,
                backstop,
                at,
            } = w;
            let mut fx = load(name);
            assert_eq!(fx.run, run, "{name}");
            assert!((fx.t0 - t0).abs() < 1e-6, "{name}: t0");
            assert_eq!(fx.world_offset, off, "{name}: frame offset");
            assert!((fx.liftoff_rel - lift).abs() < 1e-3, "{name}: liftoff");
            assert!(
                fx.grids.is_empty() && fx.cycles.is_empty() && fx.graph.is_none(),
                "{name}: log-only"
            );
            let seq = &fx.facts["reselect"][key];
            let ids: Vec<u64> = seq["lineage"]
                .as_array()
                .expect("lineage")
                .iter()
                .map(|v| v.as_u64().expect("id"))
                .collect();
            assert_eq!(ids, lineage.to_vec(), "{name}: the lineage");
            assert_eq!(seq["backstop_line"].as_u64(), Some(backstop), "{name}");
            let rows = seq["rows"].as_array().expect("rows");
            let lines: Vec<u64> = rows
                .iter()
                .map(|r| r["line"].as_u64().expect("line"))
                .collect();
            assert!(lines.windows(2).all(|w| w[0] < w[1]), "{name}: in order");
            let last = rows.last().expect("rows");
            assert_eq!(
                (last["kind"].as_str(), last["line"].as_u64()),
                (Some("backstop"), Some(backstop)),
                "{name}: the backstop closes the sequence"
            );
            assert!(
                (last["lift_rel"].as_f64().expect("lift_rel") - at).abs() < 1e-3,
                "{name}: the backstop's time"
            );
            assert!(
                rows.iter()
                    .all(|r| lineage.contains(&r["cluster"].as_u64().expect("cluster"))),
                "{name}: every row names the lineage"
            );
            assert_eq!(fx.content_checksum(), fx.checksum, "{name}: stored");
            let base = fx.content_checksum();
            let facts = fx.facts.clone();
            fx.facts["reselect"][key]["rows"][0]["cause"] = Value::from("forced by a ring");
            assert_ne!(fx.content_checksum(), base, "{name}: sees a tampered cause");
            fx.facts = facts.clone();
            fx.facts["reselect"][key]["rows"][0]["route_cluster"] = Value::from(lineage[0]);
            assert_ne!(fx.content_checksum(), base, "{name}: sees a tampered route");
            fx.facts = facts;
            assert_eq!(fx.content_checksum(), base, "{name}: tamper undone");
        }
    }

    #[test]
    fn test_skin_v_fixtures_load_and_round_trip_their_checksums() {
        type SkinCut = (
            &'static str,
            u64,
            u64,
            u64,
            u64,
            Option<[i64; 3]>,
            Option<u64>,
            Option<(u64, u64, u64)>,
            (u64, u64),
        );
        let expect: [SkinCut; 2] = [
            (
                "h2d_r1_skin",
                993,
                8268,
                8307,
                8320,
                Some([81, -9, 8]),
                Some(8363),
                Some((8398, 1, 1)),
                (8264, 8401),
            ),
            (
                "h2d_r1_skin986",
                986,
                7033,
                7075,
                7087,
                None,
                None,
                None,
                (7027, 7090),
            ),
        ];
        assert_eq!(H2D_SKIN_FIXTURES.len(), expect.len());
        for (name, (n, cluster, dwell, unseen, verdict, front, retired, done, (first, last))) in
            H2D_SKIN_FIXTURES.iter().zip(expect)
        {
            assert_eq!(*name, n);
            let mut fx = load(name);
            assert_eq!(fx.run, "h2_7be5ed2_1", "{name}");
            assert!((fx.t0 - 1_791_392_767.107_127).abs() < 1e-5, "{name}: t0");
            assert_eq!(
                fx.world_offset,
                [-2.45, -0.27, -0.01],
                "{name}: frame offset"
            );
            assert!((fx.liftoff_rel - 39.062).abs() < 1e-3, "{name}: liftoff");
            let f = &fx.facts;
            assert_eq!(f["cluster"].as_u64(), Some(cluster), "{name}");
            assert_eq!(f["dwell"]["line"].as_u64(), Some(dwell), "{name}");
            assert_eq!(f["unseen"]["line"].as_u64(), Some(unseen), "{name}");
            assert!(f["unseen"]["text"]
                .as_str()
                .is_some_and(|t| t.contains(&format!("dwell at cluster {cluster} unseen after "))));
            assert_eq!(f["verdict"]["line"].as_u64(), Some(verdict), "{name}");
            assert_eq!(f["verdict"]["kind"].as_str(), Some("observable"), "{name}");
            assert_eq!(
                f["verdict"]["front"],
                front.map_or(Value::Null, |w| serde_json::json!(w)),
                "{name}: the witness's front reading"
            );
            assert_eq!(f["retired"]["line"].as_u64(), retired, "{name}");
            match done {
                Some((line, live, ret)) => {
                    assert_eq!(f["done"]["line"].as_u64(), Some(line));
                    assert_eq!(f["done"]["live"].as_u64(), Some(live));
                    assert_eq!(f["done"]["retired"].as_u64(), Some(ret));
                }
                None => assert!(f["done"].is_null(), "{name}: no DONE"),
            }
            let lines: Vec<u64> = f["lines"]
                .as_array()
                .expect("lines")
                .iter()
                .map(|v| v.as_u64().expect("line"))
                .collect();
            assert_eq!(
                (lines[0], *lines.last().expect("last")),
                (first, last),
                "{name}"
            );
            assert!(lines.windows(2).all(|w| w[0] < w[1]));
            assert!(lines[0] < dwell, "{name}: from before the arrival");
            assert_eq!(fx.cycles.len(), lines.len(), "{name}: one cycle per line");
            assert!(
                fx.cycles.iter().all(|c| c.odom_yaw.is_some()),
                "{name}: every cycle's odom yaw (the dwell clock reads it)"
            );
            let stamps: Vec<f64> = lines
                .iter()
                .map(|l| f["stamps"][&format!("L{l}")].as_f64().expect("stamp"))
                .collect();
            assert!(
                stamps.windows(2).all(|w| w[0] < w[1]),
                "{name}: the clock increases"
            );
            let start = &fx.grids[0];
            assert_eq!(start.label, "start");
            assert_eq!(start.origin_voxel, start.roi_lo, "{name}: a composite");
            for (k, l) in lines.iter().enumerate() {
                let g = &fx.grids[k + 1];
                assert_eq!(g.label, format!("L{l}"));
                assert_eq!(
                    (g.roi_lo, g.roi_hi),
                    (start.roi_lo, start.roi_hi),
                    "{name}: one ROI"
                );
                assert!(
                    (0..g.states.len())
                        .filter(|&i| g.states[i] != UNKNOWN)
                        .all(|i| g.in_window(g.roi_voxel(i), fx.window_dims)),
                    "{name}/{}: a published window",
                    g.label
                );
            }
            let g = &fx.grids[1];
            let re = decode_rle(&encode_rle(&g.states), g.states.len(), None).expect("re-decode");
            assert_eq!(re, g.states, "{name}: RLE round trip");
            let mut tampered = g.states.clone();
            let i = tampered.iter().position(|&s| s == FREE).expect("FREE");
            tampered[i] = OCCUPIED;
            assert_ne!(
                grid_checksum(g.origin_voxel, g.roi_lo, g.roi_hi, &tampered),
                g.checksum,
                "{name}: the grid checksum sees one flipped cell"
            );
            assert_eq!(fx.content_checksum(), fx.checksum, "{name}: stored");
            let base = fx.content_checksum();
            let key = format!("L{}", lines[3]);
            fx.facts["stamps"][&key] = Value::from(0.0);
            assert_ne!(fx.content_checksum(), base, "{name}: sees a stamp");
        }
    }

    #[test]
    fn test_skin_v_negative_pin_fixtures_load_and_round_trip_their_checksums() {
        type NegCut = (
            &'static str,
            u64,
            u64,
            u64,
            u64,
            u64,
            Option<u64>,
            (u64, u64),
            &'static [u64],
        );
        let expect: [NegCut; 2] = [
            (
                "h2c_r2_skin1044",
                1044,
                1043,
                5896,
                5936,
                5937,
                Some(5947),
                (5890, 5950),
                &[5950],
            ),
            (
                "h2c_r2_skin1045",
                1045,
                1045,
                6336,
                6375,
                6376,
                None,
                (6330, 6389),
                &[6389],
            ),
        ];
        assert_eq!(H2C_SKIN_NEG_FIXTURES.len(), expect.len());
        for (name, (n, cluster, arrival, dwell, unseen, stall, verdict, (first, last), ranked)) in
            H2C_SKIN_NEG_FIXTURES.iter().zip(expect)
        {
            assert_eq!(*name, n);
            let mut fx = load(name);
            assert_eq!(fx.run, "h2_e248c18_2", "{name}");
            assert!((fx.t0 - 1_791_370_585.401_924_1).abs() < 1e-5, "{name}: t0");
            assert_eq!(fx.world_offset, [-2.45, 0.08, -0.01], "{name}: offset");
            assert!((fx.liftoff_rel - 39.112).abs() < 1e-3, "{name}: liftoff");
            let f = &fx.facts;
            assert_eq!(f["cluster"].as_u64(), Some(cluster), "{name}");
            assert!(f["member"].is_null(), "{name}: named by its centroid");
            assert_eq!(f["dwell"]["line"].as_u64(), Some(dwell), "{name}");
            assert_eq!(
                f["dwell"]["cluster"].as_u64().unwrap_or(cluster),
                arrival,
                "{name}: the arrival's id"
            );
            assert_eq!(f["unseen"]["line"].as_u64(), Some(unseen), "{name}");
            assert!(f["unseen"]["text"]
                .as_str()
                .is_some_and(|t| t.contains(&format!("dwell at cluster {cluster} unseen after "))));
            assert_eq!(f["unseen"]["stall_line"].as_u64(), Some(stall), "{name}");
            match verdict {
                Some(line) => {
                    assert_eq!(f["verdict"]["line"].as_u64(), Some(line), "{name}");
                    assert_eq!(f["verdict"]["kind"].as_str(), Some("observable"));
                    assert!(f["verdict"]["front"].is_null(), "{name}: a direct witness");
                }
                None => assert!(f["verdict"].is_null(), "{name}: no verdict in the cut"),
            }
            assert!(f["retired"].is_null() && f["done"].is_null(), "{name}");
            let lines: Vec<u64> = f["lines"]
                .as_array()
                .expect("lines")
                .iter()
                .map(|v| v.as_u64().expect("line"))
                .collect();
            assert_eq!(
                (lines[0], *lines.last().expect("last")),
                (first, last),
                "{name}"
            );
            assert!(lines.windows(2).all(|w| w[0] < w[1]));
            assert!(lines[0] < dwell, "{name}: from before the arrival");
            let rank: Vec<u64> = f["rank_lines"]
                .as_array()
                .expect("rank lines")
                .iter()
                .map(|v| v.as_u64().expect("line"))
                .collect();
            assert_eq!(rank, ranked, "{name}: the flight's rankings in the cut");
            assert_eq!(fx.cycles.len(), lines.len(), "{name}: one cycle per line");
            assert!(fx.cycles.iter().all(|c| c.odom_yaw.is_some()), "{name}");
            let stamps: Vec<f64> = lines
                .iter()
                .map(|l| f["stamps"][&format!("L{l}")].as_f64().expect("stamp"))
                .collect();
            assert!(stamps.windows(2).all(|w| w[0] < w[1]), "{name}: the clock");
            let start = &fx.grids[0];
            assert_eq!(start.label, "start");
            assert_eq!(start.origin_voxel, start.roi_lo, "{name}: a composite");
            for (k, l) in lines.iter().enumerate() {
                let g = &fx.grids[k + 1];
                assert_eq!(g.label, format!("L{l}"));
                assert_eq!((g.roi_lo, g.roi_hi), (start.roi_lo, start.roi_hi), "{name}");
                assert!(
                    (0..g.states.len())
                        .filter(|&i| g.states[i] != UNKNOWN)
                        .all(|i| g.in_window(g.roi_voxel(i), fx.window_dims)),
                    "{name}/{}: a published window",
                    g.label
                );
            }
            let g = &fx.grids[1];
            let mut tampered = g.states.clone();
            let i = tampered.iter().position(|&s| s == FREE).expect("FREE");
            tampered[i] = OCCUPIED;
            assert_ne!(
                grid_checksum(g.origin_voxel, g.roi_lo, g.roi_hi, &tampered),
                g.checksum,
                "{name}: the grid checksum sees one flipped cell"
            );
            assert_eq!(fx.content_checksum(), fx.checksum, "{name}: stored");
            let base = fx.content_checksum();
            let key = format!("L{}", lines[3]);
            fx.facts["stamps"][&key] = Value::from(0.0);
            assert_ne!(fx.content_checksum(), base, "{name}: sees a stamp");
        }
    }

    #[test]
    fn test_chain_bridge_fixture_loads_and_round_trips_its_checksums() {
        assert_eq!(H2D_CHAIN_FIXTURES, ["h2d_r2_chain"]);
        let mut fx = load("h2d_r2_chain");
        assert_eq!(fx.run, "h2_7be5ed2_2");
        assert!((fx.t0 - 1_791_394_403.329_216).abs() < 1e-5, "t0");
        assert_eq!(fx.world_offset, [-2.45, -0.27, -0.01], "offset");
        assert!((fx.liftoff_rel - 38.735).abs() < 1e-3, "liftoff");
        let f = &fx.facts;
        let lines: Vec<u64> = f["lines"]
            .as_array()
            .expect("lines")
            .iter()
            .map(|v| v.as_u64().expect("line"))
            .collect();
        assert_eq!(lines.len(), 73);
        assert_eq!((lines[0], lines[72]), (3780, 4047));
        assert!(lines.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(f["start_line"].as_u64(), Some(3777));
        assert_eq!(fx.cycles.len(), lines.len(), "one cycle per line");
        assert_eq!(fx.grids.len(), lines.len(), "one window per line");
        let roi = (fx.grids[0].roi_lo, fx.grids[0].roi_hi);
        for (g, l) in fx.grids.iter().zip(&lines) {
            assert_eq!(g.label, format!("L{l}"));
            assert_eq!((g.roi_lo, g.roi_hi), roi, "one ROI");
            assert_eq!(
                f["windows"][&g.label]
                    .as_array()
                    .expect("window")
                    .iter()
                    .map(|v| v.as_i64().expect("i64") as i32)
                    .collect::<Vec<_>>(),
                g.origin_voxel.to_vec()
            );
            assert!(
                (0..g.states.len())
                    .filter(|&i| g.states[i] != UNKNOWN)
                    .all(|i| g.in_window(g.roi_voxel(i), fx.window_dims)),
                "{}: a published window",
                g.label
            );
        }
        assert_eq!((roi.0[2], roi.1[2]), (0, 22), "z cells 0-22");
        let gr = fx.graph.as_ref().expect("graph");
        assert_eq!(
            gr.nodes.iter().map(|n| n.id).collect::<Vec<_>>(),
            (0..31).collect::<Vec<_>>(),
            "nodes 0-30 before the cut"
        );
        assert!(gr.nodes.iter().all(|n| n.line < 3780));
        assert!(gr.edges.contains(&(10, 18)) && gr.edges.contains(&(29, 30)));
        assert_eq!(f["attach"]["node"].as_u64(), Some(18));
        let after: Vec<(u64, u64)> = f["nodes_after"]
            .as_array()
            .expect("nodes after")
            .iter()
            .map(|n| {
                (
                    n["id"].as_u64().expect("id"),
                    n["line"].as_u64().expect("line"),
                )
            })
            .collect();
        assert_eq!(
            after,
            [
                (31, 3785),
                (32, 3823),
                (33, 3833),
                (34, 3922),
                (35, 3969),
                (36, 4047)
            ]
        );
        let gl = f["graph_lines"].as_array().expect("graph lines");
        assert_eq!(gl.len(), 11);
        for g in gl {
            let (line, plan) = (
                g["line"].as_u64().unwrap(),
                g["plan_line"].as_u64().unwrap(),
            );
            assert!(line < plan && lines.contains(&plan), "{g}");
            assert!(g["text"].as_str().unwrap().starts_with("[AETHER] graph "));
        }
        assert!(gl.iter().any(|g| g["plan_line"].as_u64() == Some(3969)
            && g["text"].as_str()
                == Some("[AETHER] graph edge blocked: 34-35 (unflown edge: the corridor rule blocks it on this grid)")));
        let g = &fx.grids[1];
        let mut tampered = g.states.clone();
        let i = tampered.iter().position(|&s| s == FREE).expect("FREE");
        tampered[i] = OCCUPIED;
        assert_ne!(
            grid_checksum(g.origin_voxel, g.roi_lo, g.roi_hi, &tampered),
            g.checksum,
            "the grid checksum sees one flipped cell"
        );
        assert_eq!(fx.content_checksum(), fx.checksum, "stored");
        let base = fx.content_checksum();
        fx.facts["graph_lines"][9]["text"] = Value::from("[AETHER] graph edge blocked: 33-35");
        assert_ne!(fx.content_checksum(), base, "sees a graph line");
    }

    #[test]
    fn test_reselect_leave_fixtures_load_and_round_trip_their_checksums() {
        type Lineage = (&'static str, &'static [u64], u64, f64);
        type Cut = (
            &'static str,
            f64,
            [f64; 3],
            f64,
            &'static [Lineage],
            &'static [(u64, &'static str)],
        );
        for name in H2C_RESELECT_FIXTURES {
            let (run, t0, off, lift, lineages, leaves): Cut = match name {
                "h2c_r1_reselect" => (
                    "h2_e248c18_1",
                    1_791_368_945.171_808_7,
                    [-2.51, 0.08, -0.02],
                    39.157,
                    &[
                        ("485", &[485], 5516, 465.729),
                        ("750", &[750], 7111, 617.492),
                        ("509", &[509], 7201, 626.337),
                        ("508", &[119, 508], 6492, 559.671),
                    ],
                    &[
                        (5350, "ring on node 24 "),
                        (5441, "ring on node 31 "),
                        (6068, "forced by a brake"),
                        (6167, "forced by a brake"),
                        (6886, "forced by a brake"),
                        (7114, "segment blocked "),
                        (4043, "segment blocked "),
                        (5587, "forced by a brake"),
                    ],
                ),
                "h2c_r2_reselect" => (
                    "h2_e248c18_2",
                    1_791_370_585.401_924_1,
                    [-2.45, 0.08, -0.01],
                    39.112,
                    &[
                        ("783", &[783], 7242, 654.082),
                        ("1044", &[823, 1043, 1044], 7241, 654.082),
                    ],
                    &[
                        (5801, "forced by a brake"),
                        (6012, "forced by a brake"),
                        (5612, "forced by a brake"),
                    ],
                ),
                n => panic!("an unknown RESELECT-LEAVE cut {n}"),
            };
            let mut fx = load(name);
            assert_eq!(fx.run, run, "{name}");
            assert!((fx.t0 - t0).abs() < 1e-6, "{name}: t0");
            assert_eq!(fx.world_offset, off, "{name}: frame offset");
            assert!((fx.liftoff_rel - lift).abs() < 1e-3, "{name}: liftoff");
            assert!(
                fx.grids.is_empty() && fx.cycles.is_empty() && fx.graph.is_none(),
                "{name}: log-only"
            );
            let mut seen_leaves = Vec::new();
            for &(key, lineage, backstop, at) in lineages {
                let seq = &fx.facts["reselect"][key];
                let ids: Vec<u64> = seq["lineage"]
                    .as_array()
                    .expect("lineage")
                    .iter()
                    .map(|v| v.as_u64().expect("id"))
                    .collect();
                assert_eq!(ids, lineage.to_vec(), "{name} {key}: the lineage");
                assert_eq!(seq["backstop_line"].as_u64(), Some(backstop));
                let rows = seq["rows"].as_array().expect("rows");
                let lines: Vec<u64> = rows
                    .iter()
                    .map(|r| r["line"].as_u64().expect("line"))
                    .collect();
                assert!(lines.windows(2).all(|w| w[0] < w[1]), "{name} {key}");
                let last = rows.last().expect("rows");
                assert_eq!(
                    (last["kind"].as_str(), last["line"].as_u64()),
                    (Some("backstop"), Some(backstop)),
                    "{name} {key}: the backstop closes the sequence"
                );
                assert!(
                    (last["lift_rel"].as_f64().expect("lift_rel") - at).abs() < 1e-3,
                    "{name} {key}: the backstop's time"
                );
                for r in rows {
                    if r["kind"] == "leave" {
                        let rc = r["route_cluster"].as_u64().expect("a route cluster");
                        assert!(lineage.contains(&rc), "{name} {key}: {r}");
                        assert!(
                            r["cluster"].as_u64().is_none_or(|c| !lineage.contains(&c)),
                            "{name} {key}: a leave selects outside the lineage: {r}"
                        );
                        seen_leaves.push((
                            r["line"].as_u64().expect("line"),
                            r["cause"].as_str().expect("cause").to_string(),
                        ));
                    } else {
                        let c = r["cluster"].as_u64().expect("cluster");
                        assert!(lineage.contains(&c), "{name} {key}: {r}");
                    }
                }
            }
            for &(line, cause) in leaves {
                assert!(
                    seen_leaves
                        .iter()
                        .any(|(l, c)| *l == line && c.starts_with(cause)),
                    "{name}: the leave at L{line} ({cause}…) — {seen_leaves:?}"
                );
            }
            assert_eq!(fx.content_checksum(), fx.checksum, "{name}: stored");
            let base = fx.content_checksum();
            let facts = fx.facts.clone();
            let (key, ..) = lineages[0];
            let k = fx.facts["reselect"][key]["rows"]
                .as_array()
                .expect("rows")
                .iter()
                .position(|r| r["kind"] == "leave")
                .expect("a leave");
            fx.facts["reselect"][key]["rows"][k]["cause"] =
                Value::from("segment blocked at cell (0, 0, 0) on edge node 1 → node 2");
            assert_ne!(fx.content_checksum(), base, "{name}: sees a tampered leave");
            fx.facts = facts;
            assert_eq!(fx.content_checksum(), base, "{name}: tamper undone");
        }
    }

    #[test]
    fn test_gexit_fixtures_load_and_round_trip_their_checksums() {
        // (gate line, exit line, logged displacement, brakes (line, release line, cycles))
        type Episode = (u64, u64, f64, &'static [(u64, u64, u64)]);
        type Cut = (&'static str, f64, [f64; 3], f64, &'static [Episode]);
        for name in H2C_GEXIT_FIXTURES {
            let (run, t0, off, lift, episodes): Cut = match name {
                "h2c_r1_gexit" => (
                    "h2_e248c18_1",
                    1_791_368_945.171_808_7,
                    [-2.51, 0.08, -0.02],
                    39.157,
                    &[
                        (1043, 1094, 2.52, &[(1044, 1066, 6)]),
                        (4686, 4723, 3.28, &[]),
                    ],
                ),
                "h2c_r2_gexit" => (
                    "h2_e248c18_2",
                    1_791_370_585.401_924_1,
                    [-2.45, 0.08, -0.01],
                    39.112,
                    &[
                        (2987, 3045, 2.77, &[(2988, 3013, 7)]),
                        (3806, 3862, 3.57, &[(3826, 3842, 4)]),
                        (4105, 4144, 2.57, &[]),
                    ],
                ),
                n => panic!("an unknown GEXIT-5M cut {n}"),
            };
            let mut fx = load(name);
            assert_eq!(fx.run, run, "{name}");
            assert!((fx.t0 - t0).abs() < 1e-6, "{name}: t0");
            assert_eq!(fx.world_offset, off, "{name}: frame offset");
            assert!((fx.liftoff_rel - lift).abs() < 1e-3, "{name}: liftoff");
            assert!(
                fx.grids.is_empty() && fx.graph.is_none() && !fx.cycles.is_empty(),
                "{name}: log-only + cycles"
            );
            let eps = fx.facts["gexit"].as_array().expect("gexit").clone();
            assert_eq!(eps.len(), episodes.len(), "{name}: the read's episodes");
            let line = |v: &Value| v.as_u64().expect("a line");
            for (ep, &(arm, exit, disp, brakes)) in eps.iter().zip(episodes) {
                assert_eq!((line(&ep["arm_line"]), line(&ep["exit_line"])), (arm, exit));
                let logged = &ep["logged"];
                let d = logged["displacement"].as_f64().expect("displacement");
                assert!((d - disp).abs() < 1e-9, "{name} L{exit}: {d} m");
                assert!(d < 5.0, "{name} L{exit}: SHORT of 5 m");
                assert_eq!(logged["min_m"].as_f64(), Some(2.5), "the parent's minimum");
                assert_eq!(
                    (logged["run"].as_u64(), logged["k_exit"].as_u64()),
                    (Some(6), Some(6)),
                    "{name} L{exit}: exactly K_exit"
                );
                let text = ep["exit_text"].as_str().expect("exit_text");
                assert!(
                    text.starts_with("[AETHER] GLOBAL → LOCAL: gain recovered")
                        && text.contains(&format!("{disp:.2} m from where this GLOBAL episode")),
                    "{name}: {text}"
                );
                let got: Vec<(u64, u64, u64)> = ep["brakes"]
                    .as_array()
                    .expect("brakes")
                    .iter()
                    .map(|b| {
                        (
                            line(&b["line"]),
                            line(&b["release_line"]),
                            line(&b["release_cycles"]),
                        )
                    })
                    .collect();
                assert_eq!(got, brakes.to_vec(), "{name} L{arm}: the brakes");
                let lead: Vec<u64> = ep["lead_lines"]
                    .as_array()
                    .expect("lead_lines")
                    .iter()
                    .map(line)
                    .collect();
                let (first, arm_plan, exit_plan) = (
                    lead[0],
                    line(&ep["arm_plan_line"]),
                    line(&ep["exit_plan_line"]),
                );
                assert!(arm < arm_plan && exit < exit_plan, "{name} L{arm}");
                let cyc: Vec<&FixtureCycle> = fx
                    .cycles
                    .iter()
                    .filter(|c| (first..=exit_plan).contains(&u64::from(c.line)))
                    .collect();
                assert!(cyc.windows(2).all(|w| w[0].line < w[1].line));
                let k = lead.len() + 1;
                assert_eq!(k, 3, "{name} L{arm}: K − 1 = 2 lead cycles");
                for (i, c) in cyc.iter().enumerate() {
                    let l = u64::from(c.line);
                    if i < k - 1 {
                        assert_eq!((l, c.mode, c.streak), (lead[i], 'L', i as u32 + 1));
                    } else if i == k - 1 {
                        assert_eq!((l, c.mode, c.streak), (arm_plan, 'G', k as u32));
                    } else if l < exit_plan {
                        assert_eq!(c.mode, 'G', "{name} L{l}: GLOBAL inside the episode");
                    } else {
                        assert_eq!((l, c.mode), (exit_plan, 'L'), "{name}: the exit cycle");
                    }
                }
                for b in ep["brakes"].as_array().expect("brakes") {
                    let (fp, rp) = (line(&b["first_plan_line"]), line(&b["release_plan_line"]));
                    assert!(arm_plan <= fp && fp < rp && rp < exit_plan, "{name}: {b}");
                    assert!(cyc.iter().any(|c| u64::from(c.line) == fp));
                    assert!(cyc.iter().any(|c| u64::from(c.line) == rp));
                    let v = b["release_v"].as_f64().expect("release_v");
                    assert!(
                        v <= 0.30 && b["v"].as_f64().expect("v") > 0.30,
                        "{name}: {b}"
                    );
                }
            }
            assert_eq!(fx.content_checksum(), fx.checksum, "{name}: stored");
            let base = fx.content_checksum();
            fx.cycles[3].gain += 1;
            assert_ne!(fx.content_checksum(), base, "{name}: sees a tampered gain");
            fx.cycles[3].gain -= 1;
            let facts = fx.facts.clone();
            let k = eps
                .iter()
                .position(|e| !e["brakes"].as_array().expect("brakes").is_empty())
                .expect("a braked episode");
            let rp = &mut fx.facts["gexit"][k]["brakes"][0]["release_plan_line"];
            *rp = Value::from(rp.as_u64().expect("release_plan_line") + 1);
            assert_ne!(fx.content_checksum(), base, "{name}: sees a re-cut brake");
            fx.facts = facts;
            assert_eq!(fx.content_checksum(), base, "{name}: tamper undone");
        }
    }
}
