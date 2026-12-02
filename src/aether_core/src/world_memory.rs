// SPDX-License-Identifier: Apache-2.0
// World-keyed memory of last-known voxel states, packed 2 bits per voxel in 16³ chunks.
// The rolling grid saves scrolled-out cells here and refills scrolled-in cells from it.
// Keys use div_euclid/rem_euclid so negative coordinates do not alias across the origin.

use std::cell::Cell;
use std::collections::HashMap;

use crate::voxel_grid::{OCCUPIED, UNKNOWN};

const CHUNK_DIM: i32 = 16;
const CHUNK_DIM_U: usize = CHUNK_DIM as usize;
const CHUNK_BYTES: usize = CHUNK_DIM_U * CHUNK_DIM_U * CHUNK_DIM_U / 4;

type ChunkKey = [i32; 3];
type Chunk = Box<[u8; CHUNK_BYTES]>;

#[inline]
fn split_gvox(gvox: [i32; 3]) -> (ChunkKey, usize) {
    let key = [
        gvox[0].div_euclid(CHUNK_DIM),
        gvox[1].div_euclid(CHUNK_DIM),
        gvox[2].div_euclid(CHUNK_DIM),
    ];
    let lx = gvox[0].rem_euclid(CHUNK_DIM) as usize;
    let ly = gvox[1].rem_euclid(CHUNK_DIM) as usize;
    let lz = gvox[2].rem_euclid(CHUNK_DIM) as usize;
    (key, (lz * CHUNK_DIM_U + ly) * CHUNK_DIM_U + lx)
}

#[inline]
fn read_slot(chunk: &[u8; CHUNK_BYTES], linear: usize) -> u8 {
    (chunk[linear >> 2] >> (((linear & 3) * 2) as u32)) & 0b11
}

#[inline]
fn write_slot(chunk: &mut [u8; CHUNK_BYTES], linear: usize, state: u8) {
    let byte = linear >> 2;
    let shift = ((linear & 3) * 2) as u32;
    let mask = 0b11u8 << shift;
    chunk[byte] = (chunk[byte] & !mask) | ((state & 0b11) << shift);
}

pub struct WorldMemory {
    chunks: HashMap<ChunkKey, Chunk>,
    /// Most recently used chunk; its key is never also in `chunks`.
    hot: Option<(ChunkKey, Chunk)>,
}

impl WorldMemory {
    pub fn new() -> Self {
        Self {
            chunks: HashMap::new(),
            hot: None,
        }
    }

    pub fn store(&mut self, gvox: [i32; 3], state: u8) {
        debug_assert!(
            state <= OCCUPIED,
            "WorldMemory::store: state {state} exceeds OCCUPIED (2) — the 0b11 \
             encoding is RESERVED (the v1.1 uniform-chunk-compression hook) \
             and must never be produced",
        );
        let (key, linear) = split_gvox(gvox);
        if !self.hot_is(key) {
            self.flush_hot();
            match self.chunks.remove(&key) {
                Some(chunk) => self.hot = Some((key, chunk)),
                None => {
                    if state == UNKNOWN {
                        return;
                    }
                    self.hot = Some((key, Box::new([0u8; CHUNK_BYTES])));
                }
            }
        }
        let (_, chunk) = self.hot.as_mut().expect("hot slot was just filled");
        write_slot(chunk, linear, state);
    }

    #[cfg(test)]
    pub fn load(&self, gvox: [i32; 3]) -> u8 {
        let (key, linear) = split_gvox(gvox);
        if let Some((hot_key, chunk)) = &self.hot {
            if *hot_key == key {
                return read_slot(chunk, linear);
            }
        }
        match self.chunks.get(&key) {
            Some(chunk) => read_slot(chunk, linear),
            None => UNKNOWN,
        }
    }

    /// Like `load`, but moves the chunk into the hot slot; logical contents never change.
    pub(crate) fn load_hot(&mut self, gvox: [i32; 3]) -> u8 {
        let (key, linear) = split_gvox(gvox);
        if !self.hot_is(key) {
            self.flush_hot();
            match self.chunks.remove(&key) {
                Some(chunk) => self.hot = Some((key, chunk)),
                None => return UNKNOWN,
            }
        }
        let (_, chunk) = self.hot.as_ref().expect("hot slot was just filled");
        read_slot(chunk, linear)
    }

    #[cfg(test)]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len() + usize::from(self.hot.is_some())
    }

    #[cfg(test)]
    pub(crate) fn snapshot_for_test(&self) -> Vec<(ChunkKey, [u8; CHUNK_BYTES])> {
        let mut all: Vec<(ChunkKey, [u8; CHUNK_BYTES])> =
            self.chunks.iter().map(|(k, c)| (*k, **c)).collect();
        if let Some((k, c)) = &self.hot {
            all.push((*k, **c));
        }
        all.sort_unstable_by_key(|(k, _)| *k);
        all
    }

    fn chunk(&self, key: ChunkKey) -> Option<&[u8; CHUNK_BYTES]> {
        match &self.hot {
            Some((k, c)) if *k == key => Some(&**c),
            _ => self.chunks.get(&key).map(|c| &**c),
        }
    }

    fn hot_is(&self, key: ChunkKey) -> bool {
        matches!(&self.hot, Some((k, _)) if *k == key)
    }

    fn flush_hot(&mut self) {
        if let Some((k, c)) = self.hot.take() {
            self.chunks.insert(k, c);
        }
    }
}

impl Default for WorldMemory {
    fn default() -> Self {
        Self::new()
    }
}

type ChunkRef<'a> = Option<&'a [u8; CHUNK_BYTES]>;

/// Read-only view of a `WorldMemory`; the `Cell` cache lets a `Fn` walk predicate use it.
pub(crate) struct MemoryReader<'a> {
    mem: &'a WorldMemory,
    last: Cell<Option<(ChunkKey, ChunkRef<'a>)>>,
}

impl<'a> MemoryReader<'a> {
    pub(crate) fn new(mem: &'a WorldMemory) -> Self {
        Self {
            mem,
            last: Cell::new(None),
        }
    }

    pub(crate) fn load(&self, gvox: [i32; 3]) -> u8 {
        let (key, linear) = split_gvox(gvox);
        let chunk = match self.last.get() {
            Some((k, c)) if k == key => c,
            _ => {
                let c = self.mem.chunk(key);
                self.last.set(Some((key, c)));
                c
            }
        };
        chunk.map_or(UNKNOWN, |c| read_slot(c, linear))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_bridge::compute_gains;
    use crate::voxel_grid::{VoxelGrid, FREE};

    fn boundary_coords() -> Vec<[i32; 3]> {
        const AXIS_VALUES: [i32; 9] = [0, 1, 2, 3, 15, 16, -1, -16, -17];
        let mut coords: Vec<[i32; 3]> = Vec::new();
        for &v in &AXIS_VALUES {
            for axis in 0..3 {
                let mut c = [0i32; 3];
                c[axis] = v;
                if !coords.contains(&c) {
                    coords.push(c);
                }
            }
        }
        coords
    }

    #[test]
    fn test_world_memory_pack_roundtrip_all_states_across_chunk_boundaries() {
        let coords = boundary_coords();

        for &state in &[FREE, OCCUPIED] {
            let mut mem = WorldMemory::new();
            for &c in &coords {
                mem.store(c, state);
            }
            for &c in &coords {
                assert_eq!(
                    mem.load(c),
                    state,
                    "uniform state {state} round-trip failed at {c:?}"
                );
            }
        }

        let mut mem = WorldMemory::new();
        let state_for = |i: usize| if i.is_multiple_of(2) { FREE } else { OCCUPIED };
        for (i, &c) in coords.iter().enumerate() {
            mem.store(c, state_for(i));
        }
        for (i, &c) in coords.iter().enumerate() {
            assert_eq!(
                mem.load(c),
                state_for(i),
                "alternating round-trip failed at {c:?} — cross-slot clobber \
                 or wrong shift/mask/byte index"
            );
        }

        for &c in &coords {
            for axis in 0..3 {
                for delta in [-1i32, 1] {
                    let mut n = c;
                    n[axis] += delta;
                    if !coords.contains(&n) {
                        assert_eq!(
                            mem.load(n),
                            UNKNOWN,
                            "unstored neighbor {n:?} of {c:?} is not UNKNOWN — \
                             a packed write leaked across slots/bytes/chunks"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_world_memory_load_absent_is_unknown_and_zero_chunks() {
        let mut mem = WorldMemory::new();
        let probes: [[i32; 3]; 6] = [
            [0, 0, 0],
            [7, 3, 1],
            [-1, -1, -1],
            [123, -456, 789],
            [1_000_000, -1_000_000, 32_768],
            [i32::MAX / 32, i32::MIN / 32, 0],
        ];
        for &p in &probes {
            assert_eq!(
                mem.load(p),
                UNKNOWN,
                "absent memory must load UNKNOWN at {p:?}"
            );
        }
        assert_eq!(mem.chunk_count(), 0, "load must never allocate");
        for &p in &probes {
            assert_eq!(mem.load_hot(p), UNKNOWN);
        }
        assert_eq!(mem.chunk_count(), 0, "load_hot must never allocate");
    }

    #[test]
    fn test_world_memory_store_unknown_never_allocates() {
        let mut mem = WorldMemory::new();
        for &c in &[[0, 0, 0], [40, 40, 40], [-100, 5, 7]] {
            mem.store(c, UNKNOWN);
        }
        assert_eq!(
            mem.chunk_count(),
            0,
            "storing UNKNOWN allocated a chunk — lazy-alloc rule violated"
        );

        mem.store([0, 0, 0], FREE);
        assert_eq!(mem.chunk_count(), 1);
        mem.store([1, 0, 0], FREE);
        mem.store([1, 0, 0], UNKNOWN);
        assert_eq!(
            mem.load([1, 0, 0]),
            UNKNOWN,
            "UNKNOWN write into an existing chunk must land"
        );
        assert_eq!(
            mem.load([0, 0, 0]),
            FREE,
            "neighbor slot must survive the UNKNOWN write"
        );
        assert_eq!(mem.chunk_count(), 1);
    }

    #[test]
    fn test_world_memory_chunk_growth_matches_analytic_bound() {
        let mut mem = WorldMemory::new();
        for z in 0..20 {
            for y in 0..20 {
                for x in 0..20 {
                    mem.store([x, y, z], FREE);
                }
            }
        }
        assert_eq!(
            mem.chunk_count(),
            8,
            "chunk growth diverged from the analytic bound — key aliasing or duplication"
        );
        for z in 0..20 {
            for y in 0..20 {
                for x in 0..20 {
                    mem.store([x, y, z], OCCUPIED);
                }
            }
        }
        assert_eq!(
            mem.chunk_count(),
            8,
            "re-storing the same region grew the store — duplicate keys"
        );
    }

    #[test]
    fn test_world_memory_last_write_wins() {
        let g = [37, -12, 100];

        let mut mem = WorldMemory::new();
        mem.store(g, FREE);
        mem.store(g, OCCUPIED);
        assert_eq!(mem.load(g), OCCUPIED, "FREE→OCCUPIED: last write must win");

        let mut mem = WorldMemory::new();
        mem.store(g, OCCUPIED);
        mem.store(g, FREE);
        assert_eq!(mem.load(g), FREE, "OCCUPIED→FREE: last write must win");

        mem.store([5000, 5000, 5000], OCCUPIED);
        assert_eq!(
            mem.load(g),
            FREE,
            "last write lost across a hot-chunk eviction"
        );
    }

    #[test]
    fn test_world_memory_negative_keys_do_not_alias() {
        for axis in 0..3 {
            let mk = |v: i32| {
                let mut c = [0i32; 3];
                c[axis] = v;
                c
            };
            let mut mem = WorldMemory::new();
            mem.store(mk(-1), FREE);
            mem.store(mk(0), OCCUPIED);
            mem.store(mk(-16), OCCUPIED);
            mem.store(mk(-17), FREE);
            mem.store(mk(15), FREE);
            mem.store(mk(16), OCCUPIED);

            assert_eq!(mem.load(mk(-1)), FREE, "axis {axis}: GVox -1 aliased");
            assert_eq!(mem.load(mk(0)), OCCUPIED, "axis {axis}: GVox 0 aliased");
            assert_eq!(mem.load(mk(-16)), OCCUPIED, "axis {axis}: GVox -16 aliased");
            assert_eq!(mem.load(mk(-17)), FREE, "axis {axis}: GVox -17 aliased");
            assert_eq!(mem.load(mk(15)), FREE, "axis {axis}: GVox 15 aliased");
            assert_eq!(mem.load(mk(16)), OCCUPIED, "axis {axis}: GVox 16 aliased");
        }
    }

    #[test]
    fn test_s35_memory_reader_answers_load_and_never_mutates() {
        let mut mem = WorldMemory::new();
        let mut rng = crate::sampler::Pcg32::new(0x5335_0001);
        let coord =
            |rng: &mut crate::sampler::Pcg32| [0, 1, 2].map(|_| (rng.next_u32() % 48) as i32 - 24);
        for i in 0..4000 {
            let c = coord(&mut rng);
            if c[0] < 16 {
                // leave the +x chunk column absent
                mem.store(c, if i % 3 == 0 { OCCUPIED } else { FREE });
            }
        }
        let (chunks, snap) = (mem.chunk_count(), mem.snapshot_for_test());
        let hot_before = mem.hot.as_ref().map(|(k, _)| *k);
        let reader = MemoryReader::new(&mem);
        let mut seen = [0usize; 3];
        for _ in 0..20_000 {
            let c = coord(&mut rng);
            let got = reader.load(c);
            assert_eq!(got, mem.load(c), "reader != load at {c:?}");
            seen[got as usize] += 1;
        }
        assert!(
            seen.iter().all(|&n| n > 100),
            "every state probed: {seen:?}"
        );
        assert_eq!(mem.chunk_count(), chunks, "the reader allocated");
        assert_eq!(mem.snapshot_for_test(), snap, "the reader changed contents");
        assert_eq!(
            mem.hot.as_ref().map(|(k, _)| *k),
            hot_before,
            "the hot slot moved"
        );
    }

    fn cuda_available() -> bool {
        std::env::var("CUDA_AVAILABLE").is_ok()
    }

    #[test]
    #[ignore]
    fn test_world_memory_kills_recenter_treadmill_gain() {
        if !cuda_available() {
            return;
        }

        let build = |memory_on: bool| {
            let mut g = VoxelGrid::new(100, 100, 50, 0.2);
            if memory_on {
                g.enable_world_memory();
            }
            for iz in 0..25 {
                for iy in 0..100 {
                    for ix in 0..100 {
                        g.set_voxel(ix, iy, iz, FREE);
                    }
                }
            }
            g
        };
        // Shifts < grid size: a full-window jump captures nothing.
        let roundtrip = |g: &mut VoxelGrid| {
            g.recenter(22.0, 10.0, 5.0);
            g.recenter(34.0, 10.0, 5.0);
            g.recenter(22.0, 10.0, 5.0);
            g.recenter(10.0, 10.0, 5.0);
        };
        let band = Some((0.1_f32, 4.5_f32));

        let mut on = build(true);
        let cand = on.grid_to_world(50, 50, 12);
        let candidates = vec![[cand.0, cand.1, cand.2]];

        let gain_pre =
            compute_gains(&on, &candidates, 40, band).expect("CUDA launch failed (pre)")[0];
        assert_eq!(
            gain_pre, 0,
            "all-FREE in-band sweep must score 0 pre-recenter (fixture regression)"
        );
        let data_pre: Vec<u8> = on.data().to_vec();

        roundtrip(&mut on);

        assert_eq!(
            on.data(),
            &data_pre[..],
            "data() not byte-identical after the away-and-back round trip — \
             the restore failed before the kernel was even involved"
        );
        let gain_post =
            compute_gains(&on, &candidates, 40, band).expect("CUDA launch failed (post)")[0];
        assert_eq!(
            gain_post, gain_pre,
            "memory-ON gain changed across the round trip ({gain_pre} → {gain_post}) — \
             the treadmill survived somewhere in capture→store→load→fill→staging→kernel"
        );

        let mut off = build(false);
        roundtrip(&mut off);
        let gain_off =
            compute_gains(&off, &candidates, 40, band).expect("CUDA launch failed (off)")[0];
        assert!(
            gain_off > 50,
            "memory-None post-round-trip gain {gain_off} not above G_min=50 — \
             the parent pathology no longer reproduces (legacy path changed?)"
        );
        assert!(
            gain_off > gain_post,
            "memory-None gain {gain_off} not strictly above memory-ON gain {gain_post}"
        );
    }

    #[test]
    #[ignore]
    fn test_novelty_gain_preserved_with_memory_enabled() {
        if !cuda_available() {
            return;
        }

        let mut g = VoxelGrid::new(100, 100, 50, 0.2);
        g.enable_world_memory();
        for iz in 0..25 {
            for iy in 0..100 {
                for ix in 0..50 {
                    g.set_voxel(ix, iy, iz, FREE);
                }
            }
        }
        let cand = g.grid_to_world(48, 50, 12);
        let gains = compute_gains(&g, &[[cand.0, cand.1, cand.2]], 40, Some((0.1, 4.5)))
            .expect("CUDA launch failed");
        assert!(
            gains[0] > 50,
            "edge-of-novelty candidate scored {} <= G_min=50 with memory enabled — \
             over-correction is suppressing genuine UNKNOWN (the failure direction \
             U8 guards at the data level, expressed at the gain level)",
            gains[0],
        );
    }
}
