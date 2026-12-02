// SPDX-License-Identifier: Apache-2.0
// Rust FFI to the CUDA raycast kernel.
// Stages the voxel grid and candidates in unified memory and returns per-candidate gains.

use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr;

use crate::voxel_grid::VoxelGrid;

const CUDA_MEM_ATTACH_GLOBAL: u32 = 0x01;

extern "C" {
    fn cudaMallocManaged(dev_ptr: *mut *mut c_void, size: usize, flags: u32) -> i32;
    fn cudaFree(dev_ptr: *mut c_void) -> i32;
}

// Signature must match the C declaration exactly.

extern "C" {
    fn aether_launch_raycast(
        grid: *const u8,
        dim_x: u32,
        dim_y: u32,
        dim_z: u32,
        resolution: f32,
        origin_x: f32,
        origin_y: f32,
        origin_z: f32,
        candidates_xyz: *const f32,
        num_candidates: u32,
        max_ray_length: u32,
        band_lo_iz: i32,
        band_hi_iz: i32,
        gains_out: *mut u32,
    ) -> i32;
}

pub struct CudaBuffer<T> {
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T> CudaBuffer<T> {
    pub fn new(len: usize) -> Result<Self, i32> {
        let mut raw: *mut c_void = ptr::null_mut();
        let bytes = len * std::mem::size_of::<T>();
        // SAFETY: raw is a valid out-pointer and the flag is the documented default.
        let err = unsafe { cudaMallocManaged(&mut raw, bytes, CUDA_MEM_ATTACH_GLOBAL) };
        if err != 0 {
            return Err(err);
        }
        Ok(Self {
            ptr: raw as *mut T,
            len,
            _marker: PhantomData,
        })
    }

    pub fn as_slice(&self) -> &[T] {
        // SAFETY: ptr holds `len` Ts from cudaMallocManaged; unified memory is host-accessible.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: same as as_slice; &mut self proves exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }
}

impl<T> Drop for CudaBuffer<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: ptr came from cudaMallocManaged and has not been freed yet.
            unsafe {
                let _ = cudaFree(self.ptr as *mut c_void);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

/// World-z band to inclusive grid-z index band, using the kernel's floor convention.
/// None maps to (i32::MIN, i32::MAX), which disables the band.
pub(crate) fn band_world_to_z_idx(
    band: Option<(f32, f32)>,
    origin_z: f32,
    resolution: f32,
) -> (i32, i32) {
    match band {
        None => (i32::MIN, i32::MAX),
        Some((lo, hi)) => (
            ((lo - origin_z) / resolution).floor() as i32,
            ((hi - origin_z) / resolution).floor() as i32,
        ),
    }
}

/// True when the band's index range misses [0, dim_z - 1]; never true for a disabled band.
pub(crate) fn band_window_intersection_is_empty(
    band: Option<(f32, f32)>,
    origin_z: f32,
    resolution: f32,
    dim_z: usize,
) -> bool {
    let (lo_iz, hi_iz) = band_world_to_z_idx(band, origin_z, resolution);
    lo_iz.max(0) > hi_iz.min(dim_z as i32 - 1)
}

/// UNKNOWN voxels seen by 64 GPU rays from each candidate, one count per candidate.
/// `band` limits counting to a world-z slab; voxels outside it are passed, not counted.
pub fn compute_gains(
    grid: &VoxelGrid,
    candidates: &[[f32; 3]],
    max_ray_length: u32,
    band: Option<(f32, f32)>,
) -> Result<Vec<u32>, i32> {
    let num_candidates = candidates.len();
    if num_candidates == 0 {
        return Ok(Vec::new());
    }

    let (dim_x, dim_y, dim_z) = grid.dims();
    let (origin_x, origin_y, origin_z) = grid.origin();
    let resolution = grid.resolution();
    let grid_data = grid.data();

    // Per launch, so the band tracks the current origin after a recenter.
    let (band_lo_iz, band_hi_iz) = band_world_to_z_idx(band, origin_z, resolution);

    let mut grid_buf = CudaBuffer::<u8>::new(grid_data.len())?;
    let mut cand_buf = CudaBuffer::<f32>::new(num_candidates * 3)?;
    let mut gain_buf = CudaBuffer::<u32>::new(num_candidates)?;

    grid_buf.as_mut_slice().copy_from_slice(grid_data);

    {
        let cand_slice = cand_buf.as_mut_slice();
        for (i, c) in candidates.iter().enumerate() {
            cand_slice[i * 3] = c[0];
            cand_slice[i * 3 + 1] = c[1];
            cand_slice[i * 3 + 2] = c[2];
        }
    }

    // SAFETY: buffer sizes match what the kernel expects and it bounds-checks every read.
    let err = unsafe {
        aether_launch_raycast(
            grid_buf.as_ptr(),
            dim_x as u32,
            dim_y as u32,
            dim_z as u32,
            resolution,
            origin_x,
            origin_y,
            origin_z,
            cand_buf.as_ptr(),
            num_candidates as u32,
            max_ray_length,
            band_lo_iz,
            band_hi_iz,
            gain_buf.as_mut_ptr(),
        )
    };

    if err != 0 {
        return Err(err);
    }

    Ok(gain_buf.as_slice().to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel_grid::{FREE, OCCUPIED, UNKNOWN};

    fn cuda_available() -> bool {
        std::env::var("CUDA_AVAILABLE").is_ok()
    }

    #[test]
    #[ignore]
    fn test_cuda_does_not_crash() {
        if !cuda_available() {
            return;
        }

        let mut grid = VoxelGrid::new(10, 10, 5, 1.0);
        grid.set_voxel(5, 5, 2, OCCUPIED);

        let candidates = vec![
            [1.0, 1.0, 0.5],
            [2.0, 2.0, 0.5],
            [3.0, 3.0, 0.5],
            [4.0, 4.0, 0.5],
        ];

        let gains = compute_gains(&grid, &candidates, 5, None).expect("CUDA launch failed");
        assert_eq!(gains.len(), 4);
    }

    #[test]
    #[ignore]
    fn test_cuda_gain_unknown_beats_occupied() {
        if !cuda_available() {
            return;
        }

        let dim_x = 20;
        let dim_y = 20;
        let dim_z = 10;
        let mut grid = VoxelGrid::new(dim_x, dim_y, dim_z, 1.0);
        for ix in 10..dim_x {
            for iy in 0..dim_y {
                for iz in 0..dim_z {
                    grid.set_voxel(ix, iy, iz, OCCUPIED);
                }
            }
        }

        assert_eq!(grid.get_voxel(5, 10, 5), UNKNOWN);
        assert_eq!(grid.get_voxel(15, 10, 5), OCCUPIED);

        let candidates = vec![[5.0, 10.0, 5.0], [15.0, 10.0, 5.0]];

        let gains = compute_gains(&grid, &candidates, 8, None).expect("CUDA launch failed");
        assert_eq!(gains.len(), 2);
        assert!(
            gains[0] > gains[1],
            "UNKNOWN-region candidate should outrank OCCUPIED-region candidate \
             (gains[0]={}, gains[1]={})",
            gains[0],
            gains[1],
        );
    }

    #[test]
    #[ignore]
    fn test_oob_exit_yields_zero_gain_on_all_free_grid() {
        if !cuda_available() {
            return;
        }

        let (dim_x, dim_y, dim_z) = (100, 100, 50);
        let mut grid = VoxelGrid::new(dim_x, dim_y, dim_z, 0.2);
        for iz in 0..dim_z {
            for iy in 0..dim_y {
                for ix in 0..dim_x {
                    grid.set_voxel(ix, iy, iz, FREE);
                }
            }
        }

        let near_face = grid.grid_to_world(2, 50, 25);
        let center = grid.grid_to_world(50, 50, 25);
        let candidates = vec![
            [near_face.0, near_face.1, near_face.2],
            [center.0, center.1, center.2],
        ];

        let gains = compute_gains(&grid, &candidates, 40, None).expect("CUDA launch failed");
        assert_eq!(gains.len(), 2);

        assert_eq!(
            gains[0], 0,
            "near-face candidate minted gain on an all-FREE grid (gains[0]={}): \
             the EX2 OOB termination REGRESSED — check read_voxel's VOXEL_OOB \
             sentinel and the OOB break in all three march branches of \
             cuda/raycast_kernel.cu (this candidate's exiting rays span all \
             three driving branches; a count-then-break ordering bug also \
             lands here)",
            gains[0],
        );
        assert_eq!(
            gains[1], 0,
            "grid-center candidate minted gain on an all-FREE grid \
             (gains[1]={}): the VERTICAL component of the EX2 OOB termination \
             REGRESSED — check the z-driving march branch's VOXEL_OOB break in \
             cuda/raycast_kernel.cu (this candidate has zero lateral exits; \
             only z-face exits can mint here)",
            gains[1],
        );
    }

    #[test]
    #[ignore]
    fn test_cuda_gain_center_beats_near_face_on_all_unknown_grid() {
        if !cuda_available() {
            return;
        }

        let grid = VoxelGrid::new(100, 100, 50, 0.2);

        let a = grid.grid_to_world(2, 50, 25);
        let b = grid.grid_to_world(50, 50, 25);
        let e0 = grid.grid_to_world(0, 50, 25);
        let e1 = grid.grid_to_world(99, 50, 25);
        let candidates = vec![
            [a.0, a.1, a.2],
            [b.0, b.1, b.2],
            [e0.0, e0.1, e0.2],
            [e1.0, e1.1, e1.2],
        ];

        let gains = compute_gains(&grid, &candidates, 40, None).expect("CUDA launch failed");
        assert_eq!(gains.len(), 4);

        assert!(
            gains[0] > 0,
            "near-face candidate scored 0 on an all-UNKNOWN grid: the EX2 fix \
             OVERCORRECTED — in-grid UNKNOWN is no longer counted",
        );
        assert!(
            gains[0] < gains[1],
            "near-face candidate (gain {}) must score STRICTLY LESS than the \
             grid-center candidate (gain {}) on an all-UNKNOWN grid: post-fix, \
             gain reflects observable IN-GRID volume (A's -x ray family exits \
             at offset -3; B reaches no x/y face within budget). EXACT \
             equality is the pre-fix signature — every ray counting its \
             position-independent full driving-axis delta, OOB steps included",
            gains[0],
            gains[1],
        );
        assert!(
            gains[2] > 0,
            "boundary-layer candidate E0 at x-index 0 scored 0 on an \
             all-UNKNOWN grid: index 0 is being treated as OOB — off-by-one \
             (`<= 0`) in read_voxel's bounds test in cuda/raycast_kernel.cu",
        );
        assert!(
            gains[3] > 0,
            "boundary-layer candidate E1 at x-index dim_x-1 scored 0 on an \
             all-UNKNOWN grid: index dim-1 is being treated as OOB — \
             off-by-one (`>= dim-1`) in read_voxel's bounds test in \
             cuda/raycast_kernel.cu",
        );
    }

    fn splitmix64(seed: u64) -> u64 {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn pack_voxel(ix: usize, iy: usize, iz: usize) -> u64 {
        (ix as u64) | ((iy as u64) << 16) | ((iz as u64) << 32)
    }

    const FIXTURE_SEED: u64 = 42;

    const CAND_AXES_XY: [usize; 5] = [2, 12, 50, 87, 97];
    const CAND_AXES_Z: [usize; 4] = [2, 12, 18, 23];

    fn build_golden_fixture() -> (VoxelGrid, Vec<[f32; 3]>) {
        let (dim_x, dim_y, dim_z) = (100, 100, 50);
        let mut grid = VoxelGrid::new(dim_x, dim_y, dim_z, 0.2);

        for iz in 0..dim_z {
            let layer = if iz < 25 { FREE } else { UNKNOWN };
            for iy in 0..dim_y {
                for ix in 0..dim_x {
                    grid.set_voxel(ix, iy, iz, layer);
                }
            }
        }

        for iz in 0..dim_z {
            for iy in 0..dim_y {
                for ix in 0..dim_x {
                    if splitmix64(FIXTURE_SEED ^ pack_voxel(ix, iy, iz)).is_multiple_of(33) {
                        grid.set_voxel(ix, iy, iz, OCCUPIED);
                    }
                }
            }
        }

        for &ix in &CAND_AXES_XY {
            for &iy in &CAND_AXES_XY {
                for &iz in &CAND_AXES_Z {
                    grid.set_voxel(ix, iy, iz, FREE);
                }
            }
        }

        let mut candidates: Vec<[f32; 3]> = Vec::with_capacity(100);
        for &ix in &CAND_AXES_XY {
            for &iy in &CAND_AXES_XY {
                for &iz in &CAND_AXES_Z {
                    let (wx, wy, wz) = grid.grid_to_world(ix, iy, iz);
                    candidates.push([wx, wy, wz]);
                }
            }
        }

        (grid, candidates)
    }

    #[test]
    #[ignore]
    fn test_gain_fixture_is_deterministic_and_nondegenerate() {
        if !cuda_available() {
            return;
        }

        let (grid, candidates) = build_golden_fixture();

        assert_eq!(candidates.len(), 100, "candidate lattice must be 5*5*4");
        for (i, c) in candidates.iter().enumerate() {
            let (gx, gy, gz) = grid
                .world_to_grid(c[0], c[1], c[2])
                .unwrap_or_else(|| panic!("candidate {i} fell outside the grid"));
            assert_eq!(
                grid.get_voxel(gx, gy, gz),
                FREE,
                "candidate {i}'s enclosing voxel ({gx},{gy},{gz}) is not FREE \
                 — a fixture edit buried a candidate (dead, always-zero row)",
            );
        }

        let gains =
            compute_gains(&grid, &candidates, 40, None).expect("CUDA launch failed (run 1)");
        let gains_rerun =
            compute_gains(&grid, &candidates, 40, None).expect("CUDA launch failed (run 2)");
        assert_eq!(
            gains, gains_rerun,
            "compute_gains is NONDETERMINISTIC across identical consecutive \
             runs — production gain/streak behaviour at the planner's \
             LOCAL->GLOBAL hysteresis is flappy; find the nondeterminism \
             (kernel race, staging bug, or reused-buffer garbage)",
        );

        assert!(
            gains.iter().any(|&g| g > 0),
            "all 100 fixture gains are zero — the fixture is degenerate",
        );
        assert!(
            gains.iter().any(|&g| g != gains[0]),
            "all 100 fixture gains are identical ({}) — the fixture is degenerate",
            gains[0],
        );
    }

    #[test]
    #[ignore]
    fn test_band_disabled_equals_huge_band_elementwise() {
        if !cuda_available() {
            return;
        }

        let (grid, candidates) = build_golden_fixture();

        let disabled =
            compute_gains(&grid, &candidates, 40, None).expect("CUDA launch failed (None)");
        let inf_band = compute_gains(
            &grid,
            &candidates,
            40,
            Some((f32::NEG_INFINITY, f32::INFINITY)),
        )
        .expect("CUDA launch failed (±inf band)");
        let huge_band = compute_gains(&grid, &candidates, 40, Some((-1e12, 1e12)))
            .expect("CUDA launch failed (±1e12 band)");

        assert_eq!(
            disabled, inf_band,
            "band=None and band=±inf diverged — the disabled encoding is not \
             vacuous (check None mapping, ±inf saturation, the kernel's count \
             predicate at the INT extremes, the early-exit, and extern-decl \
             arg order)",
        );
        assert_eq!(
            disabled, huge_band,
            "band=None and band=±1e12 diverged — huge-finite saturation no \
             longer lands on (i32::MIN, i32::MAX)",
        );
    }

    #[test]
    #[ignore]
    fn test_band_kills_ceiling_void_gain() {
        if !cuda_available() {
            return;
        }

        let (dim_x, dim_y, dim_z) = (100, 100, 50);
        let mut grid = VoxelGrid::new(dim_x, dim_y, dim_z, 0.2);
        for iz in 0..dim_z {
            let layer = if iz < 25 { FREE } else { UNKNOWN };
            for iy in 0..dim_y {
                for ix in 0..dim_x {
                    grid.set_voxel(ix, iy, iz, layer);
                }
            }
        }

        let c = grid.grid_to_world(50, 50, 12);
        let candidates = vec![[c.0, c.1, c.2]];

        let band_off =
            compute_gains(&grid, &candidates, 40, None).expect("CUDA launch failed (band off)");
        let band_on = compute_gains(&grid, &candidates, 40, Some((0.1, 4.5)))
            .expect("CUDA launch failed (band on)");

        // 50 is the planner's default gain threshold.
        assert!(
            band_off[0] >= 50,
            "band-off gain {} fell below G_min=50 — the L1 fixture no longer \
             reproduces the ceiling-void leak (fixture or kernel regression)",
            band_off[0],
        );
        assert_eq!(
            band_on[0], 0,
            "band-on gain {} != 0 on an all-FREE in-band volume — the band \
             predicate leaks out-of-band UNKNOWN into the count",
            band_on[0],
        );
    }

    #[test]
    #[ignore]
    fn test_band_skips_out_of_band_voxels_without_breaking() {
        if !cuda_available() {
            return;
        }

        let (dim_x, dim_y, dim_z) = (100, 100, 50);
        let mut grid = VoxelGrid::new(dim_x, dim_y, dim_z, 0.2);
        for iz in 0..dim_z {
            let layer = if iz < 20 { FREE } else { UNKNOWN };
            for iy in 0..dim_y {
                for ix in 0..dim_x {
                    grid.set_voxel(ix, iy, iz, layer);
                }
            }
        }

        let c = grid.grid_to_world(50, 50, 5);
        let candidates = vec![[c.0, c.1, c.2]];

        let band_on = compute_gains(&grid, &candidates, 40, Some((4.1, 5.9)))
            .expect("CUDA launch failed (band on)");
        let band_off =
            compute_gains(&grid, &candidates, 40, None).expect("CUDA launch failed (band off)");

        assert!(
            band_on[0] > 0,
            "below-band candidate scored 0 with the band on — out-of-band \
             voxels are being BROKEN on instead of SKIPPED (check the count \
             predicate and the monotone early-exit's direction terms in \
             cuda/raycast_kernel.cu)",
        );
        assert!(
            band_on[0] < band_off[0],
            "band-on gain {} not strictly below band-off gain {} — the band \
             predicate is dead (out-of-band UNKNOWN above iz 29 leaked into \
             the banded count)",
            band_on[0],
            band_off[0],
        );
    }

    #[test]
    #[ignore]
    fn test_occupied_breaks_ray_regardless_of_band() {
        if !cuda_available() {
            return;
        }

        let (dim_x, dim_y, dim_z) = (100, 100, 50);
        let mut grid = VoxelGrid::new(dim_x, dim_y, dim_z, 0.2);
        for iz in 0..dim_z {
            let layer = if iz < 20 { FREE } else { UNKNOWN };
            for iy in 0..dim_y {
                for ix in 0..dim_x {
                    grid.set_voxel(ix, iy, iz, layer);
                }
            }
        }
        for iy in 0..dim_y {
            for ix in 0..dim_x {
                grid.set_voxel(ix, iy, 15, OCCUPIED);
            }
        }

        let c = grid.grid_to_world(50, 50, 5);
        let candidates = vec![[c.0, c.1, c.2]];

        let band_on = compute_gains(&grid, &candidates, 40, Some((4.1, 5.9)))
            .expect("CUDA launch failed (band on)");
        let band_off =
            compute_gains(&grid, &candidates, 40, None).expect("CUDA launch failed (band off)");

        assert_eq!(
            band_on[0], 0,
            "band-on gain {} != 0 behind a full occluder — out-of-band \
             OCCUPIED is being skipped instead of breaking the ray (the \
             OCCUPIED break must run BEFORE the band predicate matters)",
            band_on[0],
        );
        assert_eq!(
            band_off[0], 0,
            "band-off gain {} != 0 behind a full occluder — the EX2/occlusion \
             termination regressed independently of the band",
            band_off[0],
        );
    }

    #[test]
    #[ignore]
    fn test_oob_exit_stays_zero_gain_with_band_enabled() {
        if !cuda_available() {
            return;
        }

        let (dim_x, dim_y, dim_z) = (100, 100, 50);
        let mut grid = VoxelGrid::new(dim_x, dim_y, dim_z, 0.2);
        for iz in 0..dim_z {
            for iy in 0..dim_y {
                for ix in 0..dim_x {
                    grid.set_voxel(ix, iy, iz, FREE);
                }
            }
        }

        let near_face = grid.grid_to_world(2, 50, 25);
        let center = grid.grid_to_world(50, 50, 25);
        let candidates = vec![
            [near_face.0, near_face.1, near_face.2],
            [center.0, center.1, center.2],
            [-5.0, -5.0, 5.1],
        ];

        let gains =
            compute_gains(&grid, &candidates, 40, Some((4.1, 5.9))).expect("CUDA launch failed");
        assert_eq!(gains.len(), 3);

        assert_eq!(
            gains[0], 0,
            "near-face candidate minted gain {} on an all-FREE grid with the \
             band ENABLED — band plumbing resurrected leak L2 (check the \
             count predicate and enabled-path arg order)",
            gains[0],
        );
        assert_eq!(
            gains[1], 0,
            "grid-center candidate minted gain {} on an all-FREE grid with \
             the band ENABLED — vertical-exit counting regressed on the \
             enabled path",
            gains[1],
        );
        assert_eq!(
            gains[2], 0,
            "out-of-grid candidate minted gain {} — its rays must break on \
             their very first read (read_voxel VOXEL_OOB corollary)",
            gains[2],
        );
    }

    #[test]
    #[ignore]
    fn test_banded_gain_equals_unbanded_gain_on_band_masked_grid() {
        if !cuda_available() {
            return;
        }

        let (grid_g, candidates) = build_golden_fixture();

        // Band (0.1, 4.5) m is iz 0..=22, so iz 23 and up is out of band.
        let (mut grid_masked, _) = build_golden_fixture();
        let (dim_x, dim_y, dim_z) = grid_masked.dims();
        for iz in 23..dim_z {
            for iy in 0..dim_y {
                for ix in 0..dim_x {
                    if grid_masked.get_voxel(ix, iy, iz) == UNKNOWN {
                        grid_masked.set_voxel(ix, iy, iz, FREE);
                    }
                }
            }
        }
        let _ = dim_x;

        let banded = compute_gains(&grid_g, &candidates, 40, Some((0.1, 4.5)))
            .expect("CUDA launch failed (banded on G)");
        let masked_unbanded = compute_gains(&grid_masked, &candidates, 40, None)
            .expect("CUDA launch failed (unbanded on G')");

        assert_eq!(
            banded, masked_unbanded,
            "banded gains on G != unbanded gains on the band-masked G' — the \
             band is no longer exactly 'out-of-band UNKNOWN is uninteresting \
             but transparent' (band-edge off-by-one, early-exit overreach, \
             or break-on-out-of-band)",
        );
    }

    /// No ray may reach a face of either grid, or the gains would legitimately differ.
    #[test]
    #[ignore]
    fn test_band_gains_invariant_across_recenter_straddle() {
        if !cuda_available() {
            return;
        }

        let mut grid_a = VoxelGrid::new(100, 100, 50, 0.2);
        let mut grid_b = VoxelGrid::new(100, 100, 50, 0.2);
        const CHAIN: [i32; 21] = [
            -5, 3, 13, -5, 7, -3, -7, -5, -3, 5, -5, 13, -3, -7, -9, 9, 9, 7, -7, 5, -7,
        ];
        let mut k_cum: i32 = 0;
        for step in CHAIN {
            k_cum += step;
            let cz = 5.0_f32 + (k_cum as f32) * 0.2_f32;
            grid_b.recenter(10.0, 10.0, cz);
        }
        assert_eq!(k_cum, 5, "chain net shift drifted from the documented S");
        // A's z-window: [0, 10) m. B's z-window: [1, 11) m.

        {
            let mut set_both = |kx: usize, ky: usize, kz: usize, state: u8| {
                let wx = (kx as f32 + 0.5) * 0.2;
                let wy = (ky as f32 + 0.5) * 0.2;
                let wz = (kz as f32 + 0.5) * 0.2;
                let (ax, ay, az) = grid_a
                    .world_to_grid(wx, wy, wz)
                    .expect("content voxel left grid A's window");
                grid_a.set_voxel(ax, ay, az, state);
                let (bx, by, bz) = grid_b
                    .world_to_grid(wx, wy, wz)
                    .expect("content voxel left grid B's window");
                grid_b.set_voxel(bx, by, bz, state);
            };

            for kz in 7..=42 {
                for ky in 32..=67 {
                    for kx in 32..=67 {
                        set_both(kx, ky, kz, FREE);
                    }
                }
            }
            for kz in 24..=31 {
                for ky in 40..=59 {
                    for kx in 40..=59 {
                        set_both(kx, ky, kz, UNKNOWN);
                    }
                }
            }
            for kz in 15..=34 {
                for ky in 54..=55 {
                    for kx in 47..=52 {
                        set_both(kx, ky, kz, OCCUPIED);
                    }
                }
            }
        }

        let cand_voxels: [(usize, usize, usize); 5] = [
            (45, 45, 20),
            (50, 50, 21),
            (47, 53, 22),
            (54, 46, 23),
            (49, 51, 20),
        ];
        let candidates: Vec<[f32; 3]> = cand_voxels
            .iter()
            .map(|&(kx, ky, kz)| {
                [
                    (kx as f32 + 0.5) * 0.2,
                    (ky as f32 + 0.5) * 0.2,
                    (kz as f32 + 0.5) * 0.2,
                ]
            })
            .collect();

        let band = Some((3.1_f32, 5.7_f32));

        let a_banded =
            compute_gains(&grid_a, &candidates, 10, band).expect("CUDA launch failed (A banded)");
        let b_banded =
            compute_gains(&grid_b, &candidates, 10, band).expect("CUDA launch failed (B banded)");
        let a_unbanded =
            compute_gains(&grid_a, &candidates, 10, None).expect("CUDA launch failed (A None)");
        let b_unbanded =
            compute_gains(&grid_b, &candidates, 10, None).expect("CUDA launch failed (B None)");

        // Liveness guard: without a band effect the equalities below would pass vacuously.
        assert_ne!(
            a_banded, a_unbanded,
            "straddle fixture lost its band liveness — the out-of-band slab \
             part (kz 29..=31) is no longer reached/counted unbanded",
        );

        assert_eq!(
            a_banded, b_banded,
            "banded gains diverged across the recenter straddle — the band \
             conversion is not using the grid's CURRENT origin_z (or the A6 \
             snap regressed and a band edge flipped a voxel layer)",
        );
        assert_eq!(
            a_unbanded, b_unbanded,
            "unbanded gains diverged across the recenter straddle — \
             recenter/content plumbing broke independently of the band",
        );
    }

    #[test]
    fn test_band_world_to_z_idx_floor_convention_matches_kernel() {
        // 0.25 is exact in f32, so the boundary cases below carry no rounding error.
        assert_eq!(band_world_to_z_idx(Some((0.5, 1.0)), 0.0, 0.25), (2, 4));
        assert_eq!(band_world_to_z_idx(Some((0.625, 1.125)), 0.0, 0.25), (2, 4));
        assert_eq!(band_world_to_z_idx(Some((0.5, 1.0)), -1.25, 0.25), (7, 9));
        assert_eq!(band_world_to_z_idx(Some((0.1, 4.5)), -5.0, 0.2), (25, 47));
        assert_eq!(band_world_to_z_idx(Some((1.0, 0.5)), 0.0, 0.25), (4, 2));
    }

    #[test]
    fn test_band_world_to_z_idx_disabled_encoding_and_saturation() {
        assert_eq!(band_world_to_z_idx(None, 0.0, 0.2), (i32::MIN, i32::MAX));
        assert_eq!(
            band_world_to_z_idx(None, -123.4, 0.05),
            (i32::MIN, i32::MAX)
        );
        assert_eq!(
            band_world_to_z_idx(Some((f32::NEG_INFINITY, f32::INFINITY)), 3.7, 0.2),
            (i32::MIN, i32::MAX)
        );
        assert_eq!(
            band_world_to_z_idx(Some((-1e12, 1e12)), 0.0, 0.2),
            (i32::MIN, i32::MAX)
        );
        // The saturating cast maps NaN to 0; init validation rejects non-finite bands first.
        assert_eq!(
            band_world_to_z_idx(Some((f32::NAN, f32::NAN)), 0.0, 0.2),
            (0, 0)
        );
    }

    #[test]
    fn test_band_window_emptiness_matches_kernel_convention() {
        assert!(
            band_window_intersection_is_empty(Some((100.0, 101.0)), -5.0, 0.2, 50),
            "band far above the window must report empty"
        );
        assert!(
            band_window_intersection_is_empty(Some((-101.0, -100.0)), -5.0, 0.2, 50),
            "band far below the window must report empty"
        );
        assert!(
            !band_window_intersection_is_empty(Some((0.0, 4.5)), -5.0, 0.2, 50),
            "the run-1..4 gain band overlaps the initial window"
        );

        assert!(
            !band_window_intersection_is_empty(Some((4.75, 10.0)), -5.0, 0.25, 40),
            "band sharing only the topmost boundary voxel must be non-empty"
        );
        assert!(
            band_window_intersection_is_empty(Some((5.0, 10.0)), -5.0, 0.25, 40),
            "band starting one voxel above the window top must be empty"
        );
        assert!(
            !band_window_intersection_is_empty(Some((-10.0, -5.0)), -5.0, 0.25, 40),
            "band sharing only the bottom boundary voxel must be non-empty"
        );
        assert!(
            band_window_intersection_is_empty(Some((-10.0, -5.25)), -5.0, 0.25, 40),
            "band ending one voxel below the window bottom must be empty"
        );

        for origin_z in [-5.0_f32, 0.0, 1.0, -123.4, 1.0e6, -1.0e6] {
            assert!(
                !band_window_intersection_is_empty(None, origin_z, 0.2, 50),
                "disabled band reported empty at origin_z={origin_z}"
            );
        }
    }

    #[test]
    #[ignore]
    fn test_kernel_registered_wall_plane_zero_gain_beyond() {
        if !cuda_available() {
            return;
        }

        let build = |with_wall: bool| {
            let mut grid = VoxelGrid::new(40, 40, 20, 0.2);
            for ix in 0..20 {
                for iy in 0..40 {
                    for iz in 0..20 {
                        grid.set_voxel(ix, iy, iz, FREE);
                    }
                }
            }
            if with_wall {
                for iy in 0..40 {
                    for iz in 0..20 {
                        grid.set_voxel(20, iy, iz, OCCUPIED);
                    }
                }
            }
            grid
        };
        let band = Some((0.0_f32, 4.0));
        let candidates = vec![[2.0_f32, 4.0, 2.0]];

        let open = compute_gains(&build(false), &candidates, 40, band)
            .expect("CUDA launch failed (control)");
        assert!(
            open[0] > 0,
            "positive control failed: with the plane ABSENT the fixture \
             mints no gain — the exact-zero assert below would be vacuous"
        );

        let walled = compute_gains(&build(true), &candidates, 40, band)
            .expect("CUDA launch failed (walled)");
        assert_eq!(
            walled[0], 0,
            "a fully-registered 1-voxel wall plane must stop EVERY \
             counting ray — {} UNKNOWN voxels were counted beyond the \
             plane (counting-march plane-skip regression)",
            walled[0]
        );
    }

    /// Intended: rays may cross unregistered wall cells above the band and count on entry.
    #[test]
    #[ignore]
    fn test_kernel_down_going_band_entry_counts_far_side_unknown() {
        if !cuda_available() {
            return;
        }

        let band = Some((0.0_f32, 2.0));
        let build = |full_z_wall: bool| {
            let mut grid = VoxelGrid::new(40, 40, 30, 0.2);
            for ix in 0..20 {
                for iy in 0..40 {
                    for iz in 0..30 {
                        grid.set_voxel(ix, iy, iz, FREE);
                    }
                }
            }
            let wall_top = if full_z_wall { 30 } else { 11 };
            for iy in 0..40 {
                for iz in 0..wall_top {
                    grid.set_voxel(20, iy, iz, OCCUPIED);
                }
            }
            grid
        };
        let candidates = vec![[2.0_f32, 4.0, 4.1]];

        let gapped = compute_gains(&build(false), &candidates, 40, band)
            .expect("CUDA launch failed (gapped)");
        let control = compute_gains(&build(true), &candidates, 40, band)
            .expect("CUDA launch failed (control)");

        assert!(
            gapped[0] > 0,
            "the DESIGNED down-going channel is dead: no ray crossed the \
             plane at unregistered above-band z and counted far-side \
             in-band UNKNOWN on band ENTRY — band-entry counting \
             (raycast_kernel.cu:153-158) is broken, which would also zero \
             legitimate below-band-candidate gain"
        );
        assert_eq!(
            control[0], 0,
            "full-z-registered control must score exactly 0 (got {}) — \
             the channel widened past the registered plane",
            control[0]
        );
    }
}
