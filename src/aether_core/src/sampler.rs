// SPDX-License-Identifier: Apache-2.0
// Candidate position sampling for next-best-view scoring, plus a seeded PCG32 RNG.

use crate::voxel_grid::{VoxelGrid, FREE};

/// Hand-rolled PCG32 (XSH-RR) so the crate needs no RNG dependency; deterministic per seed.
pub struct Pcg32 {
    state: u64,
    inc: u64,
}

impl Pcg32 {
    pub fn new(seed: u64) -> Self {
        // Default stream constant from the PCG reference implementation.
        let inc = 0xda3e_39cb_94b9_5bdb_u64 | 1;
        let mut rng = Pcg32 { state: 0, inc };
        let _ = rng.next_u32();
        rng.state = rng.state.wrapping_add(seed);
        let _ = rng.next_u32();
        rng
    }

    pub fn next_u32(&mut self) -> u32 {
        let oldstate = self.state;
        self.state = oldstate
            .wrapping_mul(6364136223846793005)
            .wrapping_add(self.inc);
        let xorshifted = (((oldstate >> 18) ^ oldstate) >> 27) as u32;
        let rot = (oldstate >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    /// Return a uniform float in [0, 1).
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }

    pub fn next_signed_f32(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }
}

/// Up to `num_candidates` FREE-voxel points within `radius`; `flight_band` (ENU z) clamps z.
pub fn sample_candidates(
    grid: &VoxelGrid,
    drone_pos: [f32; 3],
    num_candidates: usize,
    radius: f32,
    flight_band: Option<(f32, f32)>,
    rng: &mut Pcg32,
) -> Vec<[f32; 3]> {
    let mut out: Vec<[f32; 3]> = Vec::with_capacity(num_candidates);
    let max_attempts = num_candidates.saturating_mul(100);
    let r2 = radius * radius;

    let dz_window = match flight_band {
        Some((lo, hi)) => {
            let z_lo = (lo - drone_pos[2]).max(-radius);
            let z_hi = (hi - drone_pos[2]).min(radius);
            if z_hi < z_lo {
                // Band unreachable: return before any RNG draw so the caller's stream is untouched.
                return out;
            }
            Some((z_lo, z_hi))
        }
        None => None,
    };

    for _ in 0..max_attempts {
        if out.len() >= num_candidates {
            break;
        }

        let dx = rng.next_signed_f32() * radius;
        let dy = rng.next_signed_f32() * radius;
        let dz = match dz_window {
            Some((z_lo, z_hi)) => z_lo + rng.next_f32() * (z_hi - z_lo),
            // Keep this exact expression: the golden test pins the None path's f32 bits.
            None => rng.next_signed_f32() * radius,
        };

        if dx * dx + dy * dy + dz * dz > r2 {
            continue;
        }

        let wx = drone_pos[0] + dx;
        let wy = drone_pos[1] + dy;
        let wz = drone_pos[2] + dz;

        match grid.world_to_grid(wx, wy, wz) {
            Some((ix, iy, iz)) if grid.get_voxel(ix, iy, iz) == FREE => {
                out.push([wx, wy, wz]);
            }
            _ => continue,
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel_grid::OCCUPIED;

    fn free_grid(dim: usize, res: f32) -> VoxelGrid {
        let mut grid = VoxelGrid::new(dim, dim, dim, res);
        let half = dim as f32 * res / 2.0;
        grid.set_origin(-half, -half, -half);
        for ix in 0..dim {
            for iy in 0..dim {
                for iz in 0..dim {
                    grid.set_voxel(ix, iy, iz, FREE);
                }
            }
        }
        grid
    }

    #[test]
    fn test_candidates_within_radius() {
        let grid = free_grid(100, 0.2);
        let mut rng = Pcg32::new(42);

        let drone = [0.0_f32, 0.0, 0.0];
        let radius = 8.0_f32;
        let candidates = sample_candidates(&grid, drone, 500, radius, None, &mut rng);

        assert_eq!(candidates.len(), 500);

        for c in &candidates {
            let dx = c[0] - drone[0];
            let dy = c[1] - drone[1];
            let dz = c[2] - drone[2];
            let dist2 = dx * dx + dy * dy + dz * dz;
            assert!(
                dist2 <= radius * radius + 1e-6,
                "candidate {:?} outside sphere (dist^2 = {})",
                c,
                dist2
            );
        }
    }

    #[test]
    fn test_candidates_reject_occupied() {
        let mut grid = free_grid(100, 0.2);
        for ix in 45..55 {
            for iy in 45..55 {
                for iz in 45..55 {
                    grid.set_voxel(ix, iy, iz, OCCUPIED);
                }
            }
        }

        let mut rng = Pcg32::new(7);
        let drone = [0.0_f32, 0.0, 0.0];
        let candidates = sample_candidates(&grid, drone, 500, 8.0, None, &mut rng);

        for c in &candidates {
            let (ix, iy, iz) = grid
                .world_to_grid(c[0], c[1], c[2])
                .expect("candidate landed outside the grid");
            assert_ne!(
                grid.get_voxel(ix, iy, iz),
                OCCUPIED,
                "candidate {:?} fell in OCCUPIED voxel ({}, {}, {})",
                c,
                ix,
                iy,
                iz
            );
        }
    }

    #[test]
    fn test_sampler_deterministic() {
        let grid = free_grid(100, 0.2);

        let mut rng_a = Pcg32::new(12345);
        let a = sample_candidates(&grid, [0.0, 0.0, 0.0], 500, 8.0, None, &mut rng_a);

        let mut rng_b = Pcg32::new(12345);
        let b = sample_candidates(&grid, [0.0, 0.0, 0.0], 500, 8.0, None, &mut rng_b);

        assert_eq!(a.len(), b.len());
        for (ca, cb) in a.iter().zip(b.iter()) {
            assert_eq!(ca, cb);
        }
    }

    #[test]
    fn test_sampler_gives_up_in_full_grid() {
        let mut grid = free_grid(50, 0.2);
        for ix in 0..50 {
            for iy in 0..50 {
                for iz in 0..50 {
                    grid.set_voxel(ix, iy, iz, OCCUPIED);
                }
            }
        }

        let mut rng = Pcg32::new(99);
        let candidates = sample_candidates(&grid, [0.0, 0.0, 0.0], 500, 4.0, None, &mut rng);

        assert!(
            candidates.len() < 500,
            "expected partial result, got {}",
            candidates.len()
        );
    }

    #[test]
    fn test_banded_draw_stays_in_band_without_starving() {
        let grid = free_grid(100, 0.2);
        let mut rng = Pcg32::new(2026);

        let drone = [0.0_f32, 0.0, 1.5];
        let radius = 8.0_f32;
        let (band_lo, band_hi) = (1.0_f32, 3.5_f32);
        let candidates = sample_candidates(
            &grid,
            drone,
            500,
            radius,
            Some((band_lo, band_hi)),
            &mut rng,
        );

        assert_eq!(
            candidates.len(),
            500,
            "the banded draw starved: got {} of 500 candidates on an \
             all-FREE grid",
            candidates.len()
        );

        for c in &candidates {
            let dx = c[0] - drone[0];
            let dy = c[1] - drone[1];
            let dz = c[2] - drone[2];
            let dist2 = dx * dx + dy * dy + dz * dz;
            assert!(
                dist2 <= radius * radius + 1e-6,
                "candidate {:?} outside sphere (dist^2 = {})",
                c,
                dist2
            );
            assert!(
                c[2] >= band_lo && c[2] <= band_hi,
                "candidate {:?} escaped the flight band [{}, {}]",
                c,
                band_lo,
                band_hi
            );
        }
    }

    #[test]
    fn test_banded_draw_from_below_band_pulls_into_band() {
        let grid = free_grid(100, 0.2);
        let mut rng = Pcg32::new(5150);

        let drone = [0.0_f32, 0.0, 0.5];
        let (band_lo, band_hi) = (1.0_f32, 3.5_f32);
        let candidates =
            sample_candidates(&grid, drone, 500, 8.0, Some((band_lo, band_hi)), &mut rng);

        assert!(
            !candidates.is_empty(),
            "an out-of-band drone with a reachable band must still sample"
        );
        for c in &candidates {
            assert!(
                c[2] >= band_lo && c[2] <= band_hi,
                "candidate {:?} is out of the flight band [{}, {}] — an \
                 out-of-band drone must not be handed out-of-band targets",
                c,
                band_lo,
                band_hi
            );
        }
    }

    #[test]
    fn test_unreachable_band_returns_empty_without_consuming_rng() {
        let grid = free_grid(100, 0.2);
        let mut rng = Pcg32::new(31337);
        let mut twin = Pcg32::new(31337);

        let candidates = sample_candidates(
            &grid,
            [0.0, 0.0, 0.0],
            500,
            8.0,
            Some((50.0, 51.0)),
            &mut rng,
        );

        assert!(
            candidates.is_empty(),
            "a band 50 m above an 8 m sphere is unreachable — expected an \
             empty result, got {}",
            candidates.len()
        );
        assert_eq!(
            rng.next_u32(),
            twin.next_u32(),
            "the unreachable-band path consumed randomness — the early \
             return is not before the draw loop"
        );
    }

    #[test]
    fn test_banded_sampler_deterministic() {
        let grid = free_grid(100, 0.2);
        let band = Some((1.0_f32, 3.5_f32));

        let mut rng_a = Pcg32::new(777);
        let a = sample_candidates(&grid, [0.0, 0.0, 2.0], 500, 8.0, band, &mut rng_a);

        let mut rng_b = Pcg32::new(777);
        let b = sample_candidates(&grid, [0.0, 0.0, 2.0], 500, 8.0, band, &mut rng_b);

        assert!(!a.is_empty(), "the banded draw produced nothing to compare");
        assert_eq!(a.len(), b.len());
        for (ca, cb) in a.iter().zip(b.iter()) {
            assert_eq!(ca, cb);
        }
    }

    /// If this fails, the None path's output or RNG use changed; do not just update the constants.
    #[test]
    fn test_none_path_is_byte_identical_to_legacy_golden() {
        const GOLDEN_BITS_8: [u32; 24] = [
            1082324210, 1077892960, 3223145144, 1083690332, 3226145104, 1056795008, 1043903232,
            1074566436, 1076232348, 3223469264, 3205565376, 1071526520, 3226012272, 1033300992,
            1072700472, 3224298776, 1086895536, 1076740152, 3228567108, 1086306874, 3223863488,
            1080100392, 3217744912, 3226774000,
        ];
        const GOLDEN_PROBE_8: u32 = 1_758_084_524;
        const GOLDEN_LEN_500: usize = 500;
        const GOLDEN_PROBE_500: u32 = 1_559_749_911;

        let grid = free_grid(100, 0.2);
        let drone = [0.0_f32, 0.0, 0.0];
        let radius = 8.0_f32;

        let mut rng = Pcg32::new(42);
        let eight = sample_candidates(&grid, drone, 8, radius, None, &mut rng);
        assert_eq!(eight.len(), 8, "the golden fixture must yield 8 candidates");
        let bits: Vec<u32> = eight.iter().flatten().map(|v| v.to_bits()).collect();
        assert_eq!(
            bits.as_slice(),
            &GOLDEN_BITS_8[..],
            "the None path drifted from the legacy sampler's f32 bits — \
             mode 0 is no longer byte-identical"
        );
        assert_eq!(
            rng.next_u32(),
            GOLDEN_PROBE_8,
            "the None path consumed a different number of RNG draws than \
             the legacy sampler"
        );

        let mut rng_500 = Pcg32::new(42);
        let five_hundred = sample_candidates(&grid, drone, 500, radius, None, &mut rng_500);
        assert_eq!(five_hundred.len(), GOLDEN_LEN_500);
        assert_eq!(
            rng_500.next_u32(),
            GOLDEN_PROBE_500,
            "the None path's 500-candidate run left the RNG in a different \
             position than the legacy sampler"
        );
    }
}
