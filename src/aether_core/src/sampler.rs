// SPDX-License-Identifier: Apache-2.0

use crate::voxel_grid::{VoxelGrid, FREE};

pub struct Pcg32 {
    state: u64,
    inc: u64,
}

impl Pcg32 {
    pub fn new(seed: u64) -> Self {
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

    pub fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }

    pub fn next_signed_f32(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }
}

pub fn sample_candidates(
    grid: &VoxelGrid,
    drone_pos: [f32; 3],
    num_candidates: usize,
    radius: f32,
    rng: &mut Pcg32,
) -> Vec<[f32; 3]> {
    let mut out: Vec<[f32; 3]> = Vec::with_capacity(num_candidates);
    let max_attempts = num_candidates.saturating_mul(100);
    let r2 = radius * radius;

    for _ in 0..max_attempts {
        if out.len() >= num_candidates {
            break;
        }

        let dx = rng.next_signed_f32() * radius;
        let dy = rng.next_signed_f32() * radius;
        let dz = rng.next_signed_f32() * radius;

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
        let candidates = sample_candidates(&grid, drone, 500, radius, &mut rng);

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
        let candidates = sample_candidates(&grid, drone, 500, 8.0, &mut rng);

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
        let a = sample_candidates(&grid, [0.0, 0.0, 0.0], 500, 8.0, &mut rng_a);

        let mut rng_b = Pcg32::new(12345);
        let b = sample_candidates(&grid, [0.0, 0.0, 0.0], 500, 8.0, &mut rng_b);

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
        let candidates = sample_candidates(&grid, [0.0, 0.0, 0.0], 500, 4.0, &mut rng);

        assert!(
            candidates.len() < 500,
            "expected partial result, got {}",
            candidates.len()
        );
    }
}
