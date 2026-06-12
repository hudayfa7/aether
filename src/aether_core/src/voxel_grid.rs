// SPDX-License-Identifier: Apache-2.0

use crate::world_memory::WorldMemory;

pub const UNKNOWN: u8 = 0;
pub const FREE: u8 = 1;
pub const OCCUPIED: u8 = 2;

pub struct VoxelGrid {
    data: Vec<u8>,
    dim_x: usize,
    dim_y: usize,
    dim_z: usize,
    resolution: f32,
    origin_x: f32,
    origin_y: f32,
    origin_z: f32,
    memory: Option<WorldMemory>,
}

impl VoxelGrid {
    pub fn new(dim_x: usize, dim_y: usize, dim_z: usize, resolution: f32) -> Self {
        Self {
            data: vec![UNKNOWN; dim_x * dim_y * dim_z],
            dim_x,
            dim_y,
            dim_z,
            resolution,
            origin_x: 0.0,
            origin_y: 0.0,
            origin_z: 0.0,
            memory: None,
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

    pub fn set_voxel(&mut self, ix: usize, iy: usize, iz: usize, value: u8) {
        if !self.in_bounds(ix, iy, iz) {
            return;
        }
        let idx = self.index(ix, iy, iz);
        self.data[idx] = value;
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

    #[cfg_attr(not(test), allow(dead_code))]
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

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn world_memory(&self) -> Option<&WorldMemory> {
        self.memory.as_ref()
    }

    fn world_to_grid_signed(&self, wx: f32, wy: f32, wz: f32) -> (isize, isize, isize) {
        let ix = ((wx - self.origin_x) / self.resolution).floor() as isize;
        let iy = ((wy - self.origin_y) / self.resolution).floor() as isize;
        let iz = ((wz - self.origin_z) / self.resolution).floor() as isize;
        (ix, iy, iz)
    }

    pub fn insert_cloud(&mut self, cloud: &[f32], origin: &[f32; 3]) {
        if !origin[0].is_finite() || !origin[1].is_finite() || !origin[2].is_finite() {
            return;
        }
        let (ox, oy, oz) = self.world_to_grid_signed(origin[0], origin[1], origin[2]);

        for point in cloud.chunks_exact(3) {
            if !point[0].is_finite() || !point[1].is_finite() || !point[2].is_finite() {
                continue;
            }
            let (px, py, pz) = self.world_to_grid_signed(point[0], point[1], point[2]);
            self.trace_ray(ox, oy, oz, px, py, pz);
        }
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

            for _ in 0..dx {
                self.set_voxel_signed(x, y, z, FREE);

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
                self.set_voxel_signed(x, y, z, FREE);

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
                self.set_voxel_signed(x, y, z, FREE);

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

        self.set_voxel_signed(x1, y1, z1, OCCUPIED);
    }

    fn set_voxel_signed(&mut self, x: isize, y: isize, z: isize, value: u8) {
        if x < 0 || y < 0 || z < 0 {
            return;
        }
        self.set_voxel(x as usize, y as usize, z as usize, value);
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

    pub fn needs_recenter(&self, wx: f32, wy: f32, wz: f32, margin_frac: f32) -> bool {
        let margin_x = self.dim_x as f32 * self.resolution * margin_frac;
        let margin_y = self.dim_y as f32 * self.resolution * margin_frac;
        let margin_z = self.dim_z as f32 * self.resolution * margin_frac;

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
        let mut new_data = vec![UNKNOWN; self.data.len()];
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
                    } else if let Some(mem) = memory.as_mut() {
                        new_data[new_idx] = mem.load_hot([
                            new_origin_voxel[0] + nx as i32,
                            new_origin_voxel[1] + ny as i32,
                            new_origin_voxel[2] + nz as i32,
                        ]);
                    }
                }
            }
        }

        self.data = new_data;
        self.memory = memory;
        self.origin_x += shift_x as f32 * self.resolution;
        self.origin_y += shift_y as f32 * self.resolution;
        self.origin_z += shift_z as f32 * self.resolution;
        self.origin_x = Self::snap_to_lattice(self.origin_x, self.resolution);
        self.origin_y = Self::snap_to_lattice(self.origin_y, self.resolution);
        self.origin_z = Self::snap_to_lattice(self.origin_z, self.resolution);
    }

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

        let cloud = [
            0.9_f32, 0.1, 0.1,
            0.1, 0.9, 0.1,
        ];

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
    fn test_los_clear_through_free() {
        let mut grid = VoxelGrid::new(10, 10, 5, 0.2);
        for ix in 0..10 {
            grid.set_voxel(ix, 0, 0, FREE);
        }
        assert!(grid.line_of_sight([0.1, 0.1, 0.1], [1.9, 0.1, 0.1]));
    }

    #[test]
    fn test_los_passes_through_unknown() {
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
        let gvox = [25, 50, 25];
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
        let w_occ = [5.1_f32, 10.1, 5.1];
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

        grid.recenter(12.0, 10.0, 5.0);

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
}
