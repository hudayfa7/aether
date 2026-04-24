// SPDX-License-Identifier: Apache-2.0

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

        let mut new_data = vec![UNKNOWN; self.data.len()];

        for nz in 0..dim_z {
            let oz = nz + shift_z;
            if oz < 0 || oz >= dim_z {
                continue;
            }
            for ny in 0..dim_y {
                let oy = ny + shift_y;
                if oy < 0 || oy >= dim_y {
                    continue;
                }
                for nx in 0..dim_x {
                    let ox = nx + shift_x;
                    if ox < 0 || ox >= dim_x {
                        continue;
                    }
                    let new_idx = self.index(nx as usize, ny as usize, nz as usize);
                    let old_idx = self.index(ox as usize, oy as usize, oz as usize);
                    new_data[new_idx] = self.data[old_idx];
                }
            }
        }

        self.data = new_data;
        self.origin_x += shift_x as f32 * self.resolution;
        self.origin_y += shift_y as f32 * self.resolution;
        self.origin_z += shift_z as f32 * self.resolution;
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
}
