// SPDX-License-Identifier: Apache-2.0

#![allow(dead_code)]

use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr;

use crate::voxel_grid::VoxelGrid;

const CUDA_MEM_ATTACH_GLOBAL: u32 = 0x01;

extern "C" {
    fn cudaMallocManaged(dev_ptr: *mut *mut c_void, size: usize, flags: u32) -> i32;
    fn cudaFree(dev_ptr: *mut c_void) -> i32;
}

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
        // SAFETY: upheld by the caller's contract.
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

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn as_slice(&self) -> &[T] {
        // SAFETY: upheld by the caller's contract.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: upheld by the caller's contract.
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
            // SAFETY: upheld by the caller's contract.
            unsafe {
                let _ = cudaFree(self.ptr as *mut c_void);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

pub fn compute_gains(
    grid: &VoxelGrid,
    candidates: &[[f32; 3]],
    max_ray_length: u32,
) -> Result<Vec<u32>, i32> {
    let num_candidates = candidates.len();
    if num_candidates == 0 {
        return Ok(Vec::new());
    }

    let (dim_x, dim_y, dim_z) = grid.dims();
    let (origin_x, origin_y, origin_z) = grid.origin();
    let resolution = grid.resolution();
    let grid_data = grid.data();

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

    // SAFETY: upheld by the caller's contract.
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
    use crate::voxel_grid::{OCCUPIED, UNKNOWN};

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

        let gains = compute_gains(&grid, &candidates, 5).expect("CUDA launch failed");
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

        let gains = compute_gains(&grid, &candidates, 8).expect("CUDA launch failed");
        assert_eq!(gains.len(), 2);
        assert!(
            gains[0] > gains[1],
            "UNKNOWN-region candidate should outrank OCCUPIED-region candidate \
             (gains[0]={}, gains[1]={})",
            gains[0],
            gains[1],
        );
    }
}
