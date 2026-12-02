// SPDX-License-Identifier: Apache-2.0
// GPU raycaster for next-best-view scoring: one block per candidate, one thread per ray.
// Each ray walks the voxel grid by 3D Bresenham, counting UNKNOWN voxels in the z band,
// until it hits OCCUPIED, leaves the grid (outside counts zero) or reaches max length.

#include "cuda_wrapper.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

// Must match the voxel state values on the Rust side.
#define VOXEL_UNKNOWN  0
#define VOXEL_FREE     1
#define VOXEL_OCCUPIED 2

#define VOXEL_OOB      0xFF

__constant__ float3 RAY_DIRS[AETHER_NUM_RAYS];

// Not thread-safe; the planner calls this from one thread behind a mutex.
static bool g_ray_dirs_initialized = false;

static cudaError_t upload_ray_dirs() {
    float3 host_dirs[AETHER_NUM_RAYS];
    const float golden_angle = 3.14159265358979323846f * (3.0f - sqrtf(5.0f));
    for (int i = 0; i < AETHER_NUM_RAYS; ++i) {
        float y = 1.0f - (2.0f * i) / (float)(AETHER_NUM_RAYS - 1);
        float radius = sqrtf(fmaxf(0.0f, 1.0f - y * y));
        float theta = golden_angle * (float)i;
        host_dirs[i].x = cosf(theta) * radius;
        host_dirs[i].y = y;
        host_dirs[i].z = sinf(theta) * radius;
    }
    return cudaMemcpyToSymbol(RAY_DIRS, host_dirs, sizeof(host_dirs));
}

__device__ __forceinline__ uint8_t read_voxel(
        const uint8_t* grid,
        int ix, int iy, int iz,
        int dim_x, int dim_y, int dim_z) {
    if (ix < 0 || iy < 0 || iz < 0 ||
        ix >= dim_x || iy >= dim_y || iz >= dim_z) {
        return VOXEL_OOB;
    }
    return grid[(size_t)iz * dim_y * dim_x + (size_t)iy * dim_x + (size_t)ix];
}

__global__ void raycast_kernel(
        const uint8_t* __restrict__ grid,
        int dim_x, int dim_y, int dim_z,
        float resolution,
        float origin_x, float origin_y, float origin_z,
        const float* __restrict__ candidates_xyz,
        int num_candidates,
        int max_ray_length,
        int band_lo_iz,
        int band_hi_iz,
        uint32_t* __restrict__ gains_out) {
    int cand = blockIdx.x;
    int ray  = threadIdx.x;
    if (cand >= num_candidates || ray >= AETHER_NUM_RAYS) {
        return;
    }

    float wx = candidates_xyz[cand * 3 + 0];
    float wy = candidates_xyz[cand * 3 + 1];
    float wz = candidates_xyz[cand * 3 + 2];

    int x0 = (int)floorf((wx - origin_x) / resolution);
    int y0 = (int)floorf((wy - origin_y) / resolution);
    int z0 = (int)floorf((wz - origin_z) / resolution);

    float3 d = RAY_DIRS[ray];
    int x1 = x0 + (int)lroundf(d.x * (float)max_ray_length);
    int y1 = y0 + (int)lroundf(d.y * (float)max_ray_length);
    int z1 = z0 + (int)lroundf(d.z * (float)max_ray_length);

    int dx = abs(x1 - x0);
    int dy = abs(y1 - y0);
    int dz = abs(z1 - z0);
    int sx = (x0 < x1) ? 1 : -1;
    int sy = (y0 < y1) ? 1 : -1;
    int sz = (z0 < z1) ? 1 : -1;

    int x = x0, y = y0, z = z0;
    uint32_t unknown_count = 0;

    // UNKNOWN counts only when z is in [band_lo_iz, band_hi_iz]; other cells are walked through.
    // INT_MIN/INT_MAX disables the band; a ray stops once its z has passed the band for good.
    if (dx >= dy && dx >= dz) {
        int ey = 2 * dy - dx;
        int ez = 2 * dz - dx;
        for (int i = 0; i < dx; ++i) {
            uint8_t v = read_voxel(grid, x, y, z, dim_x, dim_y, dim_z);
            if (v == VOXEL_OCCUPIED) break;
            if (v == VOXEL_OOB) break;
            if (v == VOXEL_UNKNOWN && z >= band_lo_iz && z <= band_hi_iz) ++unknown_count;
            if (ey > 0) { y += sy; ey -= 2 * dx; }
            if (ez > 0) { z += sz; ez -= 2 * dx; }
            ey += 2 * dy;
            ez += 2 * dz;
            x += sx;
            if ((sz > 0 && z > band_hi_iz) || (sz < 0 && z < band_lo_iz)) break;
        }
    } else if (dy >= dx && dy >= dz) {
        int ex = 2 * dx - dy;
        int ez = 2 * dz - dy;
        for (int i = 0; i < dy; ++i) {
            uint8_t v = read_voxel(grid, x, y, z, dim_x, dim_y, dim_z);
            if (v == VOXEL_OCCUPIED) break;
            if (v == VOXEL_OOB) break;
            if (v == VOXEL_UNKNOWN && z >= band_lo_iz && z <= band_hi_iz) ++unknown_count;
            if (ex > 0) { x += sx; ex -= 2 * dy; }
            if (ez > 0) { z += sz; ez -= 2 * dy; }
            ex += 2 * dx;
            ez += 2 * dz;
            y += sy;
            if ((sz > 0 && z > band_hi_iz) || (sz < 0 && z < band_lo_iz)) break;
        }
    } else {
        int ex = 2 * dx - dz;
        int ey = 2 * dy - dz;
        for (int i = 0; i < dz; ++i) {
            uint8_t v = read_voxel(grid, x, y, z, dim_x, dim_y, dim_z);
            if (v == VOXEL_OCCUPIED) break;
            if (v == VOXEL_OOB) break;
            if (v == VOXEL_UNKNOWN && z >= band_lo_iz && z <= band_hi_iz) ++unknown_count;
            if (ex > 0) { x += sx; ex -= 2 * dz; }
            if (ey > 0) { y += sy; ey -= 2 * dz; }
            ex += 2 * dx;
            ey += 2 * dy;
            z += sz;
            if ((sz > 0 && z > band_hi_iz) || (sz < 0 && z < band_lo_iz)) break;
        }
    }

    atomicAdd(&gains_out[cand], unknown_count);
}

extern "C" int aether_launch_raycast(
        const uint8_t* grid,
        uint32_t dim_x, uint32_t dim_y, uint32_t dim_z,
        float resolution,
        float origin_x, float origin_y, float origin_z,
        const float* candidates_xyz,
        uint32_t num_candidates,
        uint32_t max_ray_length,
        int band_lo_iz,
        int band_hi_iz,
        uint32_t* gains_out) {

    if (num_candidates == 0) {
        return 0;
    }

    if (!g_ray_dirs_initialized) {
        cudaError_t err = upload_ray_dirs();
        if (err != cudaSuccess) {
            fprintf(stderr, "[AETHER CUDA] upload_ray_dirs failed: %s\n",
                    cudaGetErrorString(err));
            return -1;
        }
        g_ray_dirs_initialized = true;
    }

    int device = 0;
    cudaError_t err = cudaGetDevice(&device);
    if (err != cudaSuccess) {
        fprintf(stderr, "[AETHER CUDA] cudaGetDevice failed: %s\n",
                cudaGetErrorString(err));
        return -1;
    }

    // Unified-memory buffers must be prefetched; the kernel is far slower without it.
    size_t grid_bytes = (size_t)dim_x * dim_y * dim_z * sizeof(uint8_t);
    size_t cand_bytes = (size_t)num_candidates * 3 * sizeof(float);
    size_t gain_bytes = (size_t)num_candidates * sizeof(uint32_t);

    cudaMemLocation loc;
    loc.type = cudaMemLocationTypeDevice;
    loc.id = device;

    if ((err = cudaMemPrefetchAsync(grid,           grid_bytes, loc, 0)) != cudaSuccess ||
        (err = cudaMemPrefetchAsync(candidates_xyz, cand_bytes, loc, 0)) != cudaSuccess ||
        (err = cudaMemPrefetchAsync(gains_out,      gain_bytes, loc, 0)) != cudaSuccess) {
        fprintf(stderr, "[AETHER CUDA] cudaMemPrefetchAsync failed: %s\n",
                cudaGetErrorString(err));
        return -1;
    }

    err = cudaMemsetAsync(gains_out, 0, gain_bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "[AETHER CUDA] cudaMemsetAsync failed: %s\n",
                cudaGetErrorString(err));
        return -1;
    }

    dim3 grid_dim(num_candidates, 1, 1);
    dim3 block_dim(AETHER_NUM_RAYS, 1, 1);

    raycast_kernel<<<grid_dim, block_dim>>>(
        grid,
        (int)dim_x, (int)dim_y, (int)dim_z,
        resolution,
        origin_x, origin_y, origin_z,
        candidates_xyz,
        (int)num_candidates,
        (int)max_ray_length,
        band_lo_iz,
        band_hi_iz,
        gains_out);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "[AETHER CUDA] kernel launch failed: %s\n",
                cudaGetErrorString(err));
        return -1;
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "[AETHER CUDA] cudaDeviceSynchronize failed: %s\n",
                cudaGetErrorString(err));
        return -1;
    }

    return 0;
}
