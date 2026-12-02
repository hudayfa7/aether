// SPDX-License-Identifier: Apache-2.0
// C interface of the raycast kernel. Every buffer must come from cudaMallocManaged.

#ifndef AETHER_CUDA_WRAPPER_H
#define AETHER_CUDA_WRAPPER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Rays per candidate; must equal the size of RAY_DIRS in raycast_kernel.cu.
#define AETHER_NUM_RAYS 64

// Counts the UNKNOWN voxels each candidate would see. Returns 0, or -1 on a CUDA error.
//   grid            flat u8 voxels, index iz*dim_y*dim_x + iy*dim_x + ix
//   candidates_xyz  interleaved world positions, num_candidates * 3 floats
//   max_ray_length  in voxels; resolution in metres; origin in world coordinates
//   band_lo_iz, band_hi_iz  inclusive grid-z index band: only UNKNOWN voxels inside it count.
//                   (INT32_MIN, INT32_MAX) turns the band off; an inverted band gives zero gain.
//   gains_out       one count per candidate
int aether_launch_raycast(
    const uint8_t* grid,
    uint32_t dim_x, uint32_t dim_y, uint32_t dim_z,
    float resolution,
    float origin_x, float origin_y, float origin_z,
    const float* candidates_xyz,
    uint32_t num_candidates,
    uint32_t max_ray_length,
    int32_t band_lo_iz,
    int32_t band_hi_iz,
    uint32_t* gains_out);

#ifdef __cplusplus
}
#endif

#endif // AETHER_CUDA_WRAPPER_H
