// SPDX-License-Identifier: Apache-2.0

#ifndef AETHER_CUDA_WRAPPER_H
#define AETHER_CUDA_WRAPPER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AETHER_NUM_RAYS 64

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

#endif
