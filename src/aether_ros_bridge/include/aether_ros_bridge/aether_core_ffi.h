#ifndef AETHER_CORE_FFI_H
#define AETHER_CORE_FFI_H

#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

#define UNKNOWN 0

#define FREE 1

#define OCCUPIED 2

/// # Safety
/// The caller must uphold this function's pointer and length contracts.
int32_t aether_plan_next_target(const float *odom,
                                const float *cloud_xyz,
                                uintptr_t cloud_count,
                                float *target_out);

int32_t aether_planner_init(void);

void aether_planner_shutdown(void);

/// # Safety
/// The caller must uphold this function's pointer and length contracts.
int32_t aether_get_grid_state(uint8_t *buffer,
                              uintptr_t buffer_len,
                              float *origin_out,
                              uint32_t *dims_out,
                              float *res_out);

/// # Safety
/// The caller must uphold this function's pointer and length contracts.
int32_t aether_get_candidates(float *buffer, uintptr_t buffer_len, uint32_t *count_out);

/// # Safety
/// The caller must uphold this function's pointer and length contracts.
int32_t aether_get_gains(uint32_t *buffer, uintptr_t buffer_len, uint32_t *count_out);

/// # Safety
/// The caller must uphold this function's pointer and length contracts.
int32_t aether_get_last_target(float *target_out, float *drone_pos_out);

#endif
