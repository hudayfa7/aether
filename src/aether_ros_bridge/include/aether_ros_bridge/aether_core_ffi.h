#ifndef AETHER_CORE_FFI_H
#define AETHER_CORE_FFI_H

#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

/// # Safety
/// The caller must uphold this function's pointer and length contracts.
int32_t aether_plan_next_target(const float *odom,
                                const float *cloud_xyz,
                                uintptr_t cloud_count,
                                float *target_out);

int32_t aether_planner_init(void);

void aether_planner_shutdown(void);

#endif
