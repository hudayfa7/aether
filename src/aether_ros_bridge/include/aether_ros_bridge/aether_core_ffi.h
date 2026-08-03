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
                                uint64_t timestamp_nanos,
                                float *target_out);

int32_t aether_planner_init(uint32_t drone_id,
                            float swarm_penalty,
                            float pheromone_decay_sec,
                            uint32_t gain_band_mode,
                            float flight_band_min_z,
                            float flight_band_max_z,
                            float gain_band_margin_z);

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

/// # Safety
/// The caller must uphold this function's pointer and length contracts.
int32_t aether_get_graph_nodes(float *positions_buffer,
                               uintptr_t positions_len,
                               uint8_t *frontier_buffer,
                               uintptr_t frontier_len,
                               uint32_t *count_out);

/// # Safety
/// The caller must uphold this function's pointer and length contracts.
int32_t aether_get_graph_edges(float *endpoints_buffer,
                               uintptr_t endpoints_len,
                               uint32_t *count_out);

/// # Safety
/// The caller must uphold this function's pointer and length contracts.
int32_t aether_get_mode_and_path(float *path_buffer,
                                 uintptr_t path_len,
                                 uint8_t *mode_out,
                                 uint32_t *streak_out,
                                 uint32_t *path_count_out);

/// # Safety
/// The caller must uphold this function's pointer and length contracts.
int32_t aether_get_frontier_clusters(float *centroids_xyz,
                                     uintptr_t centroids_len,
                                     uint32_t *cell_counts,
                                     uintptr_t cell_counts_len,
                                     uint32_t *count_out);

#endif
