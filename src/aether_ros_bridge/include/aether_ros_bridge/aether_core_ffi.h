#ifndef AETHER_CORE_FFI_H
#define AETHER_CORE_FFI_H

#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

#define AETHER_REFUSAL_TRANSIENT 0

#define AETHER_REFUSAL_FINAL 1

#define UNKNOWN 0

#define FREE 1

#define OCCUPIED 2

typedef struct AetherDiagnostics {
    float cycle_time_ms;
    float gain_effective;
    uint32_t gain_raw;
    uint32_t low_gain_streak;
    uint32_t pheromone_count;
    uint32_t peer_graph_node_count;
    uint32_t graph_node_count;
    uint32_t frontier_live;
    uint32_t frontier_retired;
    uint8_t mode;
} AetherDiagnostics;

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

int32_t aether_planner_set_corridor(uint32_t corridor_clearance_cells,
                                    double corridor_start_exempt_cells);

int32_t aether_planner_set_heading_gate(double heading_gate_floor_deg);

int32_t aether_planner_set_pilot_max_accel(double pilot_max_accel);

int32_t aether_report_target_refused(float x, float y, float z);

int32_t aether_report_target_refused_class(float x, float y, float z, uint32_t refusal_class);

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

/// # Safety
/// The caller must uphold this function's pointer and length contracts.
int32_t aether_get_frontier_residue(uint32_t *count_out);

/// # Safety
/// The caller must uphold this function's pointer and length contracts.
int32_t aether_get_diagnostics(struct AetherDiagnostics *out);

#endif
