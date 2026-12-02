// SPDX-License-Identifier: Apache-2.0
//
// AETHER planning core and its C FFI for the ROS 2 node.
// Data crosses as C primitives; Rust owns all planner memory and never hands out pointers.

mod cuda_bridge;
mod frontier;
mod graph;
mod gridpath;
#[cfg(test)]
mod h1_fixtures;
mod planner;
mod residue;
mod sampler;
mod swarm;
mod viewpoint;
mod voxel_grid;
mod world_memory;

/// Plans one cycle: odom is [x, y, z, qx, qy, qz, qw], target_out gets [x, y, z, yaw].
///
/// # Safety
/// `odom` holds 7 f32, `cloud_xyz` `cloud_count * 3` f32, `target_out` 4 writable f32.
#[no_mangle]
pub unsafe extern "C" fn aether_plan_next_target(
    odom: *const f32,
    cloud_xyz: *const f32,
    cloud_count: usize,
    timestamp_nanos: u64,
    target_out: *mut f32,
) -> i32 {
    // SAFETY: Caller guarantees odom points to 7 floats
    let odom_slice = std::slice::from_raw_parts(odom, 7);
    // SAFETY: Caller guarantees cloud_xyz points to cloud_count * 3 floats
    let cloud_slice = std::slice::from_raw_parts(cloud_xyz, cloud_count * 3);
    // SAFETY: Caller guarantees target_out is writable for 4 floats
    let target_slice = std::slice::from_raw_parts_mut(target_out, 4);

    planner::compute_target(odom_slice, cloud_slice, timestamp_nanos, target_slice)
}

/// Call once at startup; gain_band_mode 0 = off, 1 = ENU world-z band; -1 on any invalid input.
#[no_mangle]
pub extern "C" fn aether_planner_init(
    drone_id: u32,
    swarm_penalty: f32,
    pheromone_decay_sec: f32,
    gain_band_mode: u32,
    flight_band_min_z: f32,
    flight_band_max_z: f32,
    gain_band_margin_z: f32,
) -> i32 {
    planner::init_with_band(
        drone_id,
        swarm_penalty,
        pheromone_decay_sec,
        gain_band_mode,
        flight_band_min_z,
        flight_band_max_z,
        gain_band_margin_z,
    )
}

#[no_mangle]
pub extern "C" fn aether_planner_shutdown() {
    planner::shutdown();
}

/// Clearance radius and start exemption, in cells, matching the pilot's path guard.
#[no_mangle]
pub extern "C" fn aether_planner_set_corridor(
    corridor_clearance_cells: u32,
    corridor_start_exempt_cells: f64,
) -> i32 {
    planner::set_corridor(corridor_clearance_cells, corridor_start_exempt_cells)
}

/// Pilot heading-gate floor in degrees (0 = off); the stall clock pauses while turning past it.
#[no_mangle]
pub extern "C" fn aether_planner_set_heading_gate(heading_gate_floor_deg: f64) -> i32 {
    planner::set_heading_gate(heading_gate_floor_deg)
}

#[no_mangle]
pub extern "C" fn aether_planner_set_pilot_max_accel(pilot_max_accel: f64) -> i32 {
    planner::set_pilot_max_accel(pilot_max_accel)
}

pub const AETHER_REFUSAL_TRANSIENT: u32 = 0;

pub const AETHER_REFUSAL_FINAL: u32 = 1;

/// Forwards a pilot's target refusal: FINAL bans that waypoint for the flight, TRANSIENT for 10 s.
#[no_mangle]
pub extern "C" fn aether_report_target_refused_class(
    x: f32,
    y: f32,
    z: f32,
    refusal_class: u32,
) -> i32 {
    planner::report_target_refused_class(x, y, z, refusal_class)
}

/// Copies the u8 voxel grid, indexed iz * dim_y * dim_x + iy * dim_x + ix; res is in metres.
///
/// # Safety
/// `buffer` holds `buffer_len` bytes; origin and dims 3 values each; `res_out` one f32.
#[no_mangle]
pub unsafe extern "C" fn aether_get_grid_state(
    buffer: *mut u8,
    buffer_len: usize,
    origin_out: *mut f32,
    dims_out: *mut u32,
    res_out: *mut f32,
) -> i32 {
    // SAFETY: caller guarantees buffer is writable for buffer_len bytes
    let buf = std::slice::from_raw_parts_mut(buffer, buffer_len);
    match planner::get_grid_state(buf) {
        Some((origin, dims, res)) => {
            // SAFETY: caller guarantees origin_out points to 3 writable f32
            let origin_slice = std::slice::from_raw_parts_mut(origin_out, 3);
            origin_slice[0] = origin.0;
            origin_slice[1] = origin.1;
            origin_slice[2] = origin.2;
            // SAFETY: caller guarantees dims_out points to 3 writable u32
            let dims_slice = std::slice::from_raw_parts_mut(dims_out, 3);
            dims_slice[0] = dims.0;
            dims_slice[1] = dims.1;
            dims_slice[2] = dims.2;
            // SAFETY: caller guarantees res_out points to 1 writable f32
            *res_out = res;
            0
        }
        None => -1,
    }
}

/// Copies the last cycle's candidates as interleaved xyz, truncated to fit `buffer_len`.
///
/// # Safety
/// `buffer` must be writable for `buffer_len` floats; `count_out` for one u32.
#[no_mangle]
pub unsafe extern "C" fn aether_get_candidates(
    buffer: *mut f32,
    buffer_len: usize,
    count_out: *mut u32,
) -> i32 {
    // SAFETY: caller guarantees buffer is writable for buffer_len floats
    let buf = std::slice::from_raw_parts_mut(buffer, buffer_len);
    match planner::get_candidates(buf) {
        Some(n) => {
            *count_out = n as u32;
            0
        }
        None => -1,
    }
}

/// Copies the last cycle's gains, parallel to the candidates.
///
/// # Safety
/// `buffer` must be writable for `buffer_len` u32; `count_out` for one u32.
#[no_mangle]
pub unsafe extern "C" fn aether_get_gains(
    buffer: *mut u32,
    buffer_len: usize,
    count_out: *mut u32,
) -> i32 {
    // SAFETY: caller guarantees buffer is writable for buffer_len u32
    let buf = std::slice::from_raw_parts_mut(buffer, buffer_len);
    match planner::get_gains(buf) {
        Some(n) => {
            *count_out = n as u32;
            0
        }
        None => -1,
    }
}

/// Copies the last target [x, y, z, yaw] and drone position [x, y, z]; -1 before any target.
///
/// # Safety
/// `target_out` must be writable for 4 f32; `drone_pos_out` for 3 f32.
#[no_mangle]
pub unsafe extern "C" fn aether_get_last_target(
    target_out: *mut f32,
    drone_pos_out: *mut f32,
) -> i32 {
    // SAFETY: caller guarantees both pointers are writable for the documented sizes.
    let target_slice = std::slice::from_raw_parts_mut(target_out, 4);
    let drone_slice = std::slice::from_raw_parts_mut(drone_pos_out, 3);
    let mut target_arr = [0.0f32; 4];
    let mut drone_arr = [0.0f32; 3];
    if planner::get_last_target(&mut target_arr, &mut drone_arr) {
        target_slice.copy_from_slice(&target_arr);
        drone_slice.copy_from_slice(&drone_arr);
        0
    } else {
        -1
    }
}

/// Copies node positions (interleaved xyz) and frontier flags (1 = frontier), index-aligned.
///
/// # Safety
/// Each buffer is writable for its `_len` elements; `count_out` for one u32.
#[no_mangle]
pub unsafe extern "C" fn aether_get_graph_nodes(
    positions_buffer: *mut f32,
    positions_len: usize,
    frontier_buffer: *mut u8,
    frontier_len: usize,
    count_out: *mut u32,
) -> i32 {
    // SAFETY: caller guarantees positions_buffer is writable for positions_len f32
    let pos_buf = std::slice::from_raw_parts_mut(positions_buffer, positions_len);
    // SAFETY: caller guarantees frontier_buffer is writable for frontier_len u8
    let frontier_buf = std::slice::from_raw_parts_mut(frontier_buffer, frontier_len);
    match planner::get_graph_nodes(pos_buf, frontier_buf) {
        Some(n) => {
            *count_out = n as u32;
            0
        }
        None => -1,
    }
}

/// Copies each undirected edge once, as 6 floats: x1, y1, z1, x2, y2, z2.
///
/// # Safety
/// `endpoints_buffer` writable for `endpoints_len` f32; `count_out` for one u32.
#[no_mangle]
pub unsafe extern "C" fn aether_get_graph_edges(
    endpoints_buffer: *mut f32,
    endpoints_len: usize,
    count_out: *mut u32,
) -> i32 {
    // SAFETY: caller guarantees endpoints_buffer is writable for endpoints_len f32
    let buf = std::slice::from_raw_parts_mut(endpoints_buffer, endpoints_len);
    match planner::get_graph_edges(buf) {
        Some(n) => {
            *count_out = n as u32;
            0
        }
        None => -1,
    }
}

/// mode_out is 0 LOCAL, 1 GLOBAL, 2 DONE; the xyz path, next waypoint first, is GLOBAL only.
///
/// # Safety
/// `path_buffer` writable for `path_len` f32; each other output for one value.
#[no_mangle]
pub unsafe extern "C" fn aether_get_mode_and_path(
    path_buffer: *mut f32,
    path_len: usize,
    mode_out: *mut u8,
    streak_out: *mut u32,
    path_count_out: *mut u32,
) -> i32 {
    // SAFETY: caller guarantees path_buffer is writable for path_len f32
    let path_buf = std::slice::from_raw_parts_mut(path_buffer, path_len);
    let mut mode = 0u8;
    let mut streak = 0u32;
    match planner::get_mode_and_path(path_buf, &mut mode, &mut streak) {
        Some(n) => {
            *mode_out = mode;
            *streak_out = streak;
            *path_count_out = n as u32;
            0
        }
        None => -1,
    }
}

/// Copies every stored frontier cluster, retired ones included: xyz centroid and cell count.
///
/// # Safety
/// Each buffer is writable for its `_len` elements; `count_out` for one u32.
#[no_mangle]
pub unsafe extern "C" fn aether_get_frontier_clusters(
    centroids_xyz: *mut f32,
    centroids_len: usize,
    cell_counts: *mut u32,
    cell_counts_len: usize,
    count_out: *mut u32,
) -> i32 {
    // SAFETY: caller guarantees centroids_xyz is writable for centroids_len f32
    let centroids_buf = std::slice::from_raw_parts_mut(centroids_xyz, centroids_len);
    // SAFETY: caller guarantees cell_counts is writable for cell_counts_len u32
    let counts_buf = std::slice::from_raw_parts_mut(cell_counts, cell_counts_len);
    match planner::get_frontier_clusters(centroids_buf, counts_buf) {
        Some(n) => {
            *count_out = n as u32;
            0
        }
        None => -1,
    }
}

/// Counts frontier clusters no flyable pose can image; no other frontier output includes them.
///
/// # Safety
/// `count_out` must be null or point to one writable, aligned `u32`.
#[no_mangle]
pub unsafe extern "C" fn aether_get_frontier_residue(count_out: *mut u32) -> i32 {
    if count_out.is_null() {
        return -2;
    }
    match planner::get_frontier_residue() {
        Some(n) => {
            // SAFETY: non-null checked above; caller guarantees one writable, aligned u32.
            *count_out = u32::try_from(n).unwrap_or(u32::MAX);
            0
        }
        None => -1,
    }
}

/// One cycle's diagnostics, written into caller-owned memory; mode is 0 LOCAL, 1 GLOBAL, 2 DONE.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AetherDiagnostics {
    pub cycle_time_ms: f32,
    pub gain_effective: f32,
    pub gain_raw: u32,
    pub low_gain_streak: u32,
    pub pheromone_count: u32,
    pub peer_graph_node_count: u32,
    pub graph_node_count: u32,
    pub frontier_live: u32,
    pub frontier_retired: u32,
    pub mode: u8,
}

/// Diagnostics of the last cycle, also after a -1 cycle (cycle time set, gains zeroed).
///
/// # Safety
/// `out` must be null or point to one writable, aligned `AetherDiagnostics`.
#[no_mangle]
pub unsafe extern "C" fn aether_get_diagnostics(out: *mut AetherDiagnostics) -> i32 {
    if out.is_null() {
        return -2;
    }
    // SAFETY: non-null checked above; caller guarantees a writable, aligned AetherDiagnostics.
    let out = &mut *out;
    if planner::get_diagnostics(out) {
        0
    } else {
        -1
    }
}
