// SPDX-License-Identifier: Apache-2.0

mod cuda_bridge;
mod frontier;
mod graph;
mod planner;
mod sampler;
mod swarm;
mod voxel_grid;
mod world_memory;

/// # Safety
/// The caller must uphold this function's pointer and length contracts.
#[no_mangle]
pub unsafe extern "C" fn aether_plan_next_target(
    odom: *const f32,
    cloud_xyz: *const f32,
    cloud_count: usize,
    timestamp_nanos: u64,
    target_out: *mut f32,
) -> i32 {
    // SAFETY: upheld by the caller's contract.
    let odom_slice = std::slice::from_raw_parts(odom, 7);
    // SAFETY: upheld by the caller's contract.
    let cloud_slice = std::slice::from_raw_parts(cloud_xyz, cloud_count * 3);
    // SAFETY: upheld by the caller's contract.
    let target_slice = std::slice::from_raw_parts_mut(target_out, 4);

    planner::compute_target(odom_slice, cloud_slice, timestamp_nanos, target_slice)
}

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

/// # Safety
/// The caller must uphold this function's pointer and length contracts.
#[no_mangle]
pub unsafe extern "C" fn aether_get_grid_state(
    buffer: *mut u8,
    buffer_len: usize,
    origin_out: *mut f32,
    dims_out: *mut u32,
    res_out: *mut f32,
) -> i32 {
    // SAFETY: upheld by the caller's contract.
    let buf = std::slice::from_raw_parts_mut(buffer, buffer_len);
    match planner::get_grid_state(buf) {
        Some((origin, dims, res)) => {
            // SAFETY: upheld by the caller's contract.
            let origin_slice = std::slice::from_raw_parts_mut(origin_out, 3);
            origin_slice[0] = origin.0;
            origin_slice[1] = origin.1;
            origin_slice[2] = origin.2;
            // SAFETY: upheld by the caller's contract.
            let dims_slice = std::slice::from_raw_parts_mut(dims_out, 3);
            dims_slice[0] = dims.0;
            dims_slice[1] = dims.1;
            dims_slice[2] = dims.2;
            // SAFETY: upheld by the caller's contract.
            *res_out = res;
            0
        }
        None => -1,
    }
}

/// # Safety
/// The caller must uphold this function's pointer and length contracts.
#[no_mangle]
pub unsafe extern "C" fn aether_get_candidates(
    buffer: *mut f32,
    buffer_len: usize,
    count_out: *mut u32,
) -> i32 {
    // SAFETY: upheld by the caller's contract.
    let buf = std::slice::from_raw_parts_mut(buffer, buffer_len);
    match planner::get_candidates(buf) {
        Some(n) => {
            *count_out = n as u32;
            0
        }
        None => -1,
    }
}

/// # Safety
/// The caller must uphold this function's pointer and length contracts.
#[no_mangle]
pub unsafe extern "C" fn aether_get_gains(
    buffer: *mut u32,
    buffer_len: usize,
    count_out: *mut u32,
) -> i32 {
    // SAFETY: upheld by the caller's contract.
    let buf = std::slice::from_raw_parts_mut(buffer, buffer_len);
    match planner::get_gains(buf) {
        Some(n) => {
            *count_out = n as u32;
            0
        }
        None => -1,
    }
}

/// # Safety
/// The caller must uphold this function's pointer and length contracts.
#[no_mangle]
pub unsafe extern "C" fn aether_get_last_target(
    target_out: *mut f32,
    drone_pos_out: *mut f32,
) -> i32 {
    // SAFETY: upheld by the caller's contract.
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

/// # Safety
/// The caller must uphold this function's pointer and length contracts.
#[no_mangle]
pub unsafe extern "C" fn aether_get_graph_nodes(
    positions_buffer: *mut f32,
    positions_len: usize,
    frontier_buffer: *mut u8,
    frontier_len: usize,
    count_out: *mut u32,
) -> i32 {
    // SAFETY: upheld by the caller's contract.
    let pos_buf = std::slice::from_raw_parts_mut(positions_buffer, positions_len);
    // SAFETY: upheld by the caller's contract.
    let frontier_buf = std::slice::from_raw_parts_mut(frontier_buffer, frontier_len);
    match planner::get_graph_nodes(pos_buf, frontier_buf) {
        Some(n) => {
            *count_out = n as u32;
            0
        }
        None => -1,
    }
}

/// # Safety
/// The caller must uphold this function's pointer and length contracts.
#[no_mangle]
pub unsafe extern "C" fn aether_get_graph_edges(
    endpoints_buffer: *mut f32,
    endpoints_len: usize,
    count_out: *mut u32,
) -> i32 {
    // SAFETY: upheld by the caller's contract.
    let buf = std::slice::from_raw_parts_mut(endpoints_buffer, endpoints_len);
    match planner::get_graph_edges(buf) {
        Some(n) => {
            *count_out = n as u32;
            0
        }
        None => -1,
    }
}

/// # Safety
/// The caller must uphold this function's pointer and length contracts.
#[no_mangle]
pub unsafe extern "C" fn aether_get_mode_and_path(
    path_buffer: *mut f32,
    path_len: usize,
    mode_out: *mut u8,
    streak_out: *mut u32,
    path_count_out: *mut u32,
) -> i32 {
    // SAFETY: upheld by the caller's contract.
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

/// # Safety
/// The caller must uphold this function's pointer and length contracts.
#[no_mangle]
pub unsafe extern "C" fn aether_get_frontier_clusters(
    centroids_xyz: *mut f32,
    centroids_len: usize,
    cell_counts: *mut u32,
    cell_counts_len: usize,
    count_out: *mut u32,
) -> i32 {
    // SAFETY: upheld by the caller's contract.
    let centroids_buf = std::slice::from_raw_parts_mut(centroids_xyz, centroids_len);
    // SAFETY: upheld by the caller's contract.
    let counts_buf = std::slice::from_raw_parts_mut(cell_counts, cell_counts_len);
    match planner::get_frontier_clusters(centroids_buf, counts_buf) {
        Some(n) => {
            *count_out = n as u32;
            0
        }
        None => -1,
    }
}
