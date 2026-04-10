// SPDX-License-Identifier: Apache-2.0

mod planner;
mod voxel_grid;

/// # Safety
/// The caller must uphold this function's pointer and length contracts.
#[no_mangle]
pub unsafe extern "C" fn aether_plan_next_target(
    odom: *const f32,
    cloud_xyz: *const f32,
    cloud_count: usize,
    target_out: *mut f32,
) -> i32 {
    // SAFETY: upheld by the caller's contract.
    let odom_slice = std::slice::from_raw_parts(odom, 7);
    // SAFETY: upheld by the caller's contract.
    let cloud_slice = std::slice::from_raw_parts(cloud_xyz, cloud_count * 3);
    // SAFETY: upheld by the caller's contract.
    let target_slice = std::slice::from_raw_parts_mut(target_out, 4);

    planner::compute_target(odom_slice, cloud_slice, target_slice)
}

#[no_mangle]
pub extern "C" fn aether_planner_init() -> i32 {
    planner::init()
}

#[no_mangle]
pub extern "C" fn aether_planner_shutdown() {
    planner::shutdown();
}
