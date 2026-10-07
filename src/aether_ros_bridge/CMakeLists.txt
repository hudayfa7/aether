cmake_minimum_required(VERSION 3.16)
project(aether_ros_bridge)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)  # C12: aether/diagnostics
find_package(tf2_ros REQUIRED)
find_package(tf2_sensor_msgs REQUIRED)

# CUDA runtime — libaether_core.a bundles the raycast kernel .o plus the
# Rust wrappers in cuda_bridge.rs, both of which call into libcudart. When
# consumed as a staticlib, build.rs's rustc-link-lib directives don't flow
# through to this CMake link step, so we resolve cudart ourselves.
find_package(CUDAToolkit QUIET)
if(NOT CUDAToolkit_FOUND)
    if(EXISTS "/usr/local/cuda/lib64/libcudart.so")
        set(CUDA_RUNTIME_LIB "/usr/local/cuda/lib64/libcudart.so")
    else()
        message(FATAL_ERROR
            "CUDA runtime not found. Install cuda-toolkit or set CUDAToolkit_ROOT.")
    endif()
else()
    set(CUDA_RUNTIME_LIB CUDA::cudart)
endif()

# ============================================================
# Step 1: Build the Rust crate via Cargo (produces libaether_core.a)
# ============================================================
set(AETHER_CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../aether_core")
set(RUST_LIB_DIR "${AETHER_CORE_DIR}/target/release")
set(RUST_LIB "${RUST_LIB_DIR}/libaether_core.a")

add_custom_command(
    OUTPUT ${RUST_LIB}
    COMMAND cargo build --release --manifest-path ${AETHER_CORE_DIR}/Cargo.toml
    WORKING_DIRECTORY ${AETHER_CORE_DIR}
    COMMENT "Building aether_core Rust library (release)"
    DEPENDS
        ${AETHER_CORE_DIR}/src/lib.rs
        ${AETHER_CORE_DIR}/src/planner.rs
        ${AETHER_CORE_DIR}/src/voxel_grid.rs
        ${AETHER_CORE_DIR}/src/sampler.rs
        ${AETHER_CORE_DIR}/src/cuda_bridge.rs
        ${AETHER_CORE_DIR}/src/graph.rs
        ${AETHER_CORE_DIR}/src/swarm.rs
        ${AETHER_CORE_DIR}/src/world_memory.rs
        ${AETHER_CORE_DIR}/src/frontier.rs
        ${AETHER_CORE_DIR}/src/viewpoint.rs
        ${AETHER_CORE_DIR}/src/residue.rs
        ${AETHER_CORE_DIR}/cuda/raycast_kernel.cu
        ${AETHER_CORE_DIR}/cuda/cuda_wrapper.h
        ${AETHER_CORE_DIR}/Cargo.toml
        ${AETHER_CORE_DIR}/build.rs
)

add_custom_target(aether_core_build DEPENDS ${RUST_LIB})

# ============================================================
# Step 2: Build the C++ ROS 2 node, linking the Rust static lib
# ============================================================
add_executable(exploration_node
    src/exploration_node.cpp
)

add_dependencies(exploration_node aether_core_build)

target_include_directories(exploration_node PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(exploration_node
    ${RUST_LIB}
    ${CUDA_RUNTIME_LIB}
    stdc++
    pthread
    dl
    m
)

ament_target_dependencies(exploration_node
    rclcpp
    sensor_msgs
    nav_msgs
    geometry_msgs
    visualization_msgs
    diagnostic_msgs
    tf2_ros
    tf2_sensor_msgs
)

# ============================================================
# Install
# ============================================================
install(TARGETS exploration_node
    DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch/
    DESTINATION share/${PROJECT_NAME}/launch
    OPTIONAL
)

install(DIRECTORY config/
    DESTINATION share/${PROJECT_NAME}/config
    OPTIONAL
)

# ============================================================
# Tests (R5C1) — hermetic gtest for the pure odom-pairing header.
# Compiles ONLY test/test_odom_pairing.cpp against include/; links no
# Rust lib, no cudart, needs no ROS context or GPU (brief S7). This
# block adds the gtest target ONLY — the pre-existing ament_lint
# test_depends in package.xml stay deliberately UNWIRED (W-2: no new
# lint gates).
# ============================================================
if(BUILD_TESTING)
    find_package(ament_cmake_gtest REQUIRED)
    ament_add_gtest(test_odom_pairing test/test_odom_pairing.cpp)
    target_include_directories(test_odom_pairing PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    # C12: hermetic gtest for the pure diagnostics builder. Links the
    # diagnostic_msgs typesupport only — no Rust lib, no cudart, no ROS
    # context (the cbindgen header is included for the struct layout;
    # no FFI function is called).
    ament_add_gtest(test_diagnostics test/test_diagnostics.cpp)
    target_include_directories(test_diagnostics PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    ament_target_dependencies(test_diagnostics diagnostic_msgs)
    # P2: hermetic gtest for the subscription QoS factories. Links rclcpp
    # for the rclcpp::QoS type only — no rclcpp::init, no node, no RMW
    # participant (never joins a co-running sim's discovery).
    ament_add_gtest(test_bridge_qos test/test_bridge_qos.cpp)
    target_include_directories(test_bridge_qos PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    ament_target_dependencies(test_bridge_qos rclcpp)
    # S3-3: hermetic gtest for the refusal-class decode. Links the
    # geometry_msgs typesupport only — no Rust lib, no cudart, no ROS
    # context (the cbindgen header supplies the two class constants; no
    # FFI function is called).
    ament_add_gtest(test_refusal_class test/test_refusal_class.cpp)
    target_include_directories(test_refusal_class PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    ament_target_dependencies(test_refusal_class geometry_msgs)
endif()

ament_package()
