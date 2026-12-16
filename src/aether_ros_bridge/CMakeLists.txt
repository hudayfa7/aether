# SPDX-License-Identifier: Apache-2.0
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

# The static library does not carry its CUDA runtime link, so resolve cudart here.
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

# Build the Rust crate with Cargo (libaether_core.a).
set(AETHER_CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../aether_core")
set(RUST_LIB_DIR "${AETHER_CORE_DIR}/target/release")
set(RUST_LIB "${RUST_LIB_DIR}/libaether_core.a")
file(GLOB_RECURSE AETHER_CORE_RS CONFIGURE_DEPENDS ${AETHER_CORE_DIR}/src/*.rs)

add_custom_command(
    OUTPUT ${RUST_LIB}
    COMMAND cargo build --release --manifest-path ${AETHER_CORE_DIR}/Cargo.toml
    WORKING_DIRECTORY ${AETHER_CORE_DIR}
    COMMENT "Building aether_core Rust library (release)"
    DEPENDS
        ${AETHER_CORE_RS}
        ${AETHER_CORE_DIR}/cuda/raycast_kernel.cu
        ${AETHER_CORE_DIR}/cuda/cuda_wrapper.h
        ${AETHER_CORE_DIR}/Cargo.toml
        ${AETHER_CORE_DIR}/build.rs
)

add_custom_target(aether_core_build DEPENDS ${RUST_LIB})

# The C++ node, linked against the Rust static library.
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

# Hermetic gtests: no Rust library, CUDA, ROS context or GPU.
if(BUILD_TESTING)
    find_package(ament_cmake_gtest REQUIRED)
    ament_add_gtest(test_odom_pairing test/test_odom_pairing.cpp)
    target_include_directories(test_odom_pairing PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    ament_add_gtest(test_diagnostics test/test_diagnostics.cpp)
    target_include_directories(test_diagnostics PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    ament_target_dependencies(test_diagnostics diagnostic_msgs)
    ament_add_gtest(test_bridge_qos test/test_bridge_qos.cpp)
    target_include_directories(test_bridge_qos PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    ament_target_dependencies(test_bridge_qos rclcpp)
    ament_add_gtest(test_refusal_class test/test_refusal_class.cpp)
    target_include_directories(test_refusal_class PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    ament_target_dependencies(test_refusal_class geometry_msgs)
endif()

ament_package()
