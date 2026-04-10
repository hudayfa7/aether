cmake_minimum_required(VERSION 3.16)
project(aether_ros_bridge)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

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
    pthread
    dl
    m
)

ament_target_dependencies(exploration_node
    rclcpp
    sensor_msgs
    nav_msgs
    geometry_msgs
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

ament_package()
