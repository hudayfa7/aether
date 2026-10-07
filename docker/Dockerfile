# syntax=docker/dockerfile:1.7
# SPDX-License-Identifier: Apache-2.0
#
# AETHER dev/sim image (C13, x86_64 dev box — NOT the Jetson image, which is
# Phase 8's docker/Dockerfile.jetson). One image runs the headless
# acceptance harness (scripts/sim_headless.sh) with GPU rendering, or an
# interactive dev shell. Mirrors the dev box exactly:
#   CUDA 13.0 (nvidia/cuda devel, Ubuntu 22.04) · ROS 2 Humble (ros-base +
#   the bridge/launcher deps) · gz Garden 7.9 + ros_gz garden bridge ·
#   PX4 v1.14.3 SITL built from source · px4_msgs release/1.14 (the 20-field
#   VehicleOdometry shape PX4 v1.14.3 speaks) in /opt/px4_ros_ws ·
#   Micro-XRCE-DDS-Agent v3.0.1 · Rust 1.94.1 + cbindgen 0.29.2 · the AETHER
#   workspace built with colcon.
#
# Layer order = change frequency: apt/ROS/gz (rarely) -> PX4 + px4_msgs +
# agent + Rust toolchain (rarely) -> cargo deps (Cargo.lock) -> AETHER
# sources + colcon build (every commit). An AETHER source change rebuilds
# only the last stage.
#
# Layout inside the image (the harness derives every path from $HOME /
# $AETHER_WS, so the dev-box conventions are reproduced by symlink):
#   /opt/PX4-Autopilot  <- ~/PX4-Autopilot      (harness --px4-dir default)
#   /opt/px4_ros_ws     <- ~/px4_ros_com_ws     (procs.ROS_SETUP source order)
#   /home/aether/aether_ws                       ($AETHER_WS; the built tree)
#
# Build (from the repo root):
#   docker build -f docker/Dockerfile -t aether:dev \
#     --build-arg AETHER_GIT_SHA=$(git rev-parse HEAD) .
# or `docker compose -f docker/docker-compose.yaml build` (same args).

ARG CUDA_IMAGE=nvidia/cuda:13.0.2-devel-ubuntu22.04

# ---------------------------------------------------------------- base --
# Ubuntu 22.04 + CUDA 13.0 devel, ROS 2 Humble, gz Garden, ros_gz bridge,
# PX4 build deps, EGL for headless rendering.
FROM ${CUDA_IMAGE} AS base
ARG DEBIAN_FRONTEND=noninteractive
ENV LANG=C.UTF-8 LC_ALL=C.UTF-8 TZ=Etc/UTC
# The CUDA images default to compute,utility; gz --headless-rendering needs
# the driver's EGL (graphics). `all` also covers `docker run --gpus all`
# users who forget -e NVIDIA_DRIVER_CAPABILITIES.
ENV NVIDIA_DRIVER_CAPABILITIES=all

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl gnupg lsb-release locales sudo tzdata \
    && rm -rf /var/lib/apt/lists/*

# ROS 2 apt source (the ros-apt-source .deb is the current official way;
# pinned to the dev box's installed version) + OSRF gazebo-stable (gz
# Garden and the ros-humble-ros-gzgarden-* bridge live there, not in the
# ROS repo).
ARG ROS_APT_SOURCE_VERSION=1.2.0
RUN curl -fsSL -o /tmp/ros2-apt-source.deb \
        "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.jammy_all.deb" \
    && apt-get update && apt-get install -y --no-install-recommends /tmp/ros2-apt-source.deb \
    && rm -f /tmp/ros2-apt-source.deb \
    && curl -fsSL https://packages.osrfoundation.org/gazebo.gpg -o /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg \
    && echo "deb [arch=amd64 signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] http://packages.osrfoundation.org/gazebo/ubuntu-stable jammy main" \
        > /etc/apt/sources.list.d/gazebo-stable.list \
    && rm -rf /var/lib/apt/lists/*

# ROS 2 Humble ros-base + what the bridge/launcher/harness use beyond it
# (tf2_sensor_msgs, diagnostic/visualization msgs, the garden ros_gz
# bridge, colcon, rosbag2 default storage); gz Garden (gz-sim7 + all the
# -dev libs PX4's gz_bridge module links against); PX4 v1.14.3 build deps
# (Tools/setup/ubuntu.sh's "general dependencies" list, minus the
# simulators it would install); EGL/GL client libs for headless rendering.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-humble-ros-base \
        ros-humble-tf2-ros ros-humble-tf2-sensor-msgs \
        ros-humble-diagnostic-msgs ros-humble-visualization-msgs \
        ros-humble-rosbag2-storage-default-plugins \
        ros-humble-ros-gzgarden-bridge \
        gz-garden \
        python3-colcon-common-extensions python3-numpy python3-yaml python3-pytest \
        python3-pip python3-dev python3-setuptools python3-wheel \
        astyle build-essential cmake cppcheck file g++ gcc gdb git lcov \
        libfuse2 libxml2-dev libxml2-utils make ninja-build pkg-config \
        rsync shellcheck unzip zip \
        libglvnd0 libgl1 libglx0 libegl1 libgles2 \
        coreutils procps \
    && rm -rf /var/lib/apt/lists/*

# glvnd EGL vendor ICD for the NVIDIA driver the runtime mounts in
# (libEGL_nvidia.so.0). gz's ogre2 --headless-rendering selects EGL through
# glvnd; without this file it falls back to a software/dri2 path.
RUN mkdir -p /usr/share/glvnd/egl_vendor.d \
    && echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' \
        > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

# Non-root user (uid matches the dev box so bind-mounted logs_local/runs
# stays owned by the host user). The build stages below run as this user
# so ownership is right from the start (a late chown would duplicate every
# layer under overlayfs).
ARG UID=1000
ARG GID=1000
RUN groupadd -g ${GID} aether \
    && useradd -m -u ${UID} -g ${GID} -s /bin/bash aether \
    && echo 'aether ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/aether \
    && mkdir -p /opt/PX4-Autopilot /opt/px4_ros_ws \
    && chown aether:aether /opt/PX4-Autopilot /opt/px4_ros_ws

# ----------------------------------------------------------- toolchain --
# PX4 python deps, Micro-XRCE-DDS-Agent, px4_msgs, PX4 SITL, Rust.
FROM base AS toolchain
ARG DEBIAN_FRONTEND=noninteractive

# PX4 v1.14.3 python build deps (Tools/setup/requirements.txt minus the
# plotting/analysis extras). empy is pinned: PX4 v1.14's generators break
# on empy 4.x, and requirements.txt's `empy>=3.3` would pull it.
RUN python3 -m pip install --no-cache-dir \
        empy==3.3.4 pyros-genmsg kconfiglib jinja2 jsonschema packaging toml \
        future lxml numpy pyyaml cerberus pyserial pymavlink pyulog nunavut \
        argcomplete psutil pygments requests six coverage wheel

# Micro-XRCE-DDS-Agent v3.0.1 (the dev box's /usr/local/bin/MicroXRCEAgent;
# its CMake superbuild fetches Fast-DDS/Fast-CDR itself).
ARG XRCE_AGENT_TAG=v3.0.1
RUN git clone --depth 1 --branch ${XRCE_AGENT_TAG} https://github.com/eProsima/Micro-XRCE-DDS-Agent.git /tmp/xrce \
    && cmake -S /tmp/xrce -B /tmp/xrce/build -DCMAKE_BUILD_TYPE=Release -DUAGENT_BUILD_EXECUTABLE=ON \
    && cmake --build /tmp/xrce/build -j"$(nproc)" \
    && cmake --install /tmp/xrce/build \
    && ldconfig \
    && rm -rf /tmp/xrce

USER aether
ENV HOME=/home/aether
WORKDIR /home/aether

# px4_msgs release/1.14 at the dev box's commit (PX4 v1.14.3 wire shape:
# VehicleOdometry 13 fields / VehicleStatus 37 — the harness preflight pins
# these and refuses a newer px4_msgs: `main` has VehicleStatus 39, and a
# first cut of this file pinned main's sha by mistake; the preflight
# stopped it at S0 with exit 2). Built in /opt/px4_ros_ws; the harness's
# $HOME/px4_ros_com_ws convention is a symlink to it.
ARG PX4_MSGS_COMMIT=ffb6e80e1c17e5714395611a020c282a87af8fa4
RUN mkdir -p /opt/px4_ros_ws/src \
    && git clone --branch release/1.14 https://github.com/PX4/px4_msgs.git /opt/px4_ros_ws/src/px4_msgs \
    && git -C /opt/px4_ros_ws/src/px4_msgs checkout -q ${PX4_MSGS_COMMIT} \
    && bash -c "source /opt/ros/humble/setup.bash && cd /opt/px4_ros_ws && colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release" \
    && rm -rf /opt/px4_ros_ws/build /opt/px4_ros_ws/log \
    && ln -s /opt/px4_ros_ws /home/aether/px4_ros_com_ws

# PX4-Autopilot v1.14.3 SITL. Shallow clone with shallow submodules (the
# build's submodule check only needs them present at the recorded shas),
# `make px4_sitl_default` (gz_bridge links the gz Garden dev libs above).
# The version-header generator reads the NuttX submodule's `nuttx-X.Y.Z`
# tags even for SITL and dies on an empty list, so the one tag the v1.14
# NuttX branch is based on is fetched (--no-tags, depth 1: one snapshot,
# not NuttX's whole tag history). Object/archive intermediates are pruned
# afterwards (~250 MB; the px4 binary and the px4-<module> client tools in
# bin/ are what runs).
ARG PX4_TAG=v1.14.3
ARG PX4_NUTTX_TAG=nuttx-10.3.0
RUN git clone --depth 1 --branch ${PX4_TAG} --recurse-submodules --shallow-submodules \
        https://github.com/PX4/PX4-Autopilot.git /opt/PX4-Autopilot \
    && cd /opt/PX4-Autopilot \
    && git -C platforms/nuttx/NuttX/nuttx fetch --depth 1 --no-tags origin tag ${PX4_NUTTX_TAG} \
    && make px4_sitl_default -j"$(nproc)" \
    && find build/px4_sitl_default -type f \( -name '*.o' -o -name '*.a' \) -delete \
    && ln -s /opt/PX4-Autopilot /home/aether/PX4-Autopilot

# Rust toolchain pinned to the dev box (rustup), cbindgen pinned.
ARG RUST_TOOLCHAIN=1.94.1
ARG CBINDGEN_VERSION=0.29.2
ENV PATH=/home/aether/.cargo/bin:${PATH}
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --profile minimal --default-toolchain ${RUST_TOOLCHAIN} --component rustfmt --component clippy \
    && cargo install cbindgen --version ${CBINDGEN_VERSION} --locked \
    && rm -rf /home/aether/.cargo/registry /home/aether/.cargo/git

# -------------------------------------------------------------- aether --
# The AETHER workspace. Cargo deps are fetched from Cargo.lock in their
# own layer so a source edit does not refetch crates.
FROM toolchain AS aether
ARG DEBIAN_FRONTEND=noninteractive
ENV AETHER_WS=/home/aether/aether_ws
WORKDIR /home/aether/aether_ws

COPY --chown=aether:aether src/aether_core/Cargo.toml src/aether_core/Cargo.lock src/aether_core/
# cargo refuses to parse a package whose lib target is missing, so a stub
# lib.rs stands in for the fetch; the real tree's COPY below overwrites it.
RUN cd src/aether_core && mkdir -p src && touch src/lib.rs && cargo fetch --locked && rm src/lib.rs

COPY --chown=aether:aether . /home/aether/aether_ws/

# Full polyglot build: cargo (zenoh, cbindgen header) + nvcc multi-arch
# kernel (sm_87 + sm_120 + PTX; nvcc 13.0 from the base image) + the C++
# node + the python packages. Source order = humble + px4_msgs only (the
# workspace must not overlay itself at build time).
RUN bash -c "source /opt/ros/humble/setup.bash \
        && source /opt/px4_ros_ws/install/setup.bash \
        && colcon build --event-handlers console_cohesion+" \
    && rm -rf log

# The workspace tree the manifest binds runs to: no .git is copied (see
# .dockerignore), so the build-time sha is baked and the harness manifest
# reports it as AETHER_GIT_SHA (manifest.git_info fallback).
ARG AETHER_GIT_SHA=unknown
ENV AETHER_GIT_SHA=${AETHER_GIT_SHA}

# Interactive convenience for the `dev` service: source the stack.
RUN printf '%s\n' \
        'source /opt/ros/humble/setup.bash' \
        'source /opt/px4_ros_ws/install/setup.bash' \
        'source /home/aether/aether_ws/install/setup.bash' \
        'export AETHER_WS=/home/aether/aether_ws' \
        >> /home/aether/.bashrc

# Default: one headless acceptance run (args appended by compose / docker run).
CMD ["scripts/sim_headless.sh", "--no-build"]
