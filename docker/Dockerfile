# syntax=docker/dockerfile:1.7
# SPDX-License-Identifier: Apache-2.0
#
# x86_64 simulation image: one headless flight (scripts/sim_headless.sh) or a dev shell.
# Build from the repo root:
#   docker build -f docker/Dockerfile -t aether:dev \
#     --build-arg AETHER_GIT_SHA=$(git rev-parse HEAD) --build-arg UID=$(id -u) --build-arg GID=$(id -g) .

ARG CUDA_IMAGE=nvidia/cuda:13.0.2-devel-ubuntu22.04

FROM ${CUDA_IMAGE} AS base
ARG DEBIAN_FRONTEND=noninteractive
ENV LANG=C.UTF-8 LC_ALL=C.UTF-8 TZ=Etc/UTC
# gz headless rendering needs the driver's EGL, which the CUDA image's default capabilities leave out.
ENV NVIDIA_DRIVER_CAPABILITIES=all

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl gnupg lsb-release locales sudo tzdata \
    && rm -rf /var/lib/apt/lists/*

# gz Garden and its ROS bridge come from the OSRF repo, not the ROS one.
ARG ROS_APT_SOURCE_VERSION=1.2.0
RUN curl -fsSL -o /tmp/ros2-apt-source.deb \
        "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.jammy_all.deb" \
    && apt-get update && apt-get install -y --no-install-recommends /tmp/ros2-apt-source.deb \
    && rm -f /tmp/ros2-apt-source.deb \
    && curl -fsSL https://packages.osrfoundation.org/gazebo.gpg -o /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg \
    && echo "deb [arch=amd64 signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] http://packages.osrfoundation.org/gazebo/ubuntu-stable jammy main" \
        > /etc/apt/sources.list.d/gazebo-stable.list \
    && rm -rf /var/lib/apt/lists/*

# The PX4 build deps are PX4's Tools/setup/ubuntu.sh list without its simulators.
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

# Without this glvnd entry gz headless rendering falls back to software EGL.
RUN mkdir -p /usr/share/glvnd/egl_vendor.d \
    && echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' \
        > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

# Use the host's UID/GID so the bind-mounted logs_local/runs stays yours.
ARG UID=1000
ARG GID=1000
RUN groupadd -g ${GID} aether \
    && useradd -m -u ${UID} -g ${GID} -s /bin/bash aether \
    && echo 'aether ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/aether \
    && mkdir -p /opt/PX4-Autopilot /opt/px4_ros_ws \
    && chown aether:aether /opt/PX4-Autopilot /opt/px4_ros_ws

FROM base AS toolchain
ARG DEBIAN_FRONTEND=noninteractive

# PX4 v1.14's generators break on empy 4.x.
RUN python3 -m pip install --no-cache-dir \
        empy==3.3.4 pyros-genmsg kconfiglib jinja2 jsonschema packaging toml \
        future lxml numpy pyyaml cerberus pyserial pymavlink pyulog nunavut \
        argcomplete psutil pygments requests six coverage wheel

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

# px4_msgs must match PX4 v1.14.3's messages; the harness preflight refuses a newer one.
ARG PX4_MSGS_COMMIT=ffb6e80e1c17e5714395611a020c282a87af8fa4
RUN mkdir -p /opt/px4_ros_ws/src \
    && git clone --branch release/1.14 https://github.com/PX4/px4_msgs.git /opt/px4_ros_ws/src/px4_msgs \
    && git -C /opt/px4_ros_ws/src/px4_msgs checkout -q ${PX4_MSGS_COMMIT} \
    && bash -c "source /opt/ros/humble/setup.bash && cd /opt/px4_ros_ws && colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release" \
    && rm -rf /opt/px4_ros_ws/build /opt/px4_ros_ws/log \
    && ln -s /opt/px4_ros_ws /home/aether/px4_ros_com_ws

# PX4's version header needs a NuttX tag even for SITL, which a shallow clone lacks.
ARG PX4_TAG=v1.14.3
ARG PX4_NUTTX_TAG=nuttx-10.3.0
RUN git clone --depth 1 --branch ${PX4_TAG} --recurse-submodules --shallow-submodules \
        https://github.com/PX4/PX4-Autopilot.git /opt/PX4-Autopilot \
    && cd /opt/PX4-Autopilot \
    && git -C platforms/nuttx/NuttX/nuttx fetch --depth 1 --no-tags origin tag ${PX4_NUTTX_TAG} \
    && make px4_sitl_default -j"$(nproc)" \
    && find build/px4_sitl_default -type f \( -name '*.o' -o -name '*.a' \) -delete \
    && ln -s /opt/PX4-Autopilot /home/aether/PX4-Autopilot

ARG RUST_TOOLCHAIN=1.94.1
ARG CBINDGEN_VERSION=0.29.2
ENV PATH=/home/aether/.cargo/bin:${PATH}
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --profile minimal --default-toolchain ${RUST_TOOLCHAIN} --component rustfmt --component clippy \
    && cargo install cbindgen --version ${CBINDGEN_VERSION} --locked \
    && rm -rf /home/aether/.cargo/registry /home/aether/.cargo/git

FROM toolchain AS aether
ARG DEBIAN_FRONTEND=noninteractive
ENV AETHER_WS=/home/aether/aether_ws
WORKDIR /home/aether/aether_ws

# Crates are fetched in their own layer so a source edit does not refetch them.
COPY --chown=aether:aether src/aether_core/Cargo.toml src/aether_core/Cargo.lock src/aether_core/
# cargo needs a lib target to fetch; a stub stands in until the real sources arrive.
RUN cd src/aether_core && mkdir -p src && touch src/lib.rs && cargo fetch --locked && rm src/lib.rs

COPY --chown=aether:aether . /home/aether/aether_ws/

# Source only humble and px4_msgs: the workspace must not overlay itself.
RUN bash -c "source /opt/ros/humble/setup.bash \
        && source /opt/px4_ros_ws/install/setup.bash \
        && colcon build --event-handlers console_cohesion+" \
    && rm -rf log

# The image has no .git, so the harness reads the commit from AETHER_GIT_SHA.
ARG AETHER_GIT_SHA=unknown
ENV AETHER_GIT_SHA=${AETHER_GIT_SHA}

RUN printf '%s\n' \
        'source /opt/ros/humble/setup.bash' \
        'source /opt/px4_ros_ws/install/setup.bash' \
        'source /home/aether/aether_ws/install/setup.bash' \
        'export AETHER_WS=/home/aether/aether_ws' \
        >> /home/aether/.bashrc

# Default: one headless flight; compose or docker run append harness args.
CMD ["scripts/sim_headless.sh", "--no-build"]
