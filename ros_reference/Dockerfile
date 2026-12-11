# The reference image of the ROS reference harness: ROS 2 Lyrical with the packages that
# the reference programs use, moveit_core of MoveIt 2 with geometric_shapes, srdfdom and
# urdf, OMPL, MoveIt's point cloud updater (moveit_ros_perception) with its occupancy
# map monitor, MoveIt's planning pipeline (moveit_ros_planning) with its OMPL planner
# (moveit_planners_ompl) and its KDL inverse kinematics (moveit_kinematics), MoveIt's
# CHOMP optimizer (chomp_motion_planner), random_numbers, rclcpp, sensor_msgs, tf2's
# buffer (tf2) with the transforms it takes (geometry_msgs),
# pointcloud_to_laserscan, slam_toolbox, Nav2's AMCL, behavior tree nodes
# (nav2_behavior_tree) with BehaviorTree.CPP (behaviortree_cpp), cost map
# (nav2_costmap_2d) with its filters, map server (nav2_map_server) with its vector object
# server, Smac planner (nav2_smac_planner),
# regulated pure pursuit
# controller (nav2_regulated_pure_pursuit_controller), controller server plugins
# (nav2_controller), collision monitor (nav2_collision_monitor) and velocity smoother
# (nav2_velocity_smoother) with nav2_common, which their CMake packages find, the diff
# drive controller of ros2_controllers (diff_drive_controller), libpng, which reads
# the depth frames of the datasets, with OpenSSL's libcrypto, which those packages install
# with its headers (libssl-dev) and which takes the digest of a map the map server loads,
# and the reference program and its plugins built
# against them, for amd64 and arm64. Developers run it through run.sh, and the parity
# tests read the outputs that it wrote.
#
# Every input is pinned, so a rebuild gives the same packages: the base image by the
# digest of its index of both architectures, the ROS packages by a dated snapshot of the
# ROS repository, and the Ubuntu packages by a dated snapshot of the primary Ubuntu
# archive, which holds both architectures. The two snapshots hold the version of every
# package of the base image (built 2026-10-27T00:32:46Z), and apt keeps those versions.
# ros-snapshots.asc is the key that signs the ROS snapshots (fingerprint 4B63 CF8F DE49
# 746E 98FA 01DD AD19 BAB3 CBF1 25EA, valid until 2027-06-01); the README says how to
# renew it.
FROM docker.io/library/ros:lyrical-ros-base@sha256:3224ee150cb02eb89a5e0811bc267b57ed3a91b9c10191df57810726a7e916d7

ARG ROS_SNAPSHOT=2026-10-05
ARG UBUNTU_SNAPSHOT=20261027T000000Z

# The Ubuntu snapshots serve the primary archive, which holds arm64 too, so the sources of
# the arm64 base image name the primary archive in place of the ports archive. The update
# fails when it cannot fetch an index (--error-on=any), so an outage of a snapshot server
# fails the build there, with apt's fetch error.
COPY ros-snapshots.asc /usr/share/keyrings/ros-snapshots.asc
RUN rm /etc/apt/sources.list.d/ros2.sources \
 && sed -i 's|http://ports.ubuntu.com/ubuntu-ports/|http://archive.ubuntu.com/ubuntu/|' \
      /etc/apt/sources.list.d/ubuntu.sources \
 && printf 'Types: deb\nURIs: http://snapshots.ros.org/lyrical/%s/ubuntu\nSuites: resolute\nComponents: main\nSigned-By: /usr/share/keyrings/ros-snapshots.asc\n' \
      "$ROS_SNAPSHOT" > /etc/apt/sources.list.d/ros2-snapshot.sources \
 && apt-get update --error-on=any --snapshot "$UBUNTU_SNAPSHOT" \
 && apt-get install --yes --no-install-recommends --snapshot "$UBUNTU_SNAPSHOT" \
      build-essential \
      cmake \
      libpng-dev \
      nlohmann-json3-dev \
      ros-lyrical-behaviortree-cpp \
      ros-lyrical-chomp-motion-planner \
      ros-lyrical-diff-drive-controller \
      ros-lyrical-geometric-shapes \
      ros-lyrical-moveit-core \
      ros-lyrical-moveit-kinematics \
      ros-lyrical-moveit-planners-ompl \
      ros-lyrical-moveit-ros-occupancy-map-monitor \
      ros-lyrical-moveit-ros-perception \
      ros-lyrical-moveit-ros-planning \
      ros-lyrical-nav2-amcl \
      ros-lyrical-nav2-behavior-tree \
      ros-lyrical-nav2-collision-monitor \
      ros-lyrical-nav2-common \
      ros-lyrical-nav2-controller \
      ros-lyrical-nav2-costmap-2d \
      ros-lyrical-nav2-map-server \
      ros-lyrical-nav2-regulated-pure-pursuit-controller \
      ros-lyrical-nav2-smac-planner \
      ros-lyrical-nav2-velocity-smoother \
      ros-lyrical-ompl \
      ros-lyrical-pointcloud-to-laserscan \
      ros-lyrical-random-numbers \
      ros-lyrical-rclcpp \
      ros-lyrical-sensor-msgs \
      ros-lyrical-slam-toolbox \
      ros-lyrical-srdfdom \
      ros-lyrical-tf2 \
      ros-lyrical-urdf \
 && rm -rf /var/lib/apt/lists/*

COPY CMakeLists.txt /src/
COPY reference_programs /src/reference_programs
RUN . /opt/ros/lyrical/setup.sh \
 && cmake -S /src -B /tmp/build -DCMAKE_BUILD_TYPE=Release \
 && cmake --build /tmp/build --parallel 4 \
 && cmake --install /tmp/build --prefix /usr/local \
 && rm -rf /tmp/build

# pluginlib finds the reference program's plugins through the ament index at the program's
# install prefix, and the entrypoint's setup.sh puts the ROS prefix before it.
ENV AMENT_PREFIX_PATH=/usr/local

# The reference program loads the ROS libraries through the environment that
# setup.sh exports.
ENTRYPOINT ["/ros_entrypoint.sh"]
