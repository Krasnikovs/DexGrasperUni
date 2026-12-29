FROM ubuntu:22.04
ARG USERNAME=rosuser
ENV MY_USERNAME rosuser
ARG USER_UID=1000
ARG USER_GID=$USER_UID

RUN groupadd --gid $USER_GID $USERNAME
RUN useradd --uid $USER_UID --gid $USER_GID -m $USERNAME

ARG DEBIAN_FRONTEND=noninteractive

ENV LC_ALL C.UTF-8

ENV LANG C.UTF-8

# COPY entrypoint.sh /usr/local/bin/entrypoint.sh
# RUN chmod +x /usr/local/bin/entrypoint.sh

RUN set -x && \
    apt-get update && \
    apt-get upgrade -y && \
    apt-get install -y --no-install-recommends ca-certificates wget sudo curl && \
    apt-get install -y bash-completion && \
    apt-get install -y gdb
# RUN apt-get install -y sudo
RUN echo $USERNAME ALL=\(root\) NOPASSWD:ALL > /etc/sudoers.d/$USERNAME
RUN chmod 0440 /etc/sudoers.d/$USERNAME
# RUN apt-get update && apt-get upgrade -y

RUN apt-get install -y \
    lsb-release \
    gnupg2 \
    build-essential \
    cmake \
    git

RUN apt install -y software-properties-common && \
    add-apt-repository universe

RUN apt update && apt install curl -y && \
    export ROS_APT_SOURCE_VERSION=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | grep -F "tag_name" | awk -F'"' '{print $4}') && \
    curl -L -o /tmp/ros2-apt-source.deb "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.$(. /etc/os-release && echo ${UBUNTU_CODENAME:-${VERSION_CODENAME}})_all.deb" && \
    dpkg -i /tmp/ros2-apt-source.deb

RUN apt update && apt install -y python3-rosdep2 \
    python3-pip \
    python3-rosinstall-generator \
    build-essential

RUN apt install -y python3-vcstools
RUN apt update && apt install -y python3-vcstool

RUN rm /etc/ros/rosdep/sources.list.d/20-default.list && \ 
    rosdep init

COPY 20-default.list /etc/ros/rosdep/sources.list.d/20-default.list

RUN add-apt-repository ppa:malcscott/ppa && \
    apt update && \
# fix
    apt install -y apt-utils \ 
    gazebo libboost-thread1.74.0 libtool libboost-filesystem1.74.0 && \ 
# RUN apt update &&  apt install -y python3-catkin-pkg-modules python3-rosdistro-modules python3-rospkg-modules && \
# #
    apt install -y hddtemp

RUN rosdep update

RUN cd /home/rosuser && \
    mkdir -p noetic_ws/src && \
    cd noetic_ws && \
    rosinstall_generator desktop --rosdistro noetic --deps --tar > noetic-desktop.rosinstall && \
    vcs import --input noetic-desktop.rosinstall ./src && \
    rosdep install --from-paths ./src --ignore-packages-from-source --rosdistro noetic -y

COPY rosconsole_log4cxx.cpp /home/rosuser/noetic_ws/src/rosconsole/src/rosconsole/impl/rosconsole_log4cxx.cpp
COPY thread_test.cpp /home/rosuser/noetic_ws/src/rosconsole/test/thread_test.cpp
COPY utest.cpp /home/rosuser/noetic_ws/src/rosconsole/test/utest.cpp
COPY change_cpp.py /home/rosuser/noetic_ws/change_cpp.py

RUN cd /home/rosuser/noetic_ws && \
    python3 change_cpp.py && \
    mkdir -p /opt/ros/noetic && \
    ./src/catkin/bin/catkin_make_isolated --install -j6 -DCMAKE_BUILD_TYPE=Release --install-space /opt/ros/noetic

RUN apt update && \
    apt install -y ros-humble-desktop

RUN cd /home/rosuser &&\
    git clone https://github.com/ros2/ros1_bridge.git && \
    apt install -y python3-colcon-common-extensions

RUN cd /home/rosuser/ros1_bridge && \
    colcon build --symlink-install --packages-skip ros1_bridge

RUN rm /bin/sh && ln -s /bin/bash /bin/sh

RUN cd /home/rosuser/ros1_bridge && source /opt/ros/noetic/setup.bash && \
    source /opt/ros/humble/setup.bash && \
    colcon build --symlink-install --packages-select ros1_bridge --cmake-force-configure

# RUN sh -c 'echo "deb http://packages.ros.org/ros/ubuntu $(lsb_release -sc) main" > /etc/apt/sources.list.d/ros-latest.list'
# RUN curl -s https://raw.githubusercontent.com/ros/rosdistro/master/ros.asc | apt-key add -

# RUN apt-get update && apt-get install -y \
#     python3-rosdep \
#     python3-rosinstall \
#     python3-rosinstall-generator \
#     python3-wstool \
#     python3-rosdep \
#     python3-catkin-tools
    # python3-pip \
    # python3-rosbag \
	# git wget autoconf automake nano \
	# python3-dev \
	# libeigen3-dev libboost-all-dev libsuitesparse-dev \
	# libopencv-dev \
	# libpoco-dev libtbb-dev libblas-dev liblapack-dev libv4l-dev \
	# python3-osrf-pycommon \
    # ipython3 python3-wxgtk4.0 python3-tk python3-igraph python3-pyx \
    # && rm -rf /var/lib/apt/lists/*

# RUN rosdep init && rosdep update

# RUN pip3 install scipy numpy matplotlib rosbags cv_bridge opencv-python

# RUN echo "source /opt/ros/noetic/setup.bash" >> /home/$USERNAME/.bashrc
ENV SHELL=/bin/bash

# ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]

USER $USERNAME
CMD ["/bin/bash"]