#!/usr/bin/env bash
set -e
source /opt/ros/humble/setup.bash
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ ! -f install/setup.bash ]]; then
    echo 'Workspace chưa build. Chạy: colcon build --symlink-install'
    exit 1
fi
source install/setup.bash
exec ros2 launch arm_demo display.launch.py "$@"
