#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
environment="$root/.venv/isaacsim-5.1"
python="$environment/bin/python"

if [[ ! -x "$python" ]]; then
    printf 'Isaac Sim Python is missing at %s\n' "$python" >&2
    exit 1
fi

export NEUROFUSION_ASSETS="${NEUROFUSION_ASSETS:-$root/../assets}"
if [[ -f "$environment/runtime/eula-accepted" ]]; then
    export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
fi
export XDG_CACHE_HOME="$environment/kit/cache"
export XDG_CONFIG_HOME="$environment/kit/config"
export XDG_DATA_HOME="$environment/kit/data"

if [[ ${1:-} == --check ]]; then
    shift
    exec "$python" -u "$root/scripts/isaacsim_check.py" "$@"
fi
if [[ ${1:-} == --franka-demo ]]; then
    shift
    exec "$python" -u "$root/scripts/isaacsim_franka.py" "$@"
fi
if [[ ${1:-} == --gelsight-demo ]]; then
    shift
    exec "$python" -u "$root/scripts/isaacsim_gelsight.py" "$@"
fi
if [[ ${1:-} == --dual-tactile-demo ]]; then
    shift
    exec "$python" -u "$root/scripts/isaacsim_dual_tactile.py" "$@"
fi
if [[ ${1:-} == --car-demo ]]; then
    shift
    exec "$python" -u "$root/scripts/isaacsim_franka_car.py" "$@"
fi
if [[ ${1:-} == --anygrasp-demo ]]; then
    shift
    exec "$python" -u "$root/scripts/isaacsim_anygrasp_fish.py" "$@"
fi

if [[ ${1:-} == --tracking-demo ]]; then
    shift
    exec "$python" -u "$root/scripts/isaacsim_tracking.py" "$@"
fi

ros_libraries="$environment/lib/python3.11/site-packages/isaacsim/exts/isaacsim.ros2.bridge/humble/lib"
if [[ -z ${ROS_DISTRO:-} && -d "$ros_libraries" ]]; then
    export ROS_DISTRO=humble
    export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
    export LD_LIBRARY_PATH="$ros_libraries${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

exec "$environment/bin/isaacsim" "$@" --/app/extensions/registryEnabled=false
