#!/usr/bin/env bash
# Shared by source-able activation and command launchers.
SRU_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
SRU_CONDA_ROOT="${SRU_CONDA_ROOT:-$HOME/miniconda3}"

_sru_without_ros_paths() {
    local entry result=""
    local -a entries=()
    IFS=: read -r -a entries <<< "$1"
    for entry in "${entries[@]}"; do
        case "$entry" in /opt/ros|/opt/ros/*|'') continue ;; esac
        result="${result:+$result:}$entry"
    done
    printf '%s' "$result"
}

_sru_clean_parent_environment() {
    local name
    # ROS Jazzy in the login shell supplies Python 3.12 packages and native libs.
    # Neither belongs in the Python 3.11 simulator or Python 3.8 offline adapter.
    while IFS= read -r name; do
        case "$name" in
            ROS_*|AMENT_*|COLCON_*|RMW_*|RCUTILS_*|CYCLONEDDS_URI|FASTRTPS_DEFAULT_PROFILES_FILE|FASTDDS_DEFAULT_PROFILES_FILE)
                unset "$name" ;;
        esac
    done < <(compgen -e)
    unset PYTHONPATH PYTHONHOME PYTHONUSERBASE LD_PRELOAD LD_LIBRARY_PATH
    export PYTHONNOUSERSITE=1
    export PATH="$(_sru_without_ros_paths "$PATH")"
    if [[ -v CMAKE_PREFIX_PATH ]]; then
        export CMAKE_PREFIX_PATH="$(_sru_without_ros_paths "$CMAKE_PREFIX_PATH")"
    fi
    if [[ -v PKG_CONFIG_PATH ]]; then
        export PKG_CONFIG_PATH="$(_sru_without_ros_paths "$PKG_CONFIG_PATH")"
    fi
    # DISPLAY, XAUTHORITY, CUDA settings, and proxy settings are preserved.
}

_sru_activate_environment() {
    local env_name="$1"
    local env_python="$SRU_CONDA_ROOT/envs/$env_name/bin/python"
    if [[ ! -x "$env_python" ]]; then
        printf '找不到环境 Python：%s\n' "$env_python" >&2
        return 1
    fi
    _sru_clean_parent_environment
    source "$SRU_CONDA_ROOT/etc/profile.d/conda.sh" || return
    conda activate "$SRU_CONDA_ROOT/envs/$env_name" || return
    # Recheck after activation; do not inherit ROS native libraries or Python.
    _sru_clean_parent_environment
    export PYTHONPATH="$SRU_ROOT:$SRU_ROOT/external/sru-navigation-learning"
    cd -- "$SRU_ROOT" || return
}
