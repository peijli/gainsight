#!/bin/bash

# Copyright 2025 Peijing Li and Stanford University
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# This script runs the trace file on the simulator
source $ACCELSIM_ROOT/setup_environment.sh;
stdbuf -oL -eL $CMD_STR

# Deprecated
# Input and output redirection now handled by the python script

# if [ -n "$VERBOSE" ]; then
#     stdbuf -oL -eL $CMD_STR | \
#     tee >(grep -E "L1|L2|Processing kernel|kernel name|kernel id|kernel command" > $LOG_FILE_PATH/$LOG_FILE_NAME.sim_cache.log) | \
#     tee >(grep -E "GPGPU-Sim:|gpgpu_simulation_time =|gpgpu_simulation_rate =|gpgpu_silicon_slowdown =|CPU Runtime:|GPU Runtime:" > $LOG_FILE_PATH/$LOG_FILE_NAME.sim.log) | \
#     tee $LOG_FILE_PATH/$LOG_FILE_NAME.sim_verbose.log
# else
#     stdbuf -oL -eL $CMD_STR | \
#     tee >(grep -E "L1|L2|Processing kernel|kernel name|kernel id|kernel command" > $LOG_FILE_PATH/$LOG_FILE_NAME.sim_cache.log) | \
#     tee >(grep -E "GPGPU-Sim:|gpgpu_simulation_time =|gpgpu_simulation_rate =|gpgpu_silicon_slowdown =|CPU Runtime:|GPU Runtime:|Processing kernel|kernel name|kernel id|kernel command|gpu_sim_cycle|gpu_sim_insn|gpu_ipc|gpu_tot_sim_cycle|gpu_tot_sim_insn|gpu_total_sim_rate|kernel_name" > $LOG_FILE_PATH/$LOG_FILE_NAME.sim.log)
# fi
