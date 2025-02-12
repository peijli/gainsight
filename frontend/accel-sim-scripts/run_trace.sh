#!/bin/bash
# This script runs the trace file on the simulator
source $ACCELSIM_ROOT/setup_environment.sh;
stdbuf -oL -eL $CMD_STR | tee >(grep -E "L1|L2" > $LOG_FILE_PATH/$LOG_FILE_NAME.cache.log) | tee >(grep -E "GPGPU-Sim:|gpgpu_simulation_time =|gpgpu_simulation_rate =|gpgpu_silicon_slowdown =|CPU Runtime:|GPU Runtime:" > $LOG_FILE_PATH/$LOG_FILE_NAME.log);
