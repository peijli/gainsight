#!/bin/bash

# Copyright 2024 Peijing Li and Stanford University
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Run the program provided in command line arguments and redirect the output to a log file
# Do not use original arguments, since the script is modified to run Accel-Sim
# Instead, specify the architecture as the second argument

if [ "$#" -lt 1 ]; then
    echo "Usage: ./run_traces.sh <program> <architecture>"
    exit 1
fi

PROGRAM=$1

# Read GPU architecture from command line, if not provided, use "SM89_RTX4090"
export SIM_ARCH=${2:-"SM89_RTX4090"}

# store old ld library path
export LD_LIBRARY_PATH=$SYSTEM_LD_LIBRARY_PATH

if [ `uname` = "Darwin" ]; then
    export DYLD_LIBRARY_PATH=`echo $DYLD_LIBRARY_PATH | sed -Ee 's#'$GPGPUSIM_ROOT'\/lib\/[0-9]+\/(debug|release):##'`
    export DYLD_LIBRARY_PATH=$GPGPUSIM_ROOT/lib/$GPGPUSIM_CONFIG:$DYLD_LIBRARY_PATH
else
	export LD_LIBRARY_PATH=`echo $LD_LIBRARY_PATH | sed -re 's#'$GPGPUSIM_ROOT'\/lib\/[0-9]+\/(debug|release):##'`
	export LD_LIBRARY_PATH=$GPGPUSIM_ROOT/lib/$GPGPUSIM_CONFIG:$LD_LIBRARY_PATH
fi

BASENAME=$(basename $PROGRAM)
TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")
LOG_FILE_NAME="${BASENAME}_${TIMESTAMP}"
LOG_FILE_PATH="$PROJECT_ROOT/logs/${BASENAME}"
mkdir -p $LOG_FILE_PATH

# print variables
echo "BASENAME: $BASENAME"
echo "TIMESTAMP: $TIMESTAMP"
echo "LOG_FILE_NAME: $LOG_FILE_NAME"
echo "LOG_FILE_PATH: $LOG_FILE_PATH"

# Run the Accel-Sim process with default configuration
stdbuf -oL $ACCELSIM_ROOT/bin/release/accel-sim.out \
-trace ${LOG_FILE_PATH}/traces/kernelslist.g \
-config $ACCELSIM_ROOT/gpgpu-sim/configs/tested-cfgs/$SIM_ARCH/gpgpusim.config \
-config $ACCELSIM_ROOT/configs/tested-cfgs/$SIM_ARCH/trace.config | \
tee >(grep -E "L1|L2" > ${LOG_FILE_PATH}/${LOG_FILE_NAME}.cache.log) | \
tee >(grep -E "GPGPU-Sim:|gpgpu_simulation_time =|gpgpu_simulation_rate =|gpgpu_silicon_slowdown =|CPU Runtime:|GPU Runtime:" > ${LOG_FILE_PATH}/${LOG_FILE_NAME}.log);

# Parse the cache log
stdbuf -oL python3 $PROJECT_ROOT/frontend/parse_report.py "${LOG_FILE_PATH}/${LOG_FILE_NAME}.cache.log" | \
tee "${LOG_FILE_PATH}/${LOG_FILE_NAME}.python.log"

# Restore the original ld library path
export LD_LIBRARY_PATH=$SYSTEM_LD_LIBRARY_PATH
echo "Accel-Sim run complete"
echo "Please check the logs in $LOG_FILE_PATH"
