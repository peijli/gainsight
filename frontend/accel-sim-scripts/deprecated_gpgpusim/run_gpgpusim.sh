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

# Try not to run GPGPU-Sim directly at this moment,
# since the copying of configuration files and resolving working directory
# differences can be tricky and not worth the effort.

# Run the program provided in command line arguments and redirect the output to a log file
# Usage: ./run.sh <program> <args>
# TODO: program compilation for GPGPU-Sim and AccelSim may work differently

# Run the GPGPU-Sim environment setup script
source $PROJECT_ROOT/backend/accel-sim/gpu-simulator/gpgpu-sim/setup_environment

# Configure dynamic libraries needed for GPGPU-Sim
if [ `uname` = "Darwin" ]; then
	export DYLD_LIBRARY_PATH=`echo $DYLD_LIBRARY_PATH | sed -Ee 's#'$GPGPUSIM_ROOT'\/lib\/[0-9]+\/(debug|release):##'`
	export DYLD_LIBRARY_PATH=$GPGPUSIM_ROOT/lib/$GPGPUSIM_CONFIG:$DYLD_LIBRARY_PATH
else
	export LD_LIBRARY_PATH=`echo $LD_LIBRARY_PATH | sed -re 's#'$GPGPUSIM_ROOT'\/lib\/[0-9]+\/(debug|release):##'`
	export LD_LIBRARY_PATH=$GPGPUSIM_ROOT/lib/$GPGPUSIM_CONFIG:$LD_LIBRARY_PATH
fi

if [ "$#" -lt 1 ]; then
    echo "Usage: ./run.sh <program> <args>"
    exit 1
fi

PROGRAM=$1

if [ ! -f $PROGRAM ]; then
    echo "Program $PROGRAM not found"
    exit 1
fi

BASENAME=$(basename $PROGRAM)
TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")
LOG_FILE_NAME="${BASENAME}_${TIMESTAMP}"
LOG_FILE_PATH="$PROJECT_ROOT/logs/${BASENAME}"
mkdir -p $LOG_FILE_PATH

source $GPGPU_SIM/setup_environment

make clean && make

# Run the program and redirect the output to a log file
stdbuf -oL $PROGRAM $2 $3 $4 $5 2>&1 | \
tee >(grep -E "L1|L2" > ${LOG_FILE_PATH}/${LOG_FILE_NAME}.cache.log) | \
tee >(grep -E "GPGPU-Sim:|gpgpu_simulation_time =|gpgpu_simulation_rate =|CPU Runtime:|GPU Runtime:" > ${LOG_FILE_PATH}/${LOG_FILE_NAME}.log)
stdbuf -oL python3 parse_report.py "${LOG_FILE_PATH}/${LOG_FILE_NAME}.cache.log" | \
# tee -a "${LOG_FILE_PATH}/${LOG_FILE_NAME}.python.log"
