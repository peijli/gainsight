#!/bin/bash

# Run the program provided in command line arguments and redirect the output to a log file
# Usage: ./run.sh <program> <args>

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
PWD=$(pwd)
mkdir -p $LOG_FILE_PATH

# Run the Accel-Sim process with default configuration
stdbuf -oL $ACCELSIM_ROOT/bin/release/accel-sim.out \
-trace ${LOG_FILE_PATH}/traces/kernelslist.g \
-config $ACCELSIM_ROOT/gpgpu-sim/configs/tested-cfgs/$SIM_ARCH/gpgpusim.config \
-config $ACCELSIM_ROOT/configs/tested-cfgs/$SIM_ARCH/trace.config | \
tee >(grep -E "L1|L2" > ${LOG_FILE_PATH}/${LOG_FILE_NAME}.cache.log) | \
tee >(grep -E "GPGPU-Sim:|gpgpu_simulation_time =|gpgpu_simulation_rate =|gpgpu_silicon_slowdown =|CPU Runtime:|GPU Runtime:" > ${LOG_FILE_PATH}/${LOG_FILE_NAME}.log);

# Parse the cache log
stdbuf -oL python3 parse_report.py "${LOG_FILE_PATH}/${LOG_FILE_NAME}.cache.log" | \
tee "${LOG_FILE_PATH}/${LOG_FILE_NAME}.python.log"
