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
LOG_FILE_PATH="/home/peli/gpgpu-sim/logs/${BASENAME}"
PWD=$(pwd)
mkdir -p $LOG_FILE_PATH

# remove the old traces
rm -rf $LOG_FILE_PATH/traces
mkdir -p $LOG_FILE_PATH/traces

TRACER=$HOME/gpgpu-sim/accel-sim-framework/util/tracer_nvbit/tracer_tool
env -C $LOG_FILE_PATH LD_PRELOAD=$TRACER/tracer_tool.so $PWD/$PROGRAM $2 $3 $4 $5

# Process the traces
$TRACER/traces-processing/post-traces-processing $LOG_FILE_PATH/traces/kernelslist

# Delete the .trace files to save space
rm -rf $LOG_FILE_PATH/traces/*.trace

# Run the Accel-Sim process with default configuration
# stdbuf -oL $HOME/gpgpu-sim/accel-sim-framework/gpu-simulator/bin/release/accel-sim.out \
# -trace ${LOG_FILE_PATH}/traces/kernelslist.g \
# -config $HOME/gpgpu-sim/accel-sim-framework/gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM89_RTX4090/gpgpusim.config \
# -config $HOME/gpgpu-sim/accel-sim-framework/gpu-simulator/configs/tested-cfgs/SM89_RTX4090/trace.config | \
# tee >(grep -E "L1|L2" > ${LOG_FILE_PATH}/${LOG_FILE_NAME}.cache.log) | \
# tee >(grep -E "GPGPU-Sim:|gpgpu_simulation_time =|gpgpu_simulation_rate =|gpgpu_silicon_slowdown =|CPU Runtime:|GPU Runtime:" > ${LOG_FILE_PATH}/${LOG_FILE_NAME}.log);

# # Parse the cache log
# stdbuf -oL python3 parse_report.py "${LOG_FILE_PATH}/${LOG_FILE_NAME}.cache.log" | \
# tee "${LOG_FILE_PATH}/${LOG_FILE_NAME}.python.log"

