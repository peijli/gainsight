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
mkdir -p $LOG_FILE_PATH

source $HOME/gpgpu-sim/accel-sim-framework/gpu-simulator/gpgpu-sim/setup_environment

make clean && make

# Run the program and redirect the output to a log file
stdbuf -oL $PROGRAM $2 $3 $4 $5 2>&1 | \
tee >(grep -E "L1|L2" > ${LOG_FILE_PATH}/${LOG_FILE_NAME}.cache.log) | \
tee >(grep -E "GPGPU-Sim:|gpgpu_simulation_time =|gpgpu_simulation_rate =|CPU Runtime:|GPU Runtime:" > ${LOG_FILE_PATH}/${LOG_FILE_NAME}.log)
stdbuf -oL python3 parse_report.py "${LOG_FILE_PATH}/${LOG_FILE_NAME}.cache.log" | \
# tee -a "${LOG_FILE_PATH}/${LOG_FILE_NAME}.python.log"
