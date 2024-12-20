#!/bin/bash

# Read working directory from command line
WD=$1

# Copy run.sh and parse_report.py to the working directory
cp ~/gpgpu-sim/run_gpgpusim.sh $WD
cp ~/gpgpu-sim/run_accel_sim.sh $WD
cp ~/gpgpu-sim/run_trace.sh $WD
cp ~/gpgpu-sim/parse_report.py $WD

# Read GPU architecture from command line, if not provided, use "SM89_RTX4090"
ARCH=${2:-"SM89_RTX4090"}
CONFIG_PATH="/home/peli/gpgpu-sim/accel-sim-framework/gpu-simulator/gpgpu-sim/configs/tested-cfgs/${ARCH}"

# Copy the configuration files to the working directory
cp $CONFIG_PATH/* $WD

# Print some information
echo "Copied required files to the working directory: $WD"
echo "You can now build and run the program using the following command:"
echo "cd $WD && ./run.sh <program> <args>"
echo 'The output will be saved in /home/peli/gpgpu-sim/logs/<program>'
echo "Please check the gpgpusim.config file in the working directory to configure the simulator"
