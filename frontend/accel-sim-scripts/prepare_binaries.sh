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

# This script might only be helpful for run_gpgpusim.sh

# Read working directory from command line
WD=$1

# Copy run.sh and parse_report.py to the working directory
cp $PROJECT_ROOT/frontend/accel-sim-scripts/run_accel_sim.sh $WD
cp $PROJECT_ROOT/frontend/accel-sim-scripts/run_trace.sh $WD
cp $PROJECT_ROOT/frontend/parse_report.py $WD

# Read GPU architecture from command line, if not provided, use "SM89_RTX4090"
export SIM_ARCH=${2:-"SM89_RTX4090"}
CONFIG_PATH="${ACCELSIM_ROOT}/gpgpu-sim/configs/tested-cfgs/${SIM_ARCH}"
# CONFIG_PATH="/home/peli/gpgpu-sim/accel-sim-framework/gpu-simulator/gpgpu-sim/configs/tested-cfgs/${ARCH}"

# Copy the configuration files to the working directory
cp $CONFIG_PATH/* $WD

# Print some information
# TODO: modify this and restructure the execution method
echo "Copied required files to the working directory: $WD"
echo "You can now build and run the program using the following command:"
echo "cd $WD && ./run.sh <program> <args>"
echo 'The output will be saved in the logs directory in the working directory'
echo "Please check the gpgpusim.config file in the working directory to configure the simulator"
