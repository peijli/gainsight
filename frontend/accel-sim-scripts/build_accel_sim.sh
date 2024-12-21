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

# Setup Accel Sim environment in release mode
source $PROJECT_ROOT/backend/accel-sim/gpu-simulator/setup_environment.sh

# Compile tracer
# if the nvbit release is not present, download it
if [ ! -d "$PROJECT_ROOT/lib/nvbit_release" ]; then
    wget https://github.com/NVlabs/NVBit/releases/download/1.7/nvbit-Linux-x86_64-1.7-1.tar.bz2 -P $PROJECT_ROOT/lib/
    mkdir -p $PROJECT_ROOT/lib/nvbit_release
    tar -xf $PROJECT_ROOT/lib/nvbit-Linux-x86_64-1.7-1.tar.bz2 -C $PROJECT_ROOT/lib/
    rm $PROJECT_ROOT/lib/nvbit-Linux-x86_64-1.7-1.tar.bz2
    ln -sfn $PROJECT_ROOT/lib/nvbit_release $TRACER_PATH/nvbit_release
fi
make -C $TRACER_PATH -j

# Make accel-sim
make -C $ACCELSIM_ROOT -j
