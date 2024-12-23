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
# Usage: ./run.sh <program> <args>

if [ "$#" -lt 1 ]; then
    echo "Usage: ./generate_traces.sh <program> <args>"
    exit 1
fi

PROGRAM=$1

if [ ! -f $PROGRAM ]; then
    echo "Program $PROGRAM not found"
    exit 1
fi

shift
ARGS=$@

BASENAME=$(basename $PROGRAM)
LOG_FILE_PATH="$PROJECT_ROOT/logs/${BASENAME}"
PWD=$(pwd)
mkdir -p $LOG_FILE_PATH

# remove the old traces
rm -rf $LOG_FILE_PATH/traces
mkdir -p $LOG_FILE_PATH/traces

TRACER=$ACCELSIM_ROOT/../util/tracer_nvbit/tracer_tool
env -C $LOG_FILE_PATH LD_PRELOAD=$TRACER/tracer_tool.so $PWD/$PROGRAM $ARGS

# Process the traces
$TRACER/traces-processing/post-traces-processing $LOG_FILE_PATH/traces/kernelslist

# Delete the .trace files to save space
rm -rf $LOG_FILE_PATH/traces/*.trace
echo "Traces processed and saved in $LOG_FILE_PATH/traces"
