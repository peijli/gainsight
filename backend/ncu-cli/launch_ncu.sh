#!/usr/bin/env sh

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

# Script to launch Nvidia Nsight Compute CLI on a specified program

PROGRAM=$1
shift
ARGS=$@

# Echo the program and arguments
echo "Running program: $PROGRAM with arguments: $ARGS"

if [ ! -f $PROGRAM ]; then
    echo "Program $PROGRAM not found"
    exit 1
fi

NCU=$CUDA_INSTALL_PATH/bin/ncu

BASENAME=$(basename $PROGRAM)
TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")
LOG_FILE_NAME="${BASENAME}_${TIMESTAMP}"
LOG_FILE_PATH="$PROJECT_ROOT/logs/${BASENAME}"
mkdir -p $LOG_FILE_PATH
NCU_OUTPUT_FILE="${LOG_FILE_PATH}/${LOG_FILE_NAME}.ncu-rep"

# NCU_ARGS="--force-overwrite --section ComputeWorkloadAnalysis --section InstructionStats --section MemoryWorkloadAnalysis --section MemoryWorkloadAnalysis_Chart --section MemoryWorkloadAnalysis_Tables --section PmSampling --section PmSampling_WarpStates --section SourceCounters --section SpeedOfLight --section SpeedOfLight_RooflineChart --section WorkloadDistribution --rule FPInstructions --rule HighPipeUtilization --rule LaunchConfiguration --rule Memory --rule MemoryApertureUsage --rule MemoryCacheAccessPattern --rule MemoryL2Compression --rule PCSamplingData --rule PMSamplingData --rule SOLFPRoofline --rule SharedMemoryConflicts --rule SlowPipeLimiter --rule UncoalescedGlobalAccess --rule UncoalescedSharedAccess --rule WorkloadImbalance"

# TODO: Rewrite this as custom metric section configuration
NCU_METRICS="sm__cycles_elapsed,l1tex__cycles_active,l1tex__t_sectors,l1tex__t_sectors_lookup_hit,l1tex__t_sectors_lookup_miss,l1tex__t_sectors_pipe_lsu_mem_local_op_st,l1tex__t_sectors_pipe_lsu_mem_local_op_st_lookup_hit,l1tex__t_sectors_pipe_lsu_mem_local_op_st_lookup_miss,l1tex__t_sectors_pipe_lsu_mem_global_op_st,l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_hit,l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_miss,l1tex__t_bytes,l1tex__t_bytes_pipe_lsu_mem_local_op_st,l1tex__t_bytes_pipe_lsu_mem_local_op_st_lookup_hit,l1tex__t_bytes_pipe_lsu_mem_local_op_st_lookup_miss,l1tex__t_bytes_pipe_lsu_mem_global_op_st,l1tex__t_bytes_pipe_lsu_mem_global_op_st_lookup_hit,l1tex__t_bytes_pipe_lsu_mem_global_op_st_lookup_miss,lts__t_bytes,lts__cycles_active,lts__t_sectors,lts__t_sectors_lookup_hit,lts__t_sectors_lookup_miss,lts__t_sectors_op_read,lts__t_sectors_op_read_lookup_hit,lts__t_sectors_op_read_lookup_miss,lts__t_sectors_op_write,lts__t_sectors_op_write_lookup_hit,lts__t_sectors_op_write_lookup_miss"

EXPORT_ARGS="--csv --log-file ${LOG_FILE_PATH}/${LOG_FILE_NAME}.csv"

# EXPORT_ARGS="--export ${LOG_FILE_PATH}/${LOG_FILE_NAME}.ncu-rep"
# EXPORT_ARGS=""

$NCU --config-file off $EXPORT_ARGS --force-overwrite --metrics $NCU_METRICS $PROGRAM $ARGS
echo "Check ${LOG_FILE_PATH}/${LOG_FILE_NAME}.csv for the Nsight Compute report"
