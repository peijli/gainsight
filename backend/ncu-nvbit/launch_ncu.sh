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

# if [ ! -f $PROGRAM ]; then
#     echo "Program $PROGRAM not found"
#     exit 1
# fi

NCU=$CUDA_INSTALL_PATH/bin/ncu

BASENAME=$(basename $PROGRAM)
TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")
LOG_FILE_NAME="${BASENAME}_${TIMESTAMP}"
LOG_FILE_PATH="$PROJECT_ROOT/logs/${BASENAME}"
mkdir -p $LOG_FILE_PATH
NCU_OUTPUT_FILE="${LOG_FILE_PATH}/${LOG_FILE_NAME}.ncu-rep"
NCU_LOG_FILE="${LOG_FILE_PATH}/${LOG_FILE_NAME}.log"

NCU_ARGS="--config-file off  --force-overwrite --clock-control none --graph-profiling graph --rename-kernels off"

# TODO: Rewrite this as custom metric section configuration
NCU_METRICS="sm__cycles_elapsed,l1tex__cycles_active,l1tex__t_sectors_lookup_hit,l1tex__t_sectors_lookup_miss,l1tex__t_sectors_pipe_lsu_mem_local_op_st,l1tex__t_sectors_pipe_lsu_mem_local_op_st_lookup_hit,l1tex__t_sectors_pipe_lsu_mem_global_op_st,l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_hit,l1tex__t_requests_pipe_lsu_mem_global_op_ld,l1tex__t_requests_pipe_lsu_mem_global_op_st,l1tex__t_requests_pipe_lsu_mem_local_op_ld,l1tex__t_requests_pipe_lsu_mem_local_op_st,l1tex__m_xbar2l1tex_read_sectors,l1tex__m_l1tex2xbar_write_sectors,l1tex__m_xbar2l1tex_read_sectors_mem_lg_op_ld,l1tex__m_l1tex2xbar_write_sectors_mem_lg_op_st,lts__cycles_active,lts__t_sectors_lookup_hit,lts__t_sectors_lookup_miss,lts__t_sectors_op_write,lts__t_requests_op_write,lts__t_requests_op_read,lts__t_sectors_op_write_lookup_hit,lts__t_sectors_aperture_device_lookup_miss,lts__t_sectors_aperture_peer_lookup_miss,lts__t_sectors_aperture_sysmem_lookup_miss,lts__t_sector_hit_rate,lts__t_sector_op_write_hit_rate"

# EXPORT_ARGS="--verbose --csv --log-file ${LOG_FILE_PATH}/${LOG_FILE_NAME}.csv --print-summary per-kernel --print-metric-instances details --print-details all --rename-kernels-export true --rename-kernels-path ${LOG_FILE_PATH}/${LOG_FILE_NAME}.kernels --print-kernel-base mangled"
EXPORT_ARGS="--rename-kernels-export yes --rename-kernels-path ${LOG_FILE_PATH}/${LOG_FILE_NAME}.kernels --export $NCU_OUTPUT_FILE"

stdbuf -oL -eL $NCU $NCU_ARGS --metrics $NCU_METRICS $EXPORT_ARGS $PROGRAM $ARGS 2>&1 | tee $NCU_LOG_FILE
echo "Check $NCU_OUTPUT_FILE for the Nsight Compute report"

# Run NVBit
echo "Running NVBit"
NVBIT_LIB=$PROJECT_ROOT/backend/ncu-nvbit/ncu-nvbit.so
# compile nvbit if not already compiled
if [ ! -f $NVBIT_LIB ]; then
    echo "Compiling NVBit"
    make -C $PROJECT_ROOT/backend/ncu-nvbit
fi
NOBANNER=1 MANGLED_NAMES=1 CUDA_INJECTION64_PATH=$NVBIT_LIB $PROGRAM $ARGS 2>&1 > ${LOG_FILE_PATH}/${LOG_FILE_NAME}.nvbit
echo "Check ${LOG_FILE_PATH}/${LOG_FILE_NAME}.nvbit for the NVBit output"
