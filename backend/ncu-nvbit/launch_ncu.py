#! /usr/bin/env python3
"""
 Copyright 2025 Peijing Li and Stanford University

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

      https://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
"""

"""
This script profiles a specified program using NVIDIA Nsight Compute CLI or NVBit.

It allows the user to run Nsight Compute or NVBit on a given program with specified arguments,
and generates log files containing the profiling results.

Usage:
    python launch_ncu.py [--ncu] [--nvbit] <program> <args>

Arguments:
    --ncu: Run Nsight Compute (default: True)
    --nvbit: Run NVBit (default: False)
    <program>: The program to profile
    <args>: Arguments to pass to the program

Example:
    python launch_ncu.py --ncu my_program --arg1 --arg2
"""

import argparse
import os
import sys
import subprocess
from datetime import datetime

# Arguments for Nsight Compute CLI
ncu_args = [
    '--config-file', 'off',
    '--force-overwrite',
    '--clock-control', 'none',
    '--graph-profiling', 'graph',
    '--rename-kernels', 'off'
]

# Metrics to collect for memory profiling
memory_metrics = [
    "sm__cycles_elapsed",
    "l1tex__cycles_active",
    "l1tex__t_sectors_lookup_hit",
    "l1tex__t_sectors_lookup_miss",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st_lookup_hit",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_st",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_st_lookup_hit",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld",
    "l1tex__t_requests_pipe_lsu_mem_global_op_st",
    "l1tex__t_requests_pipe_lsu_mem_local_op_ld",
    "l1tex__t_requests_pipe_lsu_mem_local_op_st",
    "l1tex__m_xbar2l1tex_read_sectors",
    "l1tex__m_l1tex2xbar_write_sectors",
    "l1tex__m_xbar2l1tex_read_sectors_mem_lg_op_ld",
    "l1tex__m_l1tex2xbar_write_sectors_mem_lg_op_st",
    "lts__cycles_active",
    "lts__t_sectors_lookup_hit",
    "lts__t_sectors_lookup_miss",
    "lts__t_sectors_op_write",
    "lts__t_requests_op_write",
    "lts__t_requests_op_read",
    "lts__t_sectors_op_write_lookup_hit",
    "lts__t_sectors_aperture_device_lookup_miss",
    "lts__t_sectors_aperture_peer_lookup_miss",
    "lts__t_sectors_aperture_sysmem_lookup_miss",
    "lts__t_sector_hit_rate",
    "lts__t_sector_op_write_hit_rate"
]

# Metrics adopted from the Principal Kernel Analysis paper
pka_metrics = [
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",  # Coalesced global loads
    "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",  # Coalesced global stores
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",  # Coalesced local loads
    "smsp__inst_executed_op_global_ld.sum",  # Thread global loads
    "smsp__inst_executed_op_global_st.sum",  # Thread global stores
    "smsp__inst_executed_op_local_ld.sum",  # Thread local loads
    "smsp__inst_executed_op_shared_ld.sum",  # Thread shared loads
    "smsp__inst_executed_op_shared_st.sum",  # Thread shared stores
    "smsp__sass_inst_executed_op_global_atom.sum",  # Thread global atomics
    "smsp__inst_executed.sum",  # number of Instructions
    "smsp__thread_inst_executed_per_inst_executed.ratio",  # Divergence efficiency
    "launch_grid_size"  # number of thread blocks
]

# Metrics to collect: merge unique items in memory_metrics and pka_metrics
# and convert the list to a comma-separated string
ncu_metrics = ','.join(list(set(memory_metrics + pka_metrics)))


def parse_args():
    """
    Parse command-line arguments for the Nsight Compute profiling script.
    The expected argument format is:
    ```
    python launch_ncu.py [--ncu] [--nvbit] [--dry-run] <program> <args>
    ```
    where <program> is the program to profile and <args> are the arguments to the program.
    
    Returns:
        argparse.Namespace: Parsed command-line arguments with 'program' and 'args' attributes.

    Raises:
        FileNotFoundError: If the specified program does not exist.
    """
    parser = argparse.ArgumentParser(description='Profile program with NVIDIA Nsight Compute CLI')
    parser.add_argument('program', type=str, help='Program to profile')
    parser.add_argument('args', nargs=argparse.REMAINDER, help='Arguments to the program')
    parser.add_argument('--ncu', action='store_true', help='Run Nsight Compute', default=False)
    parser.add_argument('--nvbit', action='store_true', help='Run NVBit', default=False)
    parser.add_argument('--dry-run', action='store_true', help='Print the command without running it')
    args = parser.parse_args()
    # Check if the program exists
    if not os.path.isfile(args.program):
        raise FileNotFoundError(f"Error: {args.program} does not exist")
    # Return usage information if neither Nsight Compute nor NVBit is specified
    if not args.ncu and not args.nvbit:
        parser.print_help()
        sys.exit(1)
    return args


def get_output_names(program):
    """
    Generate output file names and create a directory for logs.
    The output directory is created in the 'logs' directory of the project root,
    with the format 'logs/<program_name>/<log_file_name>'.
    The log file name is generated with the format '<program_name>_<timestamp>',
    where the timestamp is formatted as 'YYYY-MM-DD_HH-MM-SS'.

    Args:
        program (str): The program for which to generate log file names.

    Returns:
        tuple: A tuple containing the log file name and log file path.
    """
    basename = os.path.basename(program)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file_name = f"{basename}_{timestamp}"
    # Create a directory to store the logs
    log_file_path = os.path.join(os.getenv('PROJECT_ROOT', '.'), 'logs', basename)
    os.makedirs(log_file_path, exist_ok=True)
    log_config = (log_file_name, log_file_path)
    return log_config


def run_nvbit(program, args, log_config, dry_run=True):
    """
    Run NVBit on the specified program with the given arguments.

    Args:
        program (str): The program to run.
        args (list): The arguments to pass to the program.
        log_config (tuple): A tuple containing the log file name and log file path.
    """
    # Run NVBit
    nvbit_lib = os.path.join(os.getenv('PROJECT_ROOT', '.'), 'backend', 'ncu-nvbit', 'ncu-nvbit.so')
    if not os.path.isfile(nvbit_lib):
        print("Compiling NVBit")
        subprocess.run(['make', '-C', os.path.join(os.getenv('PROJECT_ROOT', '.'), 'backend', 'ncu-nvbit')])
        
    # Create a unique log file name
    log_file_name, log_file_path = log_config
    nvbit_output_file = os.path.join(log_file_path, f"{log_file_name}.nvbit")    

    nvbit_env = {}
    nvbit_env['NOBANNER'] = '1'
    nvbit_env['MANGLED_NAMES'] = '1'
    nvbit_env['CUDA_INJECTION64_PATH'] = nvbit_lib
    
    # print the command with environment variables
    nvbit_env_str = ' '.join([f'{k}={v}' for k, v in nvbit_env.items()])
    print(f"Running NVBit with the following command: {nvbit_env_str} {program} {' '.join(args)}")
    
    if not dry_run:
        with open(nvbit_output_file, 'w') as log_file:
            subprocess.run([program] + args, stdout=log_file, stderr=subprocess.STDOUT, env=nvbit_env)
        print(f"Check {nvbit_output_file} for the NVBit output")
    
    
def run_ncu(program, args, log_config, dry_run=True):
    """
    Run Nsight Compute on the specified program with the given arguments.
    TODO: Add support for custom Nsight Compute metrics.

    Args:
        program (str): The program to run.
        args (list): The arguments to pass to the program.
        log_config (tuple): A tuple containing the log file name and log file path.

    Raises:
        FileNotFoundError: If the Nsight Compute CLI is not found.
        subprocess.CalledProcessError: If the Nsight Compute execution fails.
    """
    # Get the path to the Nsight Compute CLI
    ncu = os.path.join(os.getenv('CUDA_INSTALL_PATH', '/usr/local/cuda'), 'bin', 'ncu')
    if not os.path.isfile(ncu):
        raise FileNotFoundError("Error: Nsight Compute CLI not found at {ncu}")
    log_file_name, log_file_path = log_config
    # Configure the Nsight Compute output file
    ncu_output_file = os.path.join(log_file_path, f"{log_file_name}.ncu-rep")
    ncu_log_file = os.path.join(log_file_path, f"{log_file_name}.log")
    
    # Arguments for Nsight Compute export
    export_args = [
        '--rename-kernels-export', 'yes',
        '--rename-kernels-path', os.path.join(log_file_path, f"{log_file_name}.kernels"),
        '--export', ncu_output_file
    ]
    
    # Construct the Nsight Compute command
    cmd = [ncu] + ncu_args + ['--metrics', ncu_metrics] + export_args + [program] + args
    print(f"Running Nsight Compute with the following command: {' '.join(cmd)}")
    
    if not dry_run:
        with open(ncu_log_file, 'w') as log_file:
            subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT)
        print(f"Check {ncu_output_file} for the Nsight Compute report")
  

if __name__ == "__main__":
    # Parse the command line arguments
    cmd_args = parse_args()
    program = cmd_args.program
    output_program_name = program  # This might be different for Python programs
    args = cmd_args.args
    # If the program is python3, we need to use sys.executable
    if program == "python3":
        program = sys.executable
    # If the program is a .py file, we need to use sys.executable
    if program.endswith(".py"):
        output_program_name = os.path.basename(program)
        args = [program] + args
        program = sys.executable
        
    # Print the arguments
    print("*" * 27 + " Profiling Configuration " + "*" * 27)
    print(f"Running program: {program} with arguments: {' '.join(args)}")
    print(f"Running Nsight Compute: {cmd_args.ncu}")
    print(f"Running NVBit: {cmd_args.nvbit}")
    print(f"Dry run: {cmd_args.dry_run}")
    print("*" * 80 + "\n")
    
    # Get the output file names
    log_config = get_output_names(output_program_name)
    
    # Run Nsight Compute
    if cmd_args.ncu:
        run_ncu(program, args, log_config, cmd_args.dry_run)
    # Run NVBit
    if cmd_args.nvbit:
        run_nvbit(program, args, log_config, cmd_args.dry_run)
    