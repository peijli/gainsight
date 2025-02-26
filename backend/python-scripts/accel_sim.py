#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright 2025 Peijing Li and Stanford University
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Simulation-based, cache line-level analysis of GPU programs using Accel-Sim.

This script runs the Accel-Sim simulator on a given program with the specified arguments,
by first generating SASS traces using the NVBit tracer and then running the simulator
on the generated traces. The script also provides an option to run the program with kernel
sampling using principal kernel selection (PKS) to reduce the number of kernels in the traces.

Usage:
    python3 accel_sim.py <program> <args>
    python3 accel_sim.py [--sample] [--arch <arch>] [--delete] [--verbose] [--histogram] <program> <args>

Pre-requisites:
    - The program must exist and be executable.
    - The program must be run within its desired working directory.
    - The Accel-Sim tools must be compiled and available in the environment.
    - The PROJECT_ROOT and CUDA_INSTALL_PATH environment variables must be set to the project root directory and the CUDA installation path, respectively.

Arguments:
    program (str): The program to profile.
    args (List[str]): The arguments to pass to the program.
    --sample (bool): Run the program with kernel sampling using PKS.
    --arch (str): The architecture to simulate (default: "SM89_RTX4090").
    --delete (bool): Delete the traces directory
    --verbose (bool): Store verbose output from Accel-Sim.
    --histogram (bool): Plot histograms of the simulation results.

Output:
    The log files are saved under $PROJECT_ROOT/logs/<program_name> and contains the following files:
    - traces: The directory containing the generated SASS traces.
    - traces/kernelslist.g: The file containing the list of kernels in the traces; if kernel sampling is used, this file will be updated with the selected kernels.
    - <program_name>_<timestamp>.sim_cache.log: The cache log file containing detailed memory access information.
    - <program_name>_<timestamp>.sim.log: The main log file containing the output from the simulator with key simulation runtime information.
    - <program_name>_<timestamp>.sim.csv: The CSV file containing the kernel-level simulation statistics in tabular format.
    - <program_name>_<timestamp>.sim_l1.csv: The L1 cache lifetime statistics in tabular format.
    - <program_name>_<timestamp>.sim_l2.csv: The L2 cache lifetime statistics in tabular format.
    - <program_name>_<timestamp>.sim_l1.png: The L1 cache lifetime histogram.
    - <program_name>_<timestamp>.sim_l2.png: The L2 cache lifetime histogram.

"""
import os
import sys
import re
import argparse
from datetime import datetime
import subprocess

# Local imports
from simulation_parser import run_parser
from nsight_nvbit import NsightNVBitRunner
from pks import PrincipalKernelSelector


def parse_args():
    # echo "Usage: ./generate_traces.sh [--sample] <program> <args>"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sample",
        help="Run the program with kernel sampling",
        action="store_true",
        default=False
    )
    parser.add_argument(
        "--arch",
        help="The architecture to simulate",
        type=str,
        default="SM89_RTX4090"
    )
    parser.add_argument(
        "--delete",
        help="Delete the traces directory before running the tracer",
        action="store_true",
        default=False
    )
    parser.add_argument(
        "--verbose",
        help="Store verbose output from Accel-Sim",
        action="store_true",
        default=False
    )
    parser.add_argument(
        "--histogram",
        help="Plot histograms of the simulation results",
        action="store_true",
        default=False
    )
    parser.add_argument("program", help="The program to profile", type=str)
    parser.add_argument(
        "args",
        help="Arguments to pass to the program",
        type=str,
        nargs=argparse.REMAINDER
    )
    args = parser.parse_args()
    return args


def get_output_names(program):
    """Generate output file names and create a directory for logs.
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
    log_file_path = os.path.join(
        os.getenv('PROJECT_ROOT', '.'), 'logs', basename)
    os.makedirs(log_file_path, exist_ok=True)
    return (log_file_name, log_file_path)


def run_tracer(program, args, log_config, delete=True):
    """Run the NVBit tracer on the program to generate SASS traces.

    Args:
        program (str): The program to profile.
        args (List[str]): The arguments to pass to the program.
        log_config (tuple): A tuple containing the log file name and log file path.

    Returns:
        str: The path to the directory containing the generated traces.
    """
    trace_path = os.path.join(log_config[1], 'traces')
    project_root = os.getenv('PROJECT_ROOT', '/gainsight')
    tracer_tool_path = os.getenv('TRACER_TOOLS', os.path.join(
        project_root, 'backend', 'accel-sim', 'util', 'tracer_nvbit', 'tracer_tool'))

    # Clear the traces directory
    if os.path.exists(trace_path):
        if delete:
            for root, dirs, files in os.walk(trace_path, topdown=False):
                for name in files:
                    os.remove(os.path.join(root, name))
                for name in dirs:
                    os.rmdir(os.path.join(root, name))
        # look for trace_path/kernelslist.g
        elif os.path.exists(os.path.join(trace_path, 'kernelslist.g')):
            print(
                f"Traces from {program} have already been generated and saved to {trace_path}")
            return trace_path

    os.makedirs(trace_path, exist_ok=True)

    # Run the tracer
    env = os.environ.copy()
    env['CUDA_INJECTION64_PATH'] = os.path.join(tracer_tool_path, 'tracer_tool.so')
    subprocess.run([program] + args, cwd=log_config[1], env=env)

    # Process the traces
    subprocess.run([
        os.path.join(tracer_tool_path, 'traces-processing',
                     'post-traces-processing'),
        os.path.join(trace_path, 'kernelslist')
    ])

    # Delete the .trace files to save space
    for trace_file in os.listdir(trace_path):
        if trace_file.endswith('.trace'):
            os.remove(os.path.join(trace_path, trace_file))

    print(
        f"Traces from {program} consisting of {len(os.listdir(trace_path)) - 3} kernel(s) have been saved to {trace_path}")
    return trace_path


def run_accel_sim(program, args, log_config, arch="SM89_RTX4090", verbose=False):
    # Get and set the environment variables
    log_file_name, log_file_path = log_config
    env = os.environ.copy()
    project_root = os.getenv('PROJECT_ROOT', '/gainsight')
    ld_library_path = env.get('LD_LIBRARY_PATH', '')
    accel_sim_root = env.get('ACCELSIM_ROOT', os.path.join(
        project_root, 'backend', 'accel-sim', 'gpu-simulator'))
    gpgpusim_root = env.get(
        'GPGPUSIM_ROOT', os.path.join(accel_sim_root, 'gpgpu-sim'))
    gpgpusim_config = env.get(
        'GPGPUSIM_CONFIG', 'gcc-11.4.0/cuda-11080/release')
    ld_library_path = re.sub(
        rf'{re.escape(gpgpusim_root)}/lib/[0-9]+/(debug|release):', '', ld_library_path)
    ld_library_path = f"{gpgpusim_root}/lib/{gpgpusim_config}:{ld_library_path}"
    env['LD_LIBRARY_PATH'] = ld_library_path

    # Set arguments for the simulator
    accel_sim_exec = os.path.join(
        accel_sim_root, 'bin', 'release', 'accel-sim.out')
    trace_path = os.path.join(log_file_path, 'traces', 'kernelslist.g')
    gpgpusim_config = os.path.join(
        gpgpusim_root, 'configs', 'tested-cfgs', arch, 'gpgpusim.config')
    accel_sim_config = os.path.join(
        accel_sim_root, 'configs', 'tested-cfgs', arch, 'trace.config')
    cmd = [
        accel_sim_exec,
        '-trace', trace_path,
        '-config', gpgpusim_config,
        '-config', accel_sim_config
    ]
    cmd_str = ' '.join(cmd)

    cache_log_path = os.path.join(log_file_path, f"{log_file_name}.sim_cache.log")
    main_log_path = os.path.join(log_file_path, f"{log_file_name}.sim.log")

    env['CMD_STR'] = cmd_str
    env['LOG_FILE_NAME'] = log_file_name
    env['LOG_FILE_PATH'] = log_file_path
    if verbose:
        env['VERBOSE'] = '1'

    # Execute run_accel_sim.sh from current directory
    # exec_script = os.path.join(project_root, 'backend', 'python-scripts', 'run_accel_sim.sh')
    exec_script = os.path.join(os.path.dirname(
        os.path.realpath(__file__)), 'run_accel_sim.sh')
    subprocess.run(exec_script, shell=True, env=env)


def run_sampling(program, args, log_config, delete=False):
    runner = NsightNVBitRunner(program, args, log_config)
    ncu_output_file = runner.run_ncu(dry_run=False)
    pks = PrincipalKernelSelector(ncu_output_file)
    trace_path = os.path.join(log_config[1], 'traces', 'kernelslist.g')
    old_trace_path = os.path.join(log_config[1], 'traces', 'kernelslist.old.g')
    # If old_trace_path exists, then the program has already been run with sampling
    if os.path.exists(old_trace_path) and os.path.exists(trace_path):
        print(
            f"Traces from {program} have already been generated and saved to {trace_path}")
        if delete:
            os.remove(old_trace_path)
        else:
            return trace_path
    # Copy the existing kernelslist.g file to kernelslist.old.g
    if os.path.exists(trace_path):
        os.rename(trace_path, os.path.join(
            log_config[1], 'traces', 'kernelslist.old.g'))
    pks.run_pks(trace_path)
    return trace_path


def run_post_processing(log_config, histogram=False):
    cache_log_path = os.path.join(log_config[1], f"{log_config[0]}.sim_cache.log")
    if histogram:
        # Print to stderr
        print(f"Warning: program may hang for unknown reasons when plotting histograms.", file=sys.stderr)
        print(
            f"Use Ctrl+Z to stop the program and check the histograms in {log_config[1]}.", file=sys.stderr)
    run_parser(log_config[1], log_config[0], histogram)
    return


if __name__ == "__main__":
    cmd_args = parse_args()
    # Print the arguments
    program = os.path.abspath(cmd_args.program)
    output_program_name = os.path.basename(cmd_args.program)
    args = cmd_args.args
    # If the program is python3, we need to use sys.executable
    if cmd_args.program in ["python3", "python", "torchrun"]:
        program = sys.executable
        output_program_name = os.path.basename(args[0]).replace(".py", "")
    # If the program is a .py file, we need to use sys.executable
    if cmd_args.program.endswith(".py"):
        output_program_name = os.path.basename(program).replace(".py", "")
        args = [program] + args
        program = sys.executable

    log_config = get_output_names(output_program_name)

    # Print the arguments
    print("*" * 27 + " Profiling Configuration " + "*" * 27)
    print(f"Running program: {program} with arguments: {' '.join(args)}")
    print(f"Output program name: {output_program_name}")
    print(f"Sample: {cmd_args.sample}")
    print(f"Log file name: {log_config[0]}")
    print(f"Log file path: {log_config[1]}")
    print("*" * 80 + "\n")
    print(f"NOTE: Run source f{os.path.join(os.getenv('ACCELSIM_ROOT', '/gainsight/backend/accel-sim/gpu-simulator'), 'setup_environment.sh')} before running the simulator")
    print("*" * 80 + "\n")

    run_tracer(program, args, log_config, cmd_args.delete)

    if cmd_args.sample:
        run_sampling(program, args, log_config, cmd_args.delete)

    run_accel_sim(program, args, log_config, cmd_args.arch, cmd_args.verbose)
    run_post_processing(log_config, cmd_args.histogram)
