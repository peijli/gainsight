#! /usr/bin/env python3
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

"""
This script profiles a specified program using NVIDIA Nsight Compute CLI or NVBit.

It allows the user to run Nsight Compute or NVBit on a given program with specified arguments,
and generates log files containing the profiling results.

Usage:
    python launch_ncu.py [--ncu] [--nvbit] <program> <args>

Pre-requisites:
    - The program must exist and be executable.
    - The PROJECT_ROOT and CUDA_INSTALL_PATH environment variables must be set to the project root directory and the CUDA installation path, respectively.
    - The Nsight Compute CLI must be installed and available.
    - The NVBit library must be compiled and available in the backend/ncu-nvbit directory.

Arguments:
    --ncu: Run Nsight Compute (default: True)
    --nvbit: Run NVBit (default: False)
    <program>: The program to profile
    <args>: Arguments to pass to the program

Example:
    python launch_ncu.py --ncu my_program --arg1 --arg2
"""

import argparse
import json
import os
import sys
import subprocess
from datetime import datetime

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
    parser.add_argument('--ncu', action='store_true', help='Run Nsight Compute', default=True)
    parser.add_argument('--nvbit', action='store_true', help='Run NVBit', default=True)
    parser.add_argument('--dry-run', action='store_true', help='Print the command without running it', default=False)
    args = parser.parse_args()
    # Return usage information if neither Nsight Compute nor NVBit is specified
    if not args.ncu and not args.nvbit:
        parser.print_help()
        sys.exit(1)
    return args


class NsightNVBitRunner:
    def __init__(self):
        # Initialize member variables that will hold the state from main.
        self.cmd_args = None
        self.program = None
        self.output_program_name = None
        self.args = None
        self.log_config = None
        
    def __init__(self, program_name, program_args, log_config=None):
        self.program = os.path.realpath(program_name)
        self.output_program_name = os.path.basename(program_name)
        self.args = program_args
        if program_name == "python3" or program_name == "python" or program_name == "torchrun":
            self.program = sys.executable
            self.output_program_name = os.path.basename(self.args[0]).replace(".py", "")
        if self.program.endswith(".py"):
            self.output_program_name = os.path.basename(self.program).replace(".py", "")
            self.args = [self.program] + self.args
            self.program = sys.executable
            
        if not log_config:
            self.log_config = self.get_output_names(self.output_program_name)
        else:
            self.log_config = log_config
        # Print configuration summary
        print("*" * 27 + " Profiling Configuration " + "*" * 27)
        print(f"Running program: {self.program} with arguments: {' '.join(self.args)}")
        print(f"Log file name: {self.log_config[0]}")
        print(f"Log file path: {self.log_config[1]}")
        print("*" * 80 + "\n")

    def get_metrics(self):
        """
        Get the metrics to collect for Nsight Compute profiling.
        The metrics are read from the 'metrics_list.json' file in the same directory as this script.

        Returns:
            str: A comma-separated string of the metrics to collect.
        """
        metrics_path = os.path.join(os.path.dirname(__file__), "metrics_list.json")
        with open(metrics_path, 'r') as metrics_file:
            metrics = json.load(metrics_file)
        metrics_str = ""
        for key, value in metrics.items():
            metrics_str += ",".join(value) + ","
        if metrics_str == "":
            raise ValueError("Error: No metrics found in the metrics_list.json file")
        return metrics_str[:-1]

    def get_output_names(self, program):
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
        log_file_path = os.path.join(os.getenv('PROJECT_ROOT', '.'), 'logs', basename)
        os.makedirs(log_file_path, exist_ok=True)
        return (log_file_name, log_file_path)

    def run_nvbit(self, dry_run=True):
        """
        Run NVBit on the specified program with the given arguments.

        Args:
            program (str): The program to run.
            args (list): The arguments to pass to the program.
            log_config (tuple): A tuple containing the log file name and log file path.
        """
        nvbit_lib = os.path.join(os.getenv('PROJECT_ROOT', '.'), 'backend', 'ncu-nvbit', 'ncu-nvbit.so')
        if not os.path.isfile(nvbit_lib):
            print("Compiling NVBit")
            subprocess.run(['make', '-C', os.path.join(os.getenv('PROJECT_ROOT', '.'), 'backend', 'ncu-nvbit')])
        log_file_name, log_file_path = self.log_config
        nvbit_output_file = os.path.join(log_file_path, f"{log_file_name}.nvbit")
        nvbit_env = os.environ.copy()
        nvbit_env_dict = {
            'NOBANNER': '1',
            'MANGLED_NAMES': '1',
            'CUDA_INJECTION64_PATH': nvbit_lib,
            'PATH': os.getenv('CUDA_INSTALL_PATH', '/usr/local/cuda') + '/bin:' + os.getenv('PATH', '')
        }
        for key, value in nvbit_env_dict.items():
            nvbit_env[key] = value
        nvbit_env_str = ' '.join([f'{k}={v}' for k, v in nvbit_env_dict.items()])
        print(f"Running NVBit with the following command: \
              {nvbit_env_str} {self.program} {' '.join(self.args)}")
        if not dry_run:
            with open(nvbit_output_file, 'w') as log_file:
                subprocess.run([self.program] + self.args, stdout=log_file, stderr=subprocess.STDOUT, env=nvbit_env)
            print(f"Check {nvbit_output_file} for the NVBit output")
        return nvbit_output_file


    def run_ncu(self, dry_run=True):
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
        ncu = os.path.join(os.getenv('CUDA_INSTALL_PATH', '/usr/local/cuda'), 'bin', 'ncu')
        if not os.path.isfile(ncu):
            raise FileNotFoundError("Error: Nsight Compute CLI not found at {ncu}")
        log_file_name, log_file_path = self.log_config
        ncu_output_file = os.path.join(log_file_path, f"{log_file_name}.ncu-rep")
        ncu_log_file = os.path.join(log_file_path, f"{log_file_name}.log")
        export_args = [
            '--rename-kernels-export', 'yes',
            '--rename-kernels-path', os.path.join(log_file_path, f"{log_file_name}.kernels"),
            '--export', ncu_output_file
        ]
        ncu_args = [
            '--config-file', 'off',
            '--force-overwrite',
            '--clock-control', 'none',
            '--rename-kernels', 'off',
            '--replay-mode', 'kernel',
        ]
        temp_dir = os.path.join(os.getenv('PROJECT_ROOT', '.'), '.tmp')
        os.makedirs(temp_dir, exist_ok=True)
        ncu_env = os.environ.copy()
        ncu_env['TMPDIR'] = temp_dir
        cmd = [ncu] + ncu_args + ['--metrics', self.get_metrics()] + export_args + [self.program] + self.args
        print(f"Running Nsight Compute with the following command: {' '.join(cmd)}")
        if not dry_run:
            with open(ncu_log_file, 'w') as log_file:
                subprocess.run(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=ncu_env)
            print(f"Check {ncu_output_file} for the Nsight Compute report")
        return ncu_output_file


if __name__ == "__main__":
    cmd_args = parse_args()
    runner = NsightNVBitRunner(cmd_args.program, cmd_args.args)
    if cmd_args.ncu:
        runner.run_ncu(cmd_args.dry_run)
    if cmd_args.nvbit:
        runner.run_nvbit(cmd_args.dry_run)
