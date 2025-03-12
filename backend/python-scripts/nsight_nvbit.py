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
Class to run Nsight Compute and NVBit on a given program with the specified arguments.
The ability to run this script as a standalone program is deprecated.
Please use ncu_exec.py instead.
"""

import argparse
import json
import os
import sys
import subprocess
from datetime import datetime


class NsightNVBitRunner:
    def __init__(self):
        # Initialize member variables that will hold the state from main.
        self.program = None
        self.program_args = None
        self.log_file_name = None
        self.log_file_path = None
        self.mangled = True


    def init_from_params(self, program_name, program_args, log_file_name, log_file_path, mangled=True):
        # Initialize the class with the provided arguments.
        self.program = program_name
        self.program_args = program_args
        self.log_file_name = log_file_name
        self.log_file_path = log_file_path
        self.mangled = mangled 


    def init_from_program(self, program_name, program_args, mangled=True):
        self.program = os.path.realpath(program_name)
        output_program_name = os.path.basename(program_name)
        self.program_args = program_args
        self.mangled = mangled
        if program_name == "python" or program_name.startswith("python3") or program_name == "torchrun":
            self.program = sys.executable
            output_program_name = os.path.basename(
                self.program_args[0]).replace(".py", "")
        if self.program.endswith(".py"):
            output_program_name = os.path.basename(
                self.program).replace(".py", "")
            self.program_args = [self.program] + self.program_args
            self.program = sys.executable

        # Create a log file to store the profiling results
        basename = os.path.basename(output_program_name)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.log_file_name = f"{basename}_{timestamp}"
        self.log_file_path = os.path.join(
            os.getenv('PROJECT_ROOT', '.'), 'logs', basename)
        os.makedirs(self.log_file_path, exist_ok=True)

        # Print configuration summary
        print("*" * 27 + " Profiling Configuration " + "*" * 27)
        print(
            f"Running program: {self.program} with arguments: {' '.join(self.program_args)}")
        print(f"Log file name: {self.log_file_name}")
        print(f"Log file path: {self.log_file_path}")
        print("*" * 80 + "\n")

    def get_metrics(self):
        """
        Get the metrics to collect for Nsight Compute profiling.
        The metrics are read from the 'metrics_list.json' file in the same directory as this script.

        Returns:
            str: A comma-separated string of the metrics to collect.
        """
        metrics_path = os.path.join(
            os.path.dirname(__file__), "metrics_list.json")
        with open(metrics_path, 'r') as metrics_file:
            metrics = json.load(metrics_file)
        metrics_str = ""
        for key, value in metrics.items():
            metrics_str += ",".join(value) + ","
        if metrics_str == "":
            raise ValueError(
                "Error: No metrics found in the metrics_list.json file")
        return metrics_str[:-1]

    def run_nvbit(self, dry_run=True):
        """
        Run NVBit on the specified program with the given arguments.

        Args:
            program (str): The program to run.
            args (list): The arguments to pass to the program.
        """
        nvbit_lib = os.path.join(
            os.getenv('PROJECT_ROOT', '.'),
            'backend', 'ncu-nvbit', 'ncu-nvbit.so')
        if not os.path.isfile(nvbit_lib):
            print("Compiling NVBit")
            subprocess.run(['make', '-C',
                            os.path.join(os.getenv('PROJECT_ROOT', '.'), 'backend', 'ncu-nvbit')])
        nvbit_output_file = os.path.join(
            self.log_file_path, f"{self.log_file_name}.nvbit")
        nvbit_env = os.environ.copy()
        nvbit_env_dict = {
            'NOBANNER': '1',
            'MANGLED_NAMES': '1' if self.mangled else '0',
            'CUDA_INJECTION64_PATH': nvbit_lib,
            'PATH': os.getenv('CUDA_INSTALL_PATH', '/usr/local/cuda') + '/bin:' + os.getenv('PATH', '')
        }
        for key, value in nvbit_env_dict.items():
            nvbit_env[key] = value
        nvbit_env_str = ' '.join(
            [f'{k}={v}' for k, v in nvbit_env_dict.items()])
        print(f"Running NVBit with the following command: \
              {nvbit_env_str} {self.program} {' '.join(self.program_args)}")
        if not dry_run:
            with open(nvbit_output_file, 'w') as log_file:
                subprocess.run([self.program] + self.program_args, stdout=log_file,
                               stderr=subprocess.STDOUT, env=nvbit_env)
            print(f"Check {nvbit_output_file} for the NVBit output")
        return nvbit_output_file

    def run_ncu(self, dry_run=True):
        """
        Run Nsight Compute on the specified program with the given arguments.
        TODO: Add support for custom Nsight Compute metrics.

        Args:
            program (str): The program to run.
            args (list): The arguments to pass to the program.

        Raises:
            FileNotFoundError: If the Nsight Compute CLI is not found.
            subprocess.CalledProcessError: If the Nsight Compute execution fails.
        """
        ncu = os.path.join(os.getenv('CUDA_INSTALL_PATH',
                           '/usr/local/cuda'), 'bin', 'ncu')
        if not os.path.isfile(ncu):
            raise FileNotFoundError(
                "Error: Nsight Compute CLI not found at {ncu}")
        ncu_output_file = os.path.join(
            self.log_file_path, f"{self.log_file_name}.ncu-rep")
        ncu_log_file = os.path.join(
            self.log_file_path, f"{self.log_file_name}.exec_ncu.log")
        export_args = [
            '--rename-kernels-export', 'yes',
            '--rename-kernels-path', os.path.join(
                self.log_file_path, f"{self.log_file_name}.exec.kernels"),
            '--export', ncu_output_file
        ]
        ncu_args = [
            '--config-file', 'off',
            '--force-overwrite',
            '--clock-control', 'none',
            '--rename-kernels', 'off',
            '--replay-mode', 'kernel',
            '--launch-count', '1000'
        ]
        temp_dir = os.path.join(os.getenv('PROJECT_ROOT', '.'), '.tmp')
        os.makedirs(temp_dir, exist_ok=True)
        ncu_env = os.environ.copy()
        ncu_env['TMPDIR'] = temp_dir
        ncu_env['USER_DEFINED_FOLDERS'] = '1'
        cmd = [ncu] + ncu_args + ['--metrics', self.get_metrics()] + \
            export_args + [self.program] + self.program_args
        print(
            f"Running Nsight Compute with the following command: {' '.join(cmd)}")
        if not dry_run:
            with open(ncu_log_file, 'w') as log_file:
                subprocess.run(cmd, stdout=log_file,
                               stderr=subprocess.STDOUT, env=ncu_env)
            print(f"Check {ncu_output_file} for the Nsight Compute report")
        return ncu_output_file

