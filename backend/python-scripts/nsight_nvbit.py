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

Provides methods to execute NVIDIA Nsight Compute (ncu) and a custom NVBit tool
for profiling GPU applications. It handles environment setup, command construction,
and log file management.

The ability to run this script as a standalone program is deprecated.
Please use ncu_exec.py instead.

Note (archived):
    The `backend/ncu-nvbit` NVBit tool this script depends on was removed from the
    repository before it was archived, so this script is kept for reference only
    and will not run as-is.
"""

import json
import os
import sys
import subprocess
from datetime import datetime


class NsightNVBitRunner:
    """
    A runner class to execute Nsight Compute and NVBit profiling tools.

    Manages the configuration and execution of Nsight Compute (ncu) and a custom
    NVBit tool (`ncu-nvbit.so`) on a specified target program. It sets up
    necessary environment variables, constructs command lines, runs the tools,
    and manages output log files.

    Attributes:
        program (str): Path to the executable program or interpreter.
        program_args (List[str]): Arguments for the target program.
        log_file_name (str): Base name for generated log files (e.g., program_timestamp).
        log_file_path (str): Directory path where log files are stored.
        mangled (bool): Flag indicating whether to use mangled kernel names (primarily for NVBit).
    """
    def __init__(self):
        """Initialize the NsightNVBitRunner with default None values."""
        # Initialize member variables that will hold the state from main.
        self.program = None
        self.program_args = None
        self.log_file_name = None
        self.log_file_path = None
        self.mangled = True

    def init_from_params(self, program_name, program_args, log_file_name, log_file_path, mangled=True):
        """
        Initialize the runner with explicitly provided parameters.

        Args:
            program_name (str): The program executable or interpreter name/path.
            program_args (List[str]): List of arguments for the program.
            log_file_name (str): Base name for log files.
            log_file_path (str): Directory path for log files.
            mangled (bool): Whether to use mangled kernel names. Defaults to True.

        Returns:
            None
        """
        # Initialize the class with the provided arguments.
        self.program = program_name
        self.program_args = program_args
        self.log_file_name = log_file_name
        self.log_file_path = log_file_path
        self.mangled = mangled 

    def init_from_program(self, program_name, program_args, mangled=True):
        """
        Initialize the runner based on program name and arguments.

        Determines the actual executable (handling Python scripts), generates
        log file names and paths based on the program name and timestamp, and
        prints a configuration summary.

        Args:
            program_name (str): The program executable or script name/path.
            program_args (List[str]): List of arguments for the program/script.
            mangled (bool): Whether to use mangled kernel names. Defaults to True.

        Returns:
            None
        """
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
            os.getenv('PROJECT_ROOT', os.path.dirname(
            os.path.dirname(os.path.dirname(__file__)))), 'logs', basename)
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
        Load and return the list of Nsight Compute metrics from a JSON file.

        Reads metrics specified in 'metrics_list.json' located in the same
        directory as this script. The JSON file should contain a dictionary where
        values are lists of metric names.

        Returns:
            str: A comma-separated string of all metric names found in the JSON file.

        Raises:
            FileNotFoundError: If 'metrics_list.json' is not found.
            ValueError: If 'metrics_list.json' is empty or contains no metrics.
            json.JSONDecodeError: If 'metrics_list.json' is not valid JSON.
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
        Run the custom NVBit tool (`ncu-nvbit.so`) on the target program.

        Sets up the environment (CUDA_INJECTION64_PATH, etc.), constructs the
        command, and executes the program under the NVBit tool. If `dry_run` is False,
        it captures the output to a `.nvbit` log file.

        Args:
            dry_run (bool): If True, print the command without executing it.
                            Defaults to True.

        Returns:
            str: The full path to the generated `.nvbit` output file.

        Raises:
            FileNotFoundError: If the `ncu-nvbit.so` library is not found and cannot be compiled.
            subprocess.CalledProcessError: If the NVBit execution fails (when dry_run=False).
        """
        nvbit_lib = os.path.join(
            os.getenv('PROJECT_ROOT', os.path.dirname(
            os.path.dirname(os.path.dirname(__file__)))),
            'backend', 'ncu-nvbit', 'ncu-nvbit.so')
        if not os.path.isfile(nvbit_lib):
            print("Compiling NVBit")
            subprocess.run([
                'make', 
                '-C',
                os.path.join(os.getenv(
                    'PROJECT_ROOT', os.path.dirname(
                    os.path.dirname(os.path.dirname(__file__)))), 'backend', 'ncu-nvbit')
                ])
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
        Run NVIDIA Nsight Compute (ncu) on the target program.

        Constructs the `ncu` command line with specified metrics (from `get_metrics`),
        configuration flags (e.g., `--force-overwrite`, `--replay-mode`), and output
        options (`--export`). Sets the `TMPDIR` environment variable. If `dry_run` is False,
        it executes `ncu` and captures its command-line output to a `.exec_ncu.log` file.
        The main report is saved to a `.ncu-rep` file.

        Args:
            dry_run (bool): If True, print the command without executing it.
                            Defaults to True.

        Returns:
            str: The full path to the generated `.ncu-rep` report file.

        Raises:
            FileNotFoundError: If the `ncu` executable is not found in the expected CUDA path.
            subprocess.CalledProcessError: If the `ncu` execution fails (when dry_run=False).
        """
        ncu = os.path.join(os.getenv('CUDA_INSTALL_PATH',
                           '/usr/local/cuda'), 'bin', 'ncu')
        if not os.path.isfile(ncu):
            raise FileNotFoundError(
                f"Error: Nsight Compute CLI not found at {ncu}")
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
            # Uncomment config lines if using Nsight Compute 2025.1.0
            '--config-file', 'off', 
            '--force-overwrite',
            '--clock-control', 'none',
            '--rename-kernels', 'off',
            '--replay-mode', 'kernel',
            '--launch-count', '1000'
        ]
        temp_dir = os.path.join(os.getenv('PROJECT_ROOT', os.path.dirname(
            os.path.dirname(os.path.dirname(__file__)))), '.tmp')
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

