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

TODO: Output redirection to log files, error handling, and more detailed documentation.

Usage:
    python3 accel_sim.py <program> <args>
    python3 accel_sim.py [--sample] [--arch <arch>] [--delete] [--verbose] <program> <args>

Pre-requisites:
    - The program must exist and be executable.
    - The program must be run within its desired working directory.
    - The Accel-Sim tools must be compiled and available in the environment.
    - The PROJECT_ROOT and CUDA_INSTALL_PATH environment variables must be set to the project root directory and the CUDA installation path, respectively.

Arguments:
    program (str): The program to profile.
    args (List[str]): The arguments to pass to the program.
    --sample (bool): Run the program with kernel sampling using PKS.
    --arch (str): The architecture to simulate (default: "SM90_H100").
    --delete (bool): Delete the traces directory
    --verbose (bool): Store verbose output from Accel-Sim.

Output:
    The log files are saved under $PROJECT_ROOT/logs/<program_name> and contains the following files:
    - traces: The directory containing the generated SASS traces.
    - traces/kernelslist.g: The file containing the list of kernels in the traces; if kernel sampling is used, this file will be updated with the selected kernels.
    - <program_name>_<timestamp>.sim_cache.log: The cache log file containing detailed memory access information.
    - <program_name>_<timestamp>.sim.log: The main log file containing the output from the simulator with key simulation runtime information.
    - <program_name>_<timestamp>.sim.csv: The CSV file containing the kernel-level simulation statistics in tabular format.
    - <program_name>_<timestamp>.sim_l1.csv: The L1 cache lifetime statistics in tabular format.
    - <program_name>_<timestamp>.sim_l2.csv: The L2 cache lifetime statistics in tabular format.
    - <program_name>_<timestamp>.frontend.json: JSON output from the frontend post-processing script.
    - <program_name>_<timestamp>.postprocess.log: Log output from the frontend post-processing script.
    - <program_name>_<timestamp>.sim_cmd.log: The command used to run the simulation.
"""


import os
import shutil
import sys
import re
import argparse
from datetime import datetime
import subprocess

# Local imports
from accel_sim_parser import *
from nsight_nvbit import NsightNVBitRunner
from pks import PrincipalKernelSelector


def parse_args():
    """
    Parse command-line arguments for the Accel-Sim runner script.

    Defines and parses arguments related to program execution, simulation options,
    tracing, sampling, and post-processing.

    Returns:
        argparse.Namespace: An object containing the parsed command-line arguments.
            Includes attributes like `program`, `args`, `sample`, `arch`, `delete`,
            `verbose`, `rename`, `trace_only`, `replay_only`, `post_process`,
            `sample_delete`, `no_write_allocate`, `ncu_file`.
    """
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
        default="SM90_H100"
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
        "--rename",
        help="Rename the log file",
        type=str,
        default=None
    )
    parser.add_argument(
        "--trace-only",
        help="Only run the tracer and exit",
        action="store_true",
        default=False
    )
    parser.add_argument(
        "--replay-only",
        help="Only run the replay and exit",
        action="store_true",
        default=False
    )
    parser.add_argument(
        "--post-process",
        help="Run the post-processing step to generate the simulation results",
        type=str,
        default=None
    )
    parser.add_argument(
        "--sample-delete",
        help="Delete traces that are not used for sampling",
        action="store_true",
        default=False
    )
    parser.add_argument(
        "--no-write-allocate",
        help="Disable write allocate for the cache",
        action="store_true",
        default=False
    )
    parser.add_argument(
        "--ncu-file",
        help="The Nsight Compute report to use for kernel sampling",
        type=str,
        default=None
    )
    parser.add_argument(
        "program",
        help="The program to profile",
        type=str
    )
    parser.add_argument(
        "args",
        help="Arguments to pass to the program",
        type=str,
        nargs=argparse.REMAINDER
    )
    args = parser.parse_args()
    return args


class AccelSimRunner:
    """
    Manages the process of running Accel-Sim, including tracing, sampling, and simulation.

    This class encapsulates the steps required to profile a GPU program using Accel-Sim:
    1. Optionally run Nsight Compute and Principal Kernel Selection (PKS) for sampling.
    2. Run the NVBit tracer to generate SASS instruction traces.
    3. Run the Accel-Sim GPGPU simulator on the generated (or sampled) traces.
    4. Run post-processing scripts to analyze simulation output and generate reports.

    Attributes:
        program (str): Absolute path to the executable program or Python interpreter.
        program_args (List[str]): List of arguments to pass to the program.
        arch (str): Target GPU architecture for simulation (e.g., "SM90_H100").
        verbose (bool): Flag to enable verbose logging during simulation.
        delete (bool): Flag to delete existing trace directory before tracing.
        pwd (str): The original working directory from where the script was invoked.
        original_cwd (str): The original current working directory (same as pwd).
        log_file_name (str): Base name for log files (program_timestamp).
        log_file_path (str): Path to the directory where logs are stored.
        kernelslist_g (str): Path to the kernelslist.g file within the trace directory.
        ncu_file (str): Path to an existing NCU report file to use for sampling.
    """
    def __init__(self, program, args, arch="SM90_H100", verbose=False, delete=False, rename=None, ncu_file=None):
        """
        Initialize the AccelSimRunner.

        Sets up paths, log file names, and configuration based on input arguments.
        Determines the actual executable and arguments, handling Python scripts.

        Args:
            program (str): The program to profile (path or name like 'python').
            args (List[str]): Arguments to pass to the program.
            arch (str): Target GPU architecture. Defaults to "SM90_H100".
            verbose (bool): Enable verbose simulation output. Defaults to False.
            delete (bool): Delete existing trace directory. Defaults to False.
            rename (str, optional): Custom base name for log files. Defaults to None.
            ncu_file (str, optional): Path to an existing NCU report for sampling. Defaults to None.

        TODO:
            - Configure different architectures more robustly.
        """
        # Convert program to absolute path if it's a relative path
        self.program = os.path.abspath(program) if not program in [
            "python", "python3", "torchrun"] else program
        self.program_args = args
        self.arch = arch
        self.verbose = verbose
        self.delete = delete
        self.pwd = os.getenv('PWD', os.getcwd())

        # Store original working directory
        self.original_cwd = os.getcwd()

        output_program_name = os.path.basename(program)
        # If the program is python3, we need to use sys.executable
        program_basename = os.path.basename(program)
        if program_basename == "python" or program_basename.startswith("python3") or program_basename == "torchrun":
            output_program_name = ".".join(
                os.path.basename(args[0]).split('.')[:-1])
            self.program = sys.executable
            self.program_args[0] = os.path.abspath(args[0])
        # If the program is a .py file, we need to use sys.executable
        if program.endswith(".py"):
            output_program_name = ".".join(
                os.path.basename(program).split('.')[:-1])
            self.program_args = [os.path.abspath(program)] + args
            self.program = sys.executable
        if rename:
            output_program_name = rename

        # Generate a timestamp for the log file name
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.log_file_name = f"{output_program_name}_{timestamp}"
        self.log_file_path = os.path.join(
            os.getenv('PROJECT_ROOT', '.'), 'logs', output_program_name)
        os.makedirs(self.log_file_path, exist_ok=True)

        self.kernelslist_g = os.path.join(
            self.log_file_path, 'traces', 'kernelslist.g')

        # Dump program and arguments to a file
        with open(os.path.join(self.log_file_path, f"{self.log_file_name}.sim_cmd.log"), 'w') as f:
            f.write(f"{self.program} {' '.join(self.program_args)}")

        self.ncu_file = ncu_file

    def run_tracer(self, sample=False):
        """
        Run the NVBit tracer to generate SASS instruction traces for the program.

        Sets up the environment for the NVBit tracer tool, executes the target program
        under the tracer, and then runs the post-processing script to convert raw
        traces into the format required by Accel-Sim (`.traceg` files). Optionally
        deletes the intermediate `.trace` files.

        Args:
            sample (bool): Whether kernel sampling is enabled (passed as SAMPLE env var).
                           Defaults to False.

        Returns:
            str: The path to the directory containing the generated traces.

        Raises:
            FileNotFoundError: If the target program executable does not exist.
        """
        trace_path = os.path.join(self.log_file_path, 'traces')
        project_root = os.getenv('PROJECT_ROOT', '/gainsight')
        tracer_tool_path = os.getenv('TRACER_TOOLS', os.path.join(
            project_root, 'backend', 'accel-sim', 'util', 'tracer_nvbit', 'tracer_tool'))

        # Print kernelslist_g if it exists
        if os.path.exists(self.kernelslist_g):
            print(f"Kernels list file already exists: {self.kernelslist_g}")
            with open(self.kernelslist_g, 'r') as f:
                print(f.read())

        # Clear the traces directory
        if os.path.exists(os.path.join(trace_path, 'stats.csv')):
            print(
                f"Processed traces from {self.program} have already been generated and saved to {trace_path}")
            return trace_path
        os.makedirs(trace_path, exist_ok=True)

        # Run the tracer
        env = os.environ.copy()
        env['CUDA_INJECTION64_PATH'] = os.path.join(
            tracer_tool_path, 'tracer_tool.so')
        env['SAMPLE'] = '1' if sample else '0'
        env['KERNELSLIST'] = self.kernelslist_g
        env['USER_DEFINED_FOLDERS'] = '1'
        env['TRACES_FOLDER'] = trace_path
        env['TRACE_FILE_COMPRESS'] = '0'
        # Only trace the first 1000 kernels
        env['DYNAMIC_KERNEL_LIMIT_START'] = '0'
        env['DYNAMIC_KERNEL_LIMIT_END'] = '1000'
        env['INSTR_END'] = '200000000'

        # Check if the program exists
        if not os.path.exists(self.program) and not self.program in ["python", "python3", "torchrun"]:
            raise FileNotFoundError(f"Program not found: {self.program}")

        # Use original working directory instead of log file path
        # only run this if kernelslist does not exist
        if not os.path.exists(os.path.join(trace_path, 'kernelslist')):
            print("Running the tracer...")
            subprocess.run(
                [self.program] + self.program_args,
                env=env,
                cwd=self.pwd
                # cwd=self.log_file_path
            )
        else:
            print(
                f"Traces from {self.program} have already been generated and saved to {trace_path}")

        # Process the traces
        print("Processing traces...")
        subprocess.run([
            os.path.join(tracer_tool_path, 'traces-processing',
                         'post-traces-processing'),
            os.path.join(trace_path, 'kernelslist')
        ])

        # Delete the .trace files to save space
        for trace_file in os.listdir(trace_path):
            if trace_file.endswith('.trace') or trace_file.endswith('.trace.xz'):
                os.remove(os.path.join(trace_path, trace_file))
        print(
            f"Traces from {self.program} consisting of {len(os.listdir(trace_path)) - 3} kernel(s) have been saved to {trace_path}")
        return trace_path

    def run_accel_sim(self, no_write_allocate=False):
        """
        Run the Accel-Sim GPGPU simulator on the generated traces.

        Sets up the environment for Accel-Sim, constructs the command line with
        appropriate configuration files (including handling the write-allocate setting),
        and executes the simulator. It captures and redirects the simulator's output
        to different log files (`.sim_cache.log`, `.sim.log`, `.sim_verbose.log`)
        based on regex patterns.

        Args:
            no_write_allocate (bool): If True, uses a simulator configuration file
                                      that disables write allocation in caches.
                                      Defaults to False.

        Returns:
            None: Executes the simulation and writes log files.
        """
        # Get and set the environment variables
        env = os.environ.copy()
        project_root = os.getenv('PROJECT_ROOT', '/gainsight')
        ld_library_path = env.get('LD_LIBRARY_PATH', '')
        accel_sim_root = os.path.join(
            project_root, 'backend', 'accel-sim', 'gpu-simulator')
        env['ACCELSIM_ROOT'] = accel_sim_root
        gpgpusim_root = os.path.join(accel_sim_root, 'gpgpu-sim')
        gpgpusim_config = env.get(
            'GPGPUSIM_CONFIG', 'gcc-11.4.0/cuda-11080/release')
        ld_library_path = re.sub(
            rf'{re.escape(gpgpusim_root)}/lib/[0-9]+/(debug|release):', '', ld_library_path)
        ld_library_path = f"{gpgpusim_root}/lib/{gpgpusim_config}:{ld_library_path}"
        env['LD_LIBRARY_PATH'] = ld_library_path

        # Set arguments for the simulator
        accel_sim_exec = os.path.join(
            accel_sim_root, 'bin', 'release', 'accel-sim.out')
        trace_path = os.path.join(
            self.log_file_path, 'traces', 'kernelslist.g')
        # look for the config files under the config directory of the current script
        if no_write_allocate:
            gpgpu_sim_config = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), 'configs', 'no_write_allocate.config')
        else:
            gpgpu_sim_config = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), 'configs', 'gpgpusim.config')
        accel_sim_config = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'configs', 'trace.config')
        cmd = [
            accel_sim_exec,
            '-trace', trace_path,
            '-config', gpgpu_sim_config,
            '-config', accel_sim_config,
            '-gpgpu_max_insn 10000000000'
        ]
        cmd_str = ' '.join(cmd)

        cache_log_path = os.path.join(
            self.log_file_path, f"{self.log_file_name}.sim_cache.log")
        main_log_path = os.path.join(
            self.log_file_path, f"{self.log_file_name}.sim.log")
        verbose_log_path = os.path.join(
            self.log_file_path, f"{self.log_file_name}.sim_verbose.log")

        cache_log_file = open(cache_log_path, 'w')
        main_log_file = open(main_log_path, 'w')
        verbose_log_file = open(
            verbose_log_path, 'w') if self.verbose else None

        # Define the regex patterns
        cache_pattern = r"L1|L2|Processing kernel|kernel name|kernel id|kernel command:CACHE_EVICT_WB:CACHE_WB"

        log_pattern = r"GPGPU-Sim:|gpgpu_simulation_time =|gpgpu_simulation_rate =|gpgpu_silicon_slowdown =|CPU Runtime:|GPU Runtime:|Processing kernel|kernel name|kernel id|kernel command|gpu_sim_cycle|gpu_sim_insn|gpu_ipc|gpu_tot_sim_cycle|gpu_tot_sim_insn|gpu_total_sim_rate|kernel_name"

        env['CMD_STR'] = cmd_str
        env['LOG_FILE_NAME'] = self.log_file_name
        env['LOG_FILE_PATH'] = self.log_file_path
        if self.verbose:
            env['VERBOSE'] = '1'

        # Run the simulator
        script = """#!/usr/bin/env bash
        source $ACCELSIM_ROOT/setup_environment.sh;
        stdbuf -oL -eL $CMD_STR
        """

        process = subprocess.Popen(
            ['bash', '-c', script],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
            executable='/bin/bash'
        )
        # Process the output line by line
        for line in iter(process.stdout.readline, ''):
            # Write to verbose log if enabled
            if self.verbose:
                verbose_log_file.write(line)
                verbose_log_file.flush()

            # Check for cache log pattern
            if re.search(cache_pattern, line):
                cache_log_file.write(line)
                cache_log_file.flush()

            # Check for sim log pattern
            if re.search(log_pattern, line):
                main_log_file.write(line)
                main_log_file.flush()
                # Print this line to stdout
                print(line, end='')

            sys.stdout.flush()
        # Wait for process to complete
        process.wait()
        # Close the log files
        cache_log_file.close()
        main_log_file.close()
        if self.verbose:
            verbose_log_file.close()

    def run_sampling(self, sample_delete=False):
        """
        Perform kernel sampling using Nsight Compute and Principal Kernel Selection (PKS).

        If an NCU report (`self.ncu_file`) is not provided, it first runs Nsight Compute
        to generate one. Then, it runs the `PrincipalKernelSelector` on the NCU report
        to identify representative kernels. It renames the original `kernelslist.g`
        (if it exists) to `kernelslist.old.g` and generates a new `kernelslist.g`
        containing only the selected kernels. Optionally deletes trace files not
        corresponding to the selected kernels.

        Args:
            sample_delete (bool): If True, delete trace files (`.traceg`) that are
                                  not selected by PKS. Defaults to False.

        Returns:
            str: The path to the directory containing the potentially modified `kernelslist.g`.

        Raises:
            Exception: Propagates exceptions raised during NCU execution or PKS analysis.
        """
        trace_path = os.path.join(
            self.log_file_path, 'traces', 'kernelslist.g')
        old_trace_path = os.path.join(
            self.log_file_path, 'traces', 'kernelslist.old.g')

        if os.path.exists(trace_path) and self.delete:
            shutil.rmtree(os.path.dirname(trace_path))

        # Create parent directory if it doesn't exist
        os.makedirs(os.path.join(
            self.log_file_path, 'traces'), exist_ok=True)

        # If old_trace_path exists, then the program has already been run with sampling
        if os.path.exists(old_trace_path) and os.path.exists(trace_path):
            print(
                f"Samples from {self.program} have already been generated and saved to {trace_path}")
            if self.delete:
                os.remove(old_trace_path)
            else:
                return trace_path

        if not self.ncu_file or not os.path.exists(self.ncu_file):
            runner = NsightNVBitRunner()
            runner.init_from_params(
                program_name=self.program,
                program_args=self.program_args,
                log_file_name=self.log_file_name,
                log_file_path=self.log_file_path
            )
            ncu_file = runner.run_ncu(dry_run=False)
        else:
            ncu_file = self.ncu_file
        try:
            pks = PrincipalKernelSelector(
                ncu_input_file=ncu_file,
                output_dir=os.path.join(self.log_file_path, 'traces')
            )
            # Copy the existing kernelslist.g file to kernelslist.old.g
            if os.path.exists(trace_path):
                os.rename(trace_path, os.path.join(
                    self.log_file_path, 'traces', 'kernelslist.old.g'))
            pks.run_pks(trace_path, delete=sample_delete)
        except Exception as e:
            print(f"Error: {e}")
        finally:
            return trace_path

    def run_post_processing(self, config_file, sample=False):
        """
        Run post-processing scripts on the simulation results.

        First, runs the `accel_sim_parser.run_parser` function to generate CSV summaries
        (`*.sim.csv`, `*.sim_l1.csv`, `*.sim_l2.csv`) from the simulation cache log.
        Second, runs the `gain_cell_frontend.py` script to generate a JSON file
        (`*.frontend.json`) for visualization or further analysis.

        Args:
            config_file (str): Path to the GPGPU-Sim configuration file used during simulation.
            sample (bool): Flag indicating if sampling was used (passed to frontend script).
                           Defaults to False.

        Returns:
            None: Executes post-processing scripts and generates output files.
        """
        cache_log_path = os.path.join(
            self.log_file_path, f"{self.log_file_name}.sim.csv")
        run_parser(self.log_file_path, self.log_file_name, config_file)

        project_root = os.getenv('PROJECT_ROOT', '/gainsight')
        frontend_path = os.path.join(project_root, 'frontend')
        frontend_scripts_path = os.path.join(
            frontend_path, 'gain_cell_frontend.py')
        sample_string = "--sample" if sample else ""
        postprocess_log_path = os.path.join(
            self.log_file_path, f"{self.log_file_name}.postprocess.log")
        postprocess_log_file = open(postprocess_log_path, 'w')
        # Run the frontend script with cache_log_path as argument in the working directory of frontend_path
        process = subprocess.Popen(
            [sys.executable, frontend_scripts_path, sample_string, cache_log_path],
            cwd=frontend_path,
            stdout=postprocess_log_file,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1
        )
        if process.stdout is not None:
            for line in iter(process.stdout.readline, ''):
                postprocess_log_file.write(line)
                postprocess_log_file.flush()
                # Print this line to stdout
                print(line, end='')
                sys.stdout.flush()
        # Wait for process to complete
        process.wait()
        postprocess_log_file.close()

        # Check if the output JSON file exists
        output_json_path = os.path.join(
            self.log_file_path, f"{self.log_file_name}.frontend.json")
        if os.path.exists(output_json_path):
            print(
                f"Frontend JSON file generated: {output_json_path}")
        else:
            print(
                f"Error: Frontend JSON file not generated. Please check the frontend script for errors.")
        return


if __name__ == "__main__":
    cmd_args = parse_args()

    # Convert program to absolute path if it's not a standard command
    program = cmd_args.program
    if not program in ["python", "python3", "torchrun"] and not os.path.isabs(program):
        program = os.path.abspath(program)

    runner = AccelSimRunner(
        program,
        cmd_args.args,
        arch=cmd_args.arch,
        verbose=cmd_args.verbose,
        delete=cmd_args.delete,
        rename=cmd_args.rename,
        ncu_file=cmd_args.ncu_file
    )

    # Print the configuration
    print("*" * 27 + " Profiling Configuration " + "*" * 27)
    print(
        f"Running program: {runner.program} with arguments: {' '.join(runner.program_args)}")
    print(f"Sample: {cmd_args.sample}")
    print(f"Log file name: {runner.log_file_name}")
    print(f"Log file path: {runner.log_file_path}")
    print("*" * 80 + "\n")
    print(f"NOTE: Run source {os.path.join(os.getenv('ACCELSIM_ROOT', '/gainsight/backend/accel-sim/gpu-simulator'), 'setup_environment.sh')} before running the simulator")
    print("*" * 80 + "\n")

    if cmd_args.no_write_allocate:
        config_file = os.path.join(
            os.path.dirname(__file__), 'configs', 'no_write_allocate.config')
    else:
        config_file = os.path.join(
            os.path.dirname(__file__), 'configs', 'gpgpusim.config')

    # If the three only flags are not set, run the tracer
    full_run = not (cmd_args.trace_only or cmd_args.replay_only or (
        cmd_args.post_process is not None))

    if full_run or cmd_args.trace_only:
        if cmd_args.sample:
            runner.run_sampling(cmd_args.sample_delete)
        # Run the tracer to generate SASS traces
        runner.run_tracer(cmd_args.sample)

    if full_run or cmd_args.replay_only:
        # Run Accel-Sim simulator on the traces
        runner.run_accel_sim(cmd_args.no_write_allocate)
        # Generate the simulation results
        runner.run_post_processing(config_file, cmd_args.sample)

    if cmd_args.post_process is not None:
        # cmd_args.post_process is in the form of "$PROJECT_ROOT/logs/generate/generate_2025-03-10_03-29-12.sim_cache.log"
        cmd_args.post_process = os.path.abspath(cmd_args.post_process)
        log_file_name_split = os.path.basename(
            cmd_args.post_process).split('.')
        log_file_name = '.'.join(log_file_name_split[:-2])
        log_file_path = os.path.dirname(cmd_args.post_process)
        cache_log_path = os.path.join(
            log_file_path, f"{log_file_name}.sim.csv")
        run_parser(log_file_path, log_file_name, config_file)
        project_root = os.getenv('PROJECT_ROOT', '/gainsight')
        frontend_path = os.path.join(project_root, 'frontend')
        frontend_scripts_path = os.path.join(
            frontend_path, 'gain_cell_frontend.py')
        postprocess_log_path = os.path.join(
            log_file_path, f"{log_file_name}.postprocess.log")
        postprocess_log_file = open(postprocess_log_path, 'w')
        # Run the frontend script with cache_log_path as argument in the working directory of frontend_path
        process = subprocess.Popen(
            [sys.executable, frontend_scripts_path, cache_log_path],
            cwd=frontend_path,
            stdout=postprocess_log_file,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1
        )
        if process.stdout is not None:
            for line in iter(process.stdout.readline, ''):
                postprocess_log_file.write(line)
                postprocess_log_file.flush()
                # Print this line to stdout
                print(line, end='')
                sys.stdout.flush()
        # Wait for process to complete
        process.wait()
        postprocess_log_file.close()
        # Check if the output JSON file exists
        output_json_path = os.path.join(
            log_file_path, f"{log_file_name}.frontend.json")
        if os.path.exists(output_json_path):
            print(
                f"Frontend JSON file generated: {output_json_path}")
        else:
            print(
                f"Error: Frontend JSON file not generated. Please check the frontend script for errors.")
