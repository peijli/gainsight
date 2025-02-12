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

import os, sys, re
import argparse, shlex
from datetime import datetime
import subprocess

def parse_args():
    # echo "Usage: ./generate_traces.sh [--sample] <program> <args>"
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", help="Run the program with kernel sampling", action="store_true", default=False)
    parser.add_argument("--arch", help="The architecture to simulate", type=str, default="SM89_RTX4090")
    parser.add_argument("program", help="The program to profile", type=str)
    parser.add_argument("args", help="Arguments to pass to the program", type=str, nargs=argparse.REMAINDER)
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
    log_file_path = os.path.join(os.getenv('PROJECT_ROOT', '.'), 'logs', basename)
    os.makedirs(log_file_path, exist_ok=True)
    log_config = (log_file_name, log_file_path)
    return log_config


def shell_source(str_script):
    command = shlex.split(f"env -i bash -c 'set -a && source {str_script} && env -0'")
    pipe = subprocess.Popen(command, stdout=subprocess.PIPE)
    #pipe now outputs as byte, so turn it to utf string before parsing
    output = pipe.communicate()[0].decode('utf-8')
    #There was always a trailing empty line for me so im removing it. Delete this line if this is not happening for you.
    output = output[:-1]
    pre_filter_env = {}
    #split using null char
    for line in output.split('\x00'):
        line = line.split( '=', 1)
        pre_filter_env[line[0]] = line[1]

    env = os.environ.copy()
    env.update(pre_filter_env)
    return env


def run_tracer(program, args, log_config):
    """Run the NVBit tracer on the program to generate SASS traces.

    Args:
        program (str): The program to profile.
        args (List[str]): The arguments to pass to the program.
        log_config (tuple): A tuple containing the log file name and log file path.

    Returns:
        str: The path to the directory containing the generated traces.
    """
    trace_path = os.path.join(log_config[1], 'traces')
    tracer_tool_path = os.getenv('TRACER_TOOLS', '/gainsight/backend/accel-sim/util/tracer_nvbit/tracer_tool')
    
    # Clear the traces directory
    if os.path.exists(trace_path):
        for root, dirs, files in os.walk(trace_path, topdown=False):
            for name in files:
                os.remove(os.path.join(root, name))
            for name in dirs:
                os.rmdir(os.path.join(root, name))
    os.makedirs(trace_path, exist_ok=True)
    
    # Run the tracer
    env = os.environ.copy()
    env['CUDA_INJECTION64_PATH'] = os.path.join(tracer_tool_path, 'tracer_tool.so')
    subprocess.run([program] + args, cwd=log_config[1], env=env)
    
    # Process the traces
    subprocess.run([
        os.path.join(tracer_tool_path, 'traces-processing', 'post-traces-processing'),
        os.path.join(trace_path, 'kernelslist')
    ])
    
    # Delete the .trace files to save space
    for trace_file in os.listdir(trace_path):
        if trace_file.endswith('.trace'):
            os.remove(os.path.join(trace_path, trace_file))
            
    print(f"Traces from {program} consisting of {len(os.listdir(trace_path)) - 3} kernel(s) have been saved to {trace_path}")
    return trace_path


def run_accel_sim(program, args, log_config, arch="SM89_RTX4090"):
        
    # Get and set the environment variables    ]
    log_file_name, log_file_path = log_config
    env = os.environ.copy()
    ld_library_path = env.get('LD_LIBRARY_PATH', '')
    accel_sim_root = env.get('ACCELSIM_ROOT', '/gainsight/backend/accel-sim/gpu-simulator')
    gpgpusim_root = env.get('GPGPUSIM_ROOT', os.path.join(accel_sim_root, 'gpgpu-sim'))
    gpgpusim_config = env.get('GPGPUSIM_CONFIG', 'gcc-11.4.0/cuda-11080/release')
    ld_library_path = re.sub(rf'{re.escape(gpgpusim_root)}/lib/[0-9]+/(debug|release):', '', ld_library_path)
    ld_library_path = f"{gpgpusim_root}/lib/{gpgpusim_config}:{ld_library_path}"
    env['LD_LIBRARY_PATH'] = ld_library_path
    
    # Set arguments for the simulator
    accel_sim_exec = os.path.join(accel_sim_root, 'bin', 'release', 'accel-sim.out')
    # -trace ${LOG_FILE_PATH}/traces/kernelslist.g
    trace_path = os.path.join(log_file_path, 'traces', 'kernelslist.g')
    gpgpusim_config = os.path.join(gpgpusim_root, 'configs', 'tested-cfgs', arch, 'gpgpusim.config')
    accel_sim_config = os.path.join(accel_sim_root, 'configs', 'tested-cfgs', arch, 'trace.config')
    cmd = [
        accel_sim_exec,
        '-trace', trace_path,
        '-config', gpgpusim_config,
        '-config', accel_sim_config
    ]

    cache_log_path = os.path.join(log_file_path, f"{log_file_name}.cache.log")
    main_log_path = os.path.join(log_file_path, f"{log_file_name}.log")
    
    env = shell_source(os.path.join(accel_sim_root, 'setup_environment.sh'))

    with open(cache_log_path, 'w') as cache_log, open(main_log_path, 'w') as main_log:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, universal_newlines=True, env=env) as process:
            for line in process.stdout:
                if re.search(r"L1|L2", line):
                    cache_log.write(line)
                if re.search(r"GPGPU-Sim:|gpgpu_simulation_time =|gpgpu_simulation_rate =|gpgpu_silicon_slowdown =|CPU Runtime:|GPU Runtime:", line):
                    main_log.write(line)
                print(line, end='')
    return

def run_ncu():
    pass

def run_sampling():
    pass

def run_post_processing():
    pass

    
if __name__ == "__main__":
    cmd_args = parse_args()
    # Print the arguments
    program = os.path.abspath(cmd_args.program)
    output_program_name = os.path.basename(cmd_args.program)
    args = cmd_args.args
    # If the program is python3, we need to use sys.executable
    if program == "python3" or program == "python":
        program = sys.executable
        output_program_name = os.path.basename(args[0]).replace(".py", "")
    # If the program is a .py file, we need to use sys.executable
    if program.endswith(".py"):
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
    
    # run_tracer(program, args, log_config)
    
    # if cmd_args.sample:
    #     run_sampling(program, args, log_config)
    #     # TODO: do something with the traces
    
    run_accel_sim(program, args, log_config, cmd_args.arch)
    # run_post_processing()
    