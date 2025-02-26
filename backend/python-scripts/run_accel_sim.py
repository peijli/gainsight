#!/usr/bin/env python3

import os
import re
import subprocess
import sys


def run_accel_sim(cmd_str, log_file_path, log_file_name, verbose=False, accelsim_root=None):
    """
    Run Accel-Sim and filter its output to appropriate log files.
    
    Args:
        cmd_str (str): Command to execute
        log_file_path (str): Path where log files should be saved
        log_file_name (str): Base name for the log files
        verbose (bool): Whether to create a verbose log
        accelsim_root (str): Path to ACCELSIM_ROOT (if None, use environment variable)
    
    Returns:
        int: Return code of the command
    """
    
    # Source the environment setup script if accelsim_root is provided
    if accelsim_root:
        os.environ['ACCELSIM_ROOT'] = accelsim_root

    # Source the environment setup script
    if 'ACCELSIM_ROOT' in os.environ:
        setup_env_cmd = f"source {os.environ['ACCELSIM_ROOT']}/setup_environment.sh"
        print(f"Setting up environment with command: {setup_env_cmd}")
        env_output = subprocess.check_output(
            setup_env_cmd, shell=True, executable="/bin/bash", universal_newlines=True
        )
        for line in env_output.splitlines():
            if '=' in line:
                key, value = line.split('=', 1)
                os.environ[key] = value

    # Define the regex patterns
    cache_pattern = r"L1|L2|Processing kernel|kernel name|kernel id|kernel command"

    log_pattern = r"GPGPU-Sim:|gpgpu_simulation_time =|gpgpu_simulation_rate =|gpgpu_silicon_slowdown =|CPU Runtime:|GPU Runtime:|Processing kernel|kernel name|kernel id|kernel command|gpu_sim_cycle|gpu_sim_insn|gpu_ipc|gpu_tot_sim_cycle|gpu_tot_sim_insn|gpu_total_sim_rate|kernel_name"

    # Prepare log file paths
    cache_log = os.path.join(log_file_path, f"{log_file_name}.sim_cache.log")
    sim_log = os.path.join(log_file_path, f"{log_file_name}.sim.log")

    # Create directories if they don't exist
    os.makedirs(log_file_path, exist_ok=True)

    # Open log files for writing
    cache_file = open(cache_log, 'w')
    sim_file = open(sim_log, 'w')
    verbose_file = None

    if verbose:
        verbose_log = os.path.join(
            log_file_path, f"{log_file_name}.sim_verbose.log")
        verbose_file = open(verbose_log, 'w')

    try:
        # Run the command process with unbuffered output
        process = subprocess.Popen(
            setup_env_cmd + " && " + cmd_str,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
            executable='/bin/bash'
        )

        # Process the output line by line
        for line in iter(process.stdout.readline, ''):
            # Write to verbose log if enabled
            if verbose and verbose_file:
                verbose_file.write(line)
                verbose_file.flush()

            # Check for cache log pattern
            if re.search(cache_pattern, line):
                cache_file.write(line)
                cache_file.flush()

            # Check for sim log pattern
            if re.search(log_pattern, line):
                sim_file.write(line)
                sim_file.flush()
                # Print this line to stdout
                print(line, end='')

            sys.stdout.flush()

        # Wait for process to complete
        process.wait()
        return process.returncode
    
    except Exception as e:
        print(f"Error: {e}")
        return 1

    finally:
        # Ensure files are closed
        cache_file.close()
        sim_file.close()
        if verbose_file:
            verbose_file.close()


if __name__ == "__main__":
    # Example usage as a script
    if len(sys.argv) < 4:
        print(
            "Usage: python run_accel_sim.py <cmd_str> <log_file_path> <log_file_name> [--verbose]")
        sys.exit(1)

    cmd_str = sys.argv[1]
    log_file_path = sys.argv[2]
    log_file_name = sys.argv[3]
    verbose = "--verbose" in sys.argv

    sys.exit(run_accel_sim(cmd_str, log_file_path, log_file_name, verbose))
