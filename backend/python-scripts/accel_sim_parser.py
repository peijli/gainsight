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

"""
Module for parsing Accel-Sim simulation logs and generating cache lifetime statistics.

This module provides classes and functions to process GPGPU-Sim simulation logs
(specifically the cache access logs generated when running Accel-Sim) to calculate
cache line lifetime metrics. It parses log lines, tracks cache line residency,
computes lifetimes, and aggregates statistics per kernel and across the entire run.
It outputs results in CSV format.
"""

import os
import sys
import enum
import re
import argparse

import numpy as np
import pandas as pd
# from dask import dataframe as dd


# Cache policy enums
class WriteAllocation(enum.Enum):
    """Cache write allocation policies."""
    WRITE_ALLOCATE = 1
    NO_WRITE_ALLOCATE = 2


class WritePolicy(enum.Enum):
    """Cache write policies."""
    WRITE_BACK = 1
    WRITE_THROUGH = 2


class LifetimeType(object):
    """
    Represents the lifetime of a cache line (sector) at a specific address.

    Stores the start and end simulation cycles for a cache line's residency.

    Attributes:
        address (int): The memory address of the cache line.
        start (int): The simulation cycle when the cache line entered the cache.
        end (Optional[int]): The simulation cycle when the cache line was evicted
                             or the last cycle it was accessed before the simulation ended.
                             Initially None.
    """

    def __init__(self, address, start, end):
        """
        Initialize a LifetimeType object.

        Args:
            address (int): The memory address.
            start (int): The start cycle.
            end (Optional[int]): The end cycle (can be None initially).
        """
        self.address = address
        self.start = start
        self.end = end

    def __dict__(self):
        """
        Return a dictionary representation of the lifetime entry.

        Returns:
            dict: A dictionary with 'address' (hex), 'start', and 'end' keys.
        """
        return {
            # convert address to hex
            "address": hex(int(self.address)),
            "start": self.start,
            "end": self.end
        }

    def calculate_lifetime(self):
        """
        Calculate the duration of the cache line lifetime in cycles.

        Returns:
            int: The difference between the end and start cycles.

        Raises:
            TypeError: If `end` or `start` is None or not a number.
        """
        return self.end - self.start


def find_and_append(kernels: list, current_index: int, key: str, line: str, dtype=int):
    """
    Find a key-value pair in a log line and append it to the current kernel's data.

    Searches for '<key> = <value>' in the `line`. If found, converts the value
    to the specified `dtype` and adds it to the dictionary at `kernels[current_index]`
    with the given `key`. Handles potential errors during conversion.

    Args:
        kernels (list): A list of dictionaries, where each dictionary holds data for a kernel.
        current_index (int): The index in the `kernels` list corresponding to the current kernel.
        key (str): The key string to search for in the line (e.g., "gpu_sim_cycle").
        line (str): The log line to parse.
        dtype (type): The data type to convert the found value to (e.g., int, float). Defaults to int.

    Returns:
        None: Modifies the `kernels` list in place.
    """
    if key in line:
        try:
            num = dtype(line.split("=")[1].strip())
            kernels[current_index][key] = num
        except Exception as e:
            print(f"Error parsing {key} in line: {line}")
            print(e)
            kernels[current_index][key] = None
        finally:
            return


def convert_size(size_str: str) -> int:
    """
    Convert a size string (e.g., "128KB", "50MB") to bytes.

    Parses strings with suffixes KB, MB, GB (case-insensitive) and returns
    the equivalent size in bytes.

    Args:
        size_str (str): The size string to convert (e.g., "256KB", "1GB").

    Returns:
        int: The size in bytes.

    Raises:
        ValueError: If the string format or suffix is invalid.
    """
    size_str = size_str.upper()  # Ensure case-insensitivity
    if "GB" in size_str:
        return int(size_str.split("GB")[0]) * 1024 * 1024 * 1024
    elif "MB" in size_str:
        return int(size_str.split("MB")[0]) * 1024 * 1024
    elif "KB" in size_str:
        return int(size_str.split("KB")[0]) * 1024
    elif "B" in size_str:
        return int(size_str.split("B")[0])
    else:
        raise ValueError(f"Invalid size string: {size_str}")


def read_cache_log(log_file_path: str, basename: str = None):
    """
    Read Accel-Sim cache and simulation logs, grouping lines by kernel.

    Parses the `.sim_cache.log` and `.sim.log` files. It identifies kernel
    launches and groups subsequent log lines belonging to each kernel. It also
    extracts kernel metadata like name, ID, simulation cycles, instructions, IPC,
    and detected cache configuration changes from the log lines.

    Args:
        log_file_path (str): The directory containing the log files.
        basename (str): The base name of the log files (e.g., "program_timestamp").

    Returns:
        list[dict]: A list of dictionaries. Each dictionary represents a kernel and contains:
            - 'kernel_name' (str): The name of the kernel.
            - 'kernel_id' (int): The ID of the kernel.
            - 'lines' (list[str]): A list of log lines associated with this kernel from `.sim_cache.log`.
            - 'gpu_sim_cycle' (Optional[int]): Simulation cycles for this kernel.
            - 'gpu_tot_sim_cycle' (Optional[int]): Total simulation cycles up to this kernel.
            - 'gpu_sim_insn' (Optional[int]): Instructions executed by this kernel.
            - 'gpu_tot_sim_insn' (Optional[int]): Total instructions executed up to this kernel.
            - 'gpu_ipc' (Optional[float]): Instructions per cycle for this kernel.
            - 'l1_config' (Optional[int]): Detected L1 cache size in bytes (if reconfigured).
    """

    # Read cache log file
    log_file = os.path.join(log_file_path, basename + ".sim_cache.log")
    print(f"Reading log file: {log_file}")
    with open(log_file, 'r') as f:
        lines = f.readlines()
    kernels = []
    current_index = -1
    current_kernel_name = ""
    current_kernel_id = 0
    for line in lines:
        if "-kernel name = " in line:
            current_kernel_name = line.split("-kernel name = ")[1].strip()
        if "-kernel id = " in line:
            current_kernel_id = int(line.split("-kernel id = ")[1].strip())
        if "launching kernel name" in line:
            current_index += 1
            print(
                f"Found kernel: {current_kernel_name} (ID: {current_kernel_id})")
            kernels.append({
                "kernel_name": current_kernel_name,
                "kernel_id": current_kernel_id,
                "lines": []
            })
        else:
            if current_index >= 0:
                kernels[current_index]["lines"].append(line)

    # Read report log file
    report_file = os.path.join(log_file_path, basename + ".sim.log")
    print(f"Reading log file: {report_file}")
    with open(report_file, 'r') as f:
        lines = f.readlines()

    current_index = -1
    for line in lines:
        if "launching kernel name" in line:
            kernel_name = line.split("launching kernel name: ")[1].split("uid:")[0].strip()
            kernel_id = int(line.split("uid: ")[1].split("cuda_stream_id:")[0])
            print(f"Found kernel: {kernel_name} (ID: {kernel_id})")
            current_index += 1
            continue

        find_and_append(kernels, current_index, "gpu_sim_cycle", line, int)
        find_and_append(kernels, current_index, "gpu_tot_sim_cycle", line, int)
        find_and_append(kernels, current_index, "gpu_sim_insn", line, int)
        find_and_append(kernels, current_index, "gpu_tot_sim_insn", line, int)
        find_and_append(kernels, current_index, "gpu_ipc", line, float)

        if "GPGPU-Sim: Reconfigure L1 cache to" in line:
            m = re.search(r"Reconfigure L1 cache to (\S+)", line)
            if m:
                kernels[current_index]["l1_config"] = convert_size(m.group(1))

    return kernels


def read_function_names(log_file_path: str, basename: str):
    """
    Read kernel ID to kernel name mapping from the `kernels.csv` file.

    Parses the `kernels.csv` file (typically generated by PKS or tracing)
    to create a dictionary mapping kernel IDs (as integers) to their
    corresponding names (as strings).

    Args:
        log_file_path (str): The directory containing the `traces` subdirectory.
        basename (str): The base name of the log files (unused in this function,
                        but kept for consistency).

    Returns:
        dict[int, str]: A dictionary mapping kernel IDs to kernel names. Returns
                        an empty dictionary if `kernels.csv` is not found.
    """
    kernels_file = os.path.join(log_file_path, "traces", "kernels.csv")
    if not os.path.exists(kernels_file):
        print(f"File {kernels_file} does not exist.")
        return {}
    print(f"Reading kernel names from {kernels_file}")
    # Read CSV file as pandas DataFrame
    df = pd.read_csv(kernels_file)
    # Construct a dictionary with "Kernel ID" as key and "Kernel Name" as value
    kernel_names = {}
    for index, row in df.iterrows():
        kernel_id = row["Kernel ID"]
        kernel_name = row["Kernel Name"]
        kernel_names[kernel_id] = kernel_name
    return kernel_names


def get_cache_policy(line: str) -> dict:
    """
    Extract cache write policy and allocation policy from a GPGPU-Sim config line.

    Parses a GPGPU-Sim configuration line (e.g., starting with '-gpgpu_cache:dl1')
    to determine the cache's write policy (Write-Back/Write-Through) and
    write allocation policy (Write-Allocate/No-Write-Allocate).

    Args:
        line (str): A configuration line string (e.g., "-gpgpu_cache:dl1 S:4:128:256,L:T:m:L:L,A:384:48,16:0,32").

    Returns:
        dict: A dictionary containing:
            - 'write_policy' (WritePolicy): The parsed write policy enum.
            - 'write_allocation' (WriteAllocation): The parsed write allocation enum.
    """
    line = line.split(" ")[1]
    # split by colon
    parts = line.split(":")
    # get the parts corresponding to wr and wr_alloc
    wr = parts[4]
    wr_alloc = parts[6]
    print(wr, wr_alloc)
    if wr == "T":
        write_policy = WritePolicy.WRITE_THROUGH
    else:
        write_policy = WritePolicy.WRITE_BACK
    if wr_alloc == "N":
        write_alloc = WriteAllocation.NO_WRITE_ALLOCATE
    else:
        write_alloc = WriteAllocation.WRITE_ALLOCATE
    return {
        "write_policy": write_policy,
        "write_allocation": write_alloc
    }


def read_config_file(config_file_path: str = None):
    """
    Read L1 and L2 cache policies from a GPGPU-Sim configuration file.

    Parses the specified configuration file (or the default `configs/gpgpusim.config`)
    to find lines defining the L1 data cache (`-gpgpu_cache:dl1`) and L2 data cache
    (`-gpgpu_cache:dl2`) and extracts their write and allocation policies using
    `get_cache_policy`.

    Args:
        config_file_path (str, optional): Path to the GPGPU-Sim config file.
                                          Defaults to `configs/gpgpusim.config` relative
                                          to this script's directory.

    Returns:
        Tuple[dict, dict]: A tuple containing two dictionaries:
            - l1_config: Dictionary with 'write_policy' and 'write_allocation' for L1.
            - l2_config: Dictionary with 'write_policy' and 'write_allocation' for L2.
                         Returns empty dictionaries if config lines are not found.

    Raises:
        FileNotFoundError: If the specified or default config file does not exist.
    """
    if config_file_path is None:
        config_file_path = os.path.join(
            os.path.dirname(__file__), "configs", "gpgpusim.config")
    print(f"Reading config file: {config_file_path}")
    with open(config_file_path, 'r') as f:
        lines = f.readlines()
    config = {}
    for line in lines:
        if line.startswith("-gpgpu_cache:dl1 "):
            l1_config = get_cache_policy(line)
            print(f"L1 config: {l1_config}")
        if line.startswith("-gpgpu_cache:dl2 "):
            l2_config = get_cache_policy(line)
            print(f"L2 config: {l2_config}")
    return l1_config, l2_config


class SimulationParser:
    """
    Parses Accel-Sim cache log lines for a single kernel to calculate lifetime statistics.

    Processes log lines associated with one kernel launch, tracks cache line entries
    and exits based on load/store operations and cache status (hit/miss), considering
    the configured cache policies (write-allocate, write-back). It calculates the
    lifetime for each cache line instance and aggregates statistics.

    Attributes:
        GPU_FREQ (int): GPU frequency in MHz.
        CYCLE_TIME (float): GPU cycle time in nanoseconds.
        log_path (str): Path to the log directory.
        log_file (str): Base name of the log file.
        kernel_name (str): Name of the kernel being processed.
        kernel_id (int): ID of the kernel being processed.
        sim_cycles (int): Simulation cycles for this kernel.
        sim_insn (int): Instructions executed by this kernel.
        ipc (float): Instructions per cycle for this kernel.
        total_sim_cycles (int): Total simulation cycles up to this kernel.
        total_sim_insn (int): Total instructions executed up to this kernel.
        log_lines (list[str]): Log lines from `.sim_cache.log` for this kernel.
        sector_size (int): Cache line size in bytes.
        l1_size (int): L1 cache size in bytes.
        l1_cache_lines (float): Number of cache lines in L1.
        l2_size (int): L2 cache size in bytes.
        l2_cache_lines (float): Number of cache lines in L2.
        l1_lifetimes (list[LifetimeType]): List of completed L1 lifetime objects.
        l2_lifetimes (list[LifetimeType]): List of completed L2 lifetime objects.
        l1_most_recent_read (dict[int, int]): Maps L1 address to the cycle of its most recent read hit.
        l2_most_recent_read (dict[int, int]): Maps L2 address to the cycle of its most recent read hit.
        l1_current_lifetime_index (dict[int, int]): Maps L1 address to the index of its currently active lifetime in the internal list.
        l2_current_lifetime_index (dict[int, int]): Maps L2 address to the index of its currently active lifetime in the internal list.
        l1_lifetime_cycles (np.ndarray): Array of completed L1 lifetimes in cycles.
        l1_lifetime_ns (np.ndarray): Array of completed L1 lifetimes in nanoseconds.
        l2_lifetime_cycles (np.ndarray): Array of completed L2 lifetimes in cycles.
        l2_lifetime_ns (np.ndarray): Array of completed L2 lifetimes in nanoseconds.
        l1_read_count (int): Total L1 read operations.
        l1_write_count (int): Total L1 write operations.
        l2_read_count (int): Total L2 read operations.
        l2_write_count (int): Total L2 write operations.
        l1_read_cycles (list[int]): List of unique cycles with L1 reads.
        l1_write_cycles (list[int]): List of unique cycles with L1 writes.
        l2_read_cycles (list[int]): List of unique cycles with L2 reads.
        l2_write_cycles (list[int]): List of unique cycles with L2 writes.
        l1_read_cycle_count (int): Count of unique cycles with L1 reads.
        l1_write_cycle_count (int): Count of unique cycles with L1 writes.
        l2_read_cycle_count (int): Count of unique cycles with L2 reads.
        l2_write_cycle_count (int): Count of unique cycles with L2 writes.
        l1_unique_addrs (int): Count of unique addresses seen in L1.
        l2_unique_addrs (int): Count of unique addresses seen in L2.
        l1_zero_count (int): Count of L1 lifetimes calculated as zero or incomplete.
        l2_zero_count (int): Count of L2 lifetimes calculated as zero or incomplete.
        l1_lifetimes_count (int): Count of valid, non-zero L1 lifetimes calculated.
        l2_lifetimes_count (int): Count of valid, non-zero L2 lifetimes calculated.
        l1_write_policy (WritePolicy): L1 write policy enum.
        l1_write_allocation (WriteAllocation): L1 write allocation enum.
        l2_write_policy (WritePolicy): L2 write policy enum.
        l2_write_allocation (WriteAllocation): L2 write allocation enum.

    Args:
        kernel (dict): Dictionary containing kernel metadata and log lines from `read_cache_log`.
        log_file_path (str): Path to the log directory.
        log_file_base (str): Base name of the log files.
        kernel_name (str, optional): Actual kernel name. Defaults to None.
        config_file_path (str, optional): Path to the GPGPU-Sim config file. Required.

    Raises:
        AssertionError: If `config_file_path` is None.
        FileNotFoundError: If the config file cannot be read.

    Returns:
        None: Initializes parser state for lifetime analysis.
    """

    def __init__(self, kernel: dict, log_file_path: str, log_file_base: str, kernel_name: str = None, config_file_path: str = None):
        """
        Initialize the SimulationParser for a specific kernel.

        Args:
            kernel (dict): Dictionary containing kernel metadata and log lines from `read_cache_log`.
            log_file_path (str): Path to the log directory.
            log_file_base (str): Base name of the log files.
            kernel_name (str, optional): Actual kernel name (e.g., from `kernels.csv`). Defaults to None.
            config_file_path (str, optional): Path to the GPGPU-Sim config file. Required.

        Raises:
            AssertionError: If `config_file_path` is None.
            FileNotFoundError: If the config file cannot be read by `read_config_file`.
        """
        # Constants
        # Lovelace GPU has frequency of 2235
        self.GPU_FREQ = int(os.getenv('GPU_FREQ', 1593))
        # Time in ns for one cycle
        self.CYCLE_TIME = 1e9 / (self.GPU_FREQ * 1e6)

        self.log_path = log_file_path
        self.log_file = log_file_base

        # Kernel identifiers
        self.kernel_name = kernel_name
        self.kernel_id = kernel["kernel_id"]
        self.sim_cycles = kernel["gpu_sim_cycle"]
        self.sim_insn = kernel["gpu_sim_insn"]
        self.ipc = kernel["gpu_ipc"]
        self.total_sim_cycles = kernel["gpu_tot_sim_cycle"]
        self.total_sim_insn = kernel["gpu_tot_sim_insn"]

        # Log lines for this kernel
        self.log_lines = kernel["lines"]

        self.sector_size = 32
        self.l1_size = kernel.get("l1_config", 128 * 1024)
        self.l1_cache_lines = self.l1_size / self.sector_size
        self.l2_size = convert_size(os.getenv('L2_SIZE', "50MB"))
        self.l2_cache_lines = self.l2_size / self.sector_size

        # Data structures for cache lifetimes replaced by LifetimeType lists
        self.l1_lifetimes = []  # list of LifetimeType objects for L1
        self.l2_lifetimes = []  # list of LifetimeType objects for L2
        self.l1_most_recent_read = {}
        self.l2_most_recent_read = {}
        # Lookup tables remain unchanged:
        self.l1_current_lifetime_index = {}
        self.l2_current_lifetime_index = {}

        self.l1_lifetime_cycles = []
        self.l1_lifetime_ns = np.array([], dtype=np.float64)
        self.l2_lifetime_cycles = []
        self.l2_lifetime_ns = np.array([], dtype=np.float64)

        # Counters for instructions
        self.l1_read_cycles = []
        self.l1_read_cycle_count = 0
        self.l1_read_count = 0
        self.l1_write_cycles = []
        self.l1_write_cycle_count = 0
        self.l1_write_count = 0
        self.l2_read_cycles = []
        self.l2_read_cycle_count = 0
        self.l2_read_count = 0
        self.l2_write_cycles = []
        self.l2_write_cycle_count = 0
        self.l2_write_count = 0
        self.l1_unique_addrs = 0
        self.l2_unique_addrs = 0

        # Cache configurations
        assert config_file_path is not None, "Config file path must be provided."
        l1_config, l2_config = read_config_file(config_file_path)
        self.l1_write_policy = l1_config["write_policy"]
        self.l1_write_allocation = l1_config["write_allocation"]
        self.l2_write_policy = l2_config["write_policy"]
        self.l2_write_allocation = l2_config["write_allocation"]

    def process_cycle(self, line: str) -> int:
        """
        Extract the simulation cycle number from a log line.

        Args:
            line (str): A log line containing 'Cycle <num>'.

        Returns:
            int: The extracted cycle number.

        Raises:
            ValueError: If the cycle number cannot be parsed as an integer.
            IndexError: If the line format is unexpected.
        """
        cycle_str = line.split("Cycle ")[1].split()[0]
        cycle = int(cycle_str.strip(":"))
        return cycle

    def process_line(self, line: str):
        """
        Process a single cache log line to update lifetime tracking.

        Parses the line to identify L1 or L2 cache accesses, address, cycle,
        status (hit/miss), and operation type (load/store). Updates the internal
        lifetime tracking structures (`l1_lifetimes`, `l2_lifetimes`,
        `l1_current_lifetime_index`, `l2_current_lifetime_index`,
        `l1_most_recent_read`, `l2_most_recent_read`) based on the access and
        configured cache policies. Also updates read/write counters.

        Args:
            line (str): The cache log line to process.

        Returns:
            None: Modifies internal state.
        """
        # Process L1 cache lines
        # GPGPU-Sim Cycle 11097: Load instr from L1D cache at SM 0 bank 3 addr 2d61c4e0 status 2
        if "L1D cache at SM" in line:
            # Get the number after "status" to determine if it's a hit or miss
            status = int(line.split("status ")[1].split()[0])
            if status >= 3:
                return
            # Get the cycle number
            cycle = int(line.split("Cycle ")[1].split()[0].strip(":"))
            # Get the address after "addr" and convert to decimal int
            address = int(line.split("addr ")[1].split()[0], 16)

            # look up the index in the three lifetime lists
            index = self.l1_current_lifetime_index.get(address, None)

            l1_write = "Store" in line
            l1_read = "Load" in line

            # End the lifetime of the cache line
            if (status == 2 or l1_write) and index is not None:
                start = self.l1_lifetimes[index].start
                # If an active lifetime exists, end it using the latest read
                last_read = self.l1_most_recent_read.get(address, start)
                self.l1_lifetimes[index].end = last_read if last_read >= start else None

            # Decide if we need to create a new lifetime entry:
            # - For a miss (status==2):
            #   * If there is no active entry, create one. If NO_WRITE_ALLOCATE, only create one if this is not a store.
            #   * Otherwise, always create a new entry.
            # - For a store hit:
            #   * Create a new entry
            # Determine whether to create a new lifetime entry in a single expression:
            new_entry = (
                # Cache miss
                (status == 2 and
                 # cold-start miss
                 (index is not None or
                  # Start lifetime on read or write as determined by write allocation policy
                  (self.l1_write_allocation == WriteAllocation.WRITE_ALLOCATE or l1_read)))
                # Cache hit and write to existing entry
                or (l1_write and index is not None))

            # If a new lifetime entry is needed, create it.
            if new_entry:
                new_lt = LifetimeType(address, cycle, None)
                self.l1_lifetimes.append(new_lt)
                self.l1_current_lifetime_index[address] = len(
                    self.l1_lifetimes) - 1

            # Process the instruction type
            if l1_write:
                self.l1_write_count += 1
                if cycle not in self.l1_write_cycles:
                    self.l1_write_cycles.append(cycle)
            elif l1_read:
                self.l1_read_count += 1
                # store the most recent read if this is a hit
                if status == 0:
                    self.l1_most_recent_read[address] = cycle
                if cycle not in self.l1_read_cycles:
                    self.l1_read_cycles.append(cycle)
            else:
                print(f"Warning: Unknown L1D instruction type: {line}")
                return

        # Process L2 cache lines
        elif "L2 Address" in line:
            # GPGPU-Sim Cycle 12969: MEMORY_SUBPARTITION_UNIT -  2 - Store Request to L2 Address=71082d62bb60, status=0
            status = int(line.split("status=")[1].split()[0])
            if status >= 3:
                return
            cycle = int(line.split("Cycle ")[1].split()[0].strip(":"))
            address = int(line.split("Address=")[1].split(",")[0], 16)
            # Get the bank after MEMORY_SUBPARTITION_UNIT
            bank = int(line.split("MEMORY_SUBPARTITION_UNIT - ")
                       [1].split(" - ")[0].strip())
            # if bank != 0:
            #     return

            # look up the index in the three lifetime lists
            index = self.l2_current_lifetime_index.get(address, None)

            l2_write = "Store" in line
            l2_read = "Load" in line

            # End lifetime if needed
            if (status == 2 or l2_write) and index is not None:
                start = self.l2_lifetimes[index].start
                # If an active lifetime exists, end it using the latest read
                last_read = self.l2_most_recent_read.get(address, start)
                self.l2_lifetimes[index].end = last_read if last_read >= start else None
            # Decide if we need to create a new lifetime entry:
            # - For a miss (status==2):
            #   * If there is no active entry, create one. If NO_WRITE_ALLOCATE, only create one if this is not a store.
            #   * Otherwise, always create a new entry.
            # - For a store hit:
            #   * Create a new entry
            # Determine whether to create a new lifetime entry in a single expression:
            new_entry = (
                # Cache miss
                (status == 2 and
                    # cold-start miss
                    (index is not None or
                     # Start lifetime on read or write as determined by write allocation policy
                     (self.l2_write_allocation == WriteAllocation.WRITE_ALLOCATE or l2_read)))
                # Cache hit and write to existing entry
                or (l2_write and index is not None))
            # If a new lifetime entry is needed, create it.
            if new_entry:
                new_lt = LifetimeType(address, cycle, None)
                self.l2_lifetimes.append(new_lt)
                self.l2_current_lifetime_index[address] = len(
                    self.l2_lifetimes) - 1

            # Process the instruction type
            if l2_write:
                self.l2_write_count += 1
                if cycle not in self.l2_write_cycles:
                    self.l2_write_cycles.append(cycle)
            elif l2_read:
                self.l2_read_count += 1
                if status == 0:
                    self.l2_most_recent_read[address] = cycle
                if cycle not in self.l2_read_cycles:
                    self.l2_read_cycles.append(cycle)
            else:
                print(f"Warning: Unknown L2 instruction type: {line}")
                return

    def parse_log_file(self) -> list:
        """
        Parse all log lines for the kernel and finalize lifetime calculations.

        Iterates through `self.log_lines`, calling `process_line` for each.
        After processing all lines, it finalizes any remaining active lifetimes
        using the `l1_most_recent_read` and `l2_most_recent_read` dictionaries.
        Calculates lifetime durations in cycles and nanoseconds, storing them in
        `l1_lifetime_cycles`, `l1_lifetime_ns`, etc. Updates final counts for
        unique addresses and zero/incomplete lifetimes.

        Returns:
            list: A list containing the state needed to continue parsing for the
                  next kernel: `[l1_lifetimes_incomplete, l2_lifetimes_incomplete,
                  l1_most_recent_read, l2_most_recent_read]`.
                  `l1_lifetimes_incomplete` and `l2_lifetimes_incomplete` are lists
                  of `LifetimeType` objects whose `end` cycle is still None.
        """

        print(len(self.l1_lifetimes), len(self.l2_lifetimes))

        line_count = 0
        for line in self.log_lines:
            if line_count % 10000 == 0:
                print(
                    f"\tProcessing line {line_count} of {len(self.log_lines)}")
            self.process_line(line)
            line_count += 1

        # Finalize L1 lifetime entries
        valid_l1 = []
        self.l1_zero_count = 0
        for index, lt in enumerate(self.l1_lifetimes):
            if lt.end is not None:
                if lt.end > lt.start:
                    valid_l1.append(lt)
                elif lt.end == lt.start:
                    self.l1_zero_count += 1
            elif self.l1_most_recent_read.get(lt.address) is not None:
                lt.end = self.l1_most_recent_read[lt.address]
                if lt.end > lt.start:
                    valid_l1.append(lt)
                elif lt.end == lt.start:
                    self.l1_zero_count += 1

        self.l1_lifetime_cycles = np.array(
            [lt.calculate_lifetime() for lt in valid_l1])
        # Convert to nanoseconds
        self.l1_lifetime_ns = self.CYCLE_TIME * self.l1_lifetime_cycles

        # Finalize L2 lifetime entries
        valid_l2 = []
        self.l2_zero_count = 0
        for lt in self.l2_lifetimes:
            if lt.end is not None:
                if lt.end > lt.start:
                    valid_l2.append(lt)
                elif lt.end == lt.start:
                    self.l2_zero_count += 1
            elif self.l2_most_recent_read.get(lt.address) is not None:
                lt.end = self.l2_most_recent_read[lt.address]
                if lt.end > lt.start:
                    valid_l2.append(lt)
                elif lt.end == lt.start:
                    self.l2_zero_count += 1

        self.l2_lifetime_cycles = np.array(
            [lt.calculate_lifetime() for lt in valid_l2])
        # Convert to nanoseconds
        self.l2_lifetime_ns = self.CYCLE_TIME * self.l2_lifetime_cycles

        # Update read/write counters and unique addresses
        self.l1_read_cycle_count = len(self.l1_read_cycles)
        self.l1_write_cycle_count = len(self.l1_write_cycles)
        self.l2_read_cycle_count = len(self.l2_read_cycles)
        self.l2_write_cycle_count = len(self.l2_write_cycles)
        self.l1_unique_addrs = len({lt.address for lt in self.l1_lifetimes})
        self.l2_unique_addrs = len({lt.address for lt in self.l2_lifetimes})

        l1_lifetimes_export = [
            lt for lt in self.l1_lifetimes if lt.end is None]
        l2_lifetimes_export = [
            lt for lt in self.l2_lifetimes if lt.end is None]
        self.l1_zero_count += len(l1_lifetimes_export)
        self.l2_zero_count += len(l2_lifetimes_export)
        self.l1_lifetimes = valid_l1
        self.l2_lifetimes = valid_l2
        self.l1_lifetimes_count = len(self.l1_lifetimes)
        self.l2_lifetimes_count = len(self.l2_lifetimes)

        print(
            f"Kernel {self.kernel_name} (ID: {self.kernel_id}): Processed {len(self.log_lines)} lines."
        )
        print(
            f"Built L1 Lifetime DataFrame with {len(self.l1_lifetime_cycles)} entries."
        )
        print(
            f"Built L2 Lifetime DataFrame with {len(self.l2_lifetime_cycles)} entries."
        )
        print(
            f"Exporting {len(l1_lifetimes_export)} L1 lifetimes and {len(l2_lifetimes_export)} L2 lifetimes.")

        return [
            l1_lifetimes_export,
            l2_lifetimes_export,
            self.l1_most_recent_read,
            self.l2_most_recent_read
        ]

    def get_instruction_stats(self):
        """
        Calculate instruction frequencies and cache utilization statistics.

        Computes L1/L2 load/store frequencies (in MHz) based on the number of
        unique cycles with corresponding operations and the total simulation cycles
        for the kernel. Also calculates overall load/store frequencies and
        L1/L2 cache utilization based on unique addresses accessed.

        Returns:
            dict: A dictionary containing various statistics:
                - 'kernel_name', 'kernel_id'
                - 'l1_load_count', 'l1_store_count': Total L1 operations.
                - 'l1_read_cycles', 'l1_write_cycles': Unique cycles with L1 ops.
                - 'l1_load_frequency', 'l1_store_frequency': Frequencies in MHz.
                - 'l2_load_count', 'l2_store_count': Total L2 operations.
                - 'l2_read_cycles', 'l2_write_cycles': Unique cycles with L2 ops.
                - 'l2_load_frequency', 'l2_store_frequency': Frequencies in MHz.
                - 'l1_unique_addrs', 'l2_unique_addrs': Unique addresses accessed.
                - 'l1_utilization', 'l2_utilization': Cache utilization ratios.
                - 'load_count', 'store_count': Total unique cycles with loads/stores.
                - 'load_frequency', 'store_frequency': Overall frequencies in MHz.
                - 'l1_zero_count', 'l2_zero_count': Counts of zero/incomplete lifetimes.
                - 'l1_lifetimes_count', 'l2_lifetimes_count': Counts of valid lifetimes.
        """
        if self.sim_cycles > 0:
            l1_load_freq = self.GPU_FREQ * self.l1_read_cycle_count / self.sim_cycles
            l1_store_freq = self.GPU_FREQ * self.l1_write_cycle_count / self.sim_cycles
            l2_load_freq = self.GPU_FREQ * self.l2_read_cycle_count / self.sim_cycles
            l2_store_freq = self.GPU_FREQ * self.l2_write_cycle_count / self.sim_cycles
            # Get the union between the L1 and L2 read cycle sets
            load_cycles = set(self.l1_read_cycles).union(
                set(self.l2_read_cycles))
            # Get the union between the L1 and L2 write cycle sets
            store_cycles = set(self.l1_write_cycles).union(
                set(self.l2_write_cycles))
            load_freq = self.GPU_FREQ * len(load_cycles) / self.sim_cycles
            store_freq = self.GPU_FREQ * len(store_cycles) / self.sim_cycles
        else:
            l1_load_freq = 0
            l1_store_freq = 0
            l2_load_freq = 0
            l2_store_freq = 0
            load_freq = 0
            store_freq = 0

        return {
            'kernel_name': self.kernel_name,
            'kernel_id': self.kernel_id,
            # 'l1_load_count': self.l1_read_cycle_count,
            # 'l1_store_count': self.l1_write_cycle_count,
            'l1_load_count': self.l1_read_count,
            'l1_store_count': self.l1_write_count,
            'l1_read_cycles': self.l1_read_cycle_count,
            'l1_write_cycles': self.l1_write_cycle_count,
            'l1_load_frequency': l1_load_freq,
            'l1_store_frequency': l1_store_freq,
            # 'l2_load_count': self.l2_read_cycle_count,
            # 'l2_store_count': self.l2_write_cycle_count,
            'l2_load_count': self.l2_read_count,
            'l2_store_count': self.l2_write_count,
            'l2_read_cycles': self.l2_read_cycle_count,
            'l2_write_cycles': self.l2_write_cycle_count,
            'l2_load_frequency': l2_load_freq,
            'l2_store_frequency': l2_store_freq,
            "l1_unique_addrs": self.l1_unique_addrs,
            "l2_unique_addrs": self.l2_unique_addrs,
            "l1_utilization": self.l1_unique_addrs / self.l1_cache_lines,
            "l2_utilization": self.l2_unique_addrs / self.l2_cache_lines,
            'load_count': self.l1_read_cycle_count + self.l2_read_cycle_count,
            'store_count': self.l1_write_cycle_count + self.l2_write_cycle_count,
            'load_frequency': load_freq,
            'store_frequency': store_freq,
            'l1_zero_count': self.l1_zero_count,
            'l2_zero_count': self.l2_zero_count,
            'l1_lifetimes_count': self.l1_lifetimes_count,
            'l2_lifetimes_count': self.l2_lifetimes_count,
        }

    def fine_grained_df(self):
        """
        Create DataFrames containing fine-grained lifetime data for L1 and L2 caches.

        Generates two pandas DataFrames, one for L1 and one for L2, containing
        individual cache line lifetime entries. Each row represents a completed
        lifetime instance.

        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: A tuple containing:
                - l1_df: DataFrame with columns 'kernel_id', 'address' (hex),
                         'lifetime_cycles', 'lifetime_ns'.
                - l2_df: DataFrame with columns 'kernel_id', 'address' (hex),
                         'lifetime_cycles', 'lifetime_ns'.
        """
        # Use valid lifetimes computed in parse_log_file
        min_l1_len = len(self.l1_lifetime_cycles)
        min_l2_len = len(self.l2_lifetime_cycles)
        l1_addresses = [hex(int(lt.address)) for lt in self.l1_lifetimes]
        l1_df = pd.DataFrame({
            "kernel_id": self.kernel_id,
            "address": l1_addresses[:min_l1_len],
            "lifetime_cycles": self.l1_lifetime_cycles[:min_l1_len],
            "lifetime_ns": self.l1_lifetime_ns[:min_l1_len]
        })
        l2_addresses = [hex(int(lt.address)) for lt in self.l2_lifetimes]
        l2_df = pd.DataFrame({
            "kernel_id": self.kernel_id,
            "address": l2_addresses[:min_l2_len],
            "lifetime_cycles": self.l2_lifetime_cycles[:min_l2_len],
            "lifetime_ns": self.l2_lifetime_ns[:min_l2_len]
        })
        return l1_df, l2_df

    def coarse_grained_dict(self):
        """
        Generate a dictionary containing coarse-grained, kernel-level statistics.

        Aggregates lifetime data (mean, median, 90th percentile, max) and combines
        it with instruction statistics from `get_instruction_stats()` and cache
        configuration details into a single dictionary summarizing the kernel's behavior.

        Returns:
            dict: A dictionary containing aggregated statistics for the kernel,
                  including lifetime metrics (mean, median, etc. in microseconds),
                  instruction counts and frequencies, utilization, cache configuration,
                  and lifetime counts. Keys match the column names used for the
                  coarse-grained CSV output.
        """
        # Check if lifetime data is empty
        if len(self.l1_lifetime_ns) == 0:
            l1_mean, l1_median, l1_90, l1_max = 0, 0, 0, 0
        else:
            l1_mean = np.mean(self.l1_lifetime_ns)
            l1_median = np.median(self.l1_lifetime_ns)
            l1_90 = np.percentile(self.l1_lifetime_ns, 90)
            l1_max = np.max(self.l1_lifetime_ns)
        if len(self.l2_lifetime_ns) == 0:
            l2_mean, l2_median, l2_90, l2_max = 0, 0, 0, 0
        else:
            l2_mean = np.mean(self.l2_lifetime_ns)
            l2_median = np.median(self.l2_lifetime_ns)
            l2_90 = np.percentile(self.l2_lifetime_ns, 90)
            l2_max = np.max(self.l2_lifetime_ns)
        stats = self.get_instruction_stats()
        return {
            "Kernel ID": self.kernel_id,
            "Mangled Names": self.kernel_name,
            "L1 Lifetime": l1_mean / 1e3,
            "L1 Lifetime Median": l1_median / 1e3,
            "L1 Lifetime 90%-tile": l1_90 / 1e3,
            "L1 Lifetime Max": l1_max / 1e3,
            "L2 Lifetime": l2_mean / 1e3,
            "L2 Lifetime Median": l2_median / 1e3,
            "L2 Lifetime 90%-tile": l2_90 / 1e3,
            "L2 Lifetime Max": l2_max / 1e3,
            "L1 Read Count": stats["l1_load_count"],
            "L1 Read Cycles": stats["l1_read_cycles"],
            "L1 Write Count": stats["l1_store_count"],
            "L1 Write Cycles": stats["l1_write_cycles"],
            "L2 Read Count": stats["l2_load_count"],
            "L2 Read Cycles": stats["l2_read_cycles"],
            "L2 Write Count": stats["l2_store_count"],
            "L2 Write Cycles": stats["l2_write_cycles"],
            "L1 Zero Count": stats["l1_zero_count"],
            "L2 Zero Count": stats["l2_zero_count"],
            "L1 Read Frequency": stats["l1_load_frequency"],
            "L1 Write Frequency": stats["l1_store_frequency"],
            "L2 Read Frequency": stats["l2_load_frequency"],
            "L2 Write Frequency": stats["l2_store_frequency"],
            "L1 Utilization": stats["l1_utilization"],
            "L1 Size": self.l1_size,
            "L1 Unique Addresses": stats["l1_unique_addrs"],
            "L2 Utilization": stats["l2_utilization"],
            "L2 Size": self.l2_size,
            "L2 Unique Addresses": stats["l2_unique_addrs"],
            "Total Read Frequency": stats["load_frequency"],
            "Total Write Frequency": stats["store_frequency"],
            "Total Cycles": self.sim_cycles,
            "L1 Write Policy": self.l1_write_policy.name,
            "L1 Write Allocation": self.l1_write_allocation.name,
            "L2 Write Policy": self.l2_write_policy.name,
            "L2 Write Allocation": self.l2_write_allocation.name,
            "L1 Lifetime Count": self.l1_lifetimes_count,
            "L2 Lifetime Count": self.l2_lifetimes_count,
        }

    def import_cache_states(self, cache_states):
        """
        Import cache state from the previous kernel to continue lifetime tracking.

        Takes the state returned by `parse_log_file` from the previously processed
        kernel and initializes the current parser instance with it. This allows
        lifetimes spanning across kernel boundaries to be tracked correctly.

        Args:
            cache_states (list): The list returned by `parse_log_file` containing
                                 incomplete lifetimes and most recent read dictionaries.
                                 `[l1_lifetimes_incomplete, l2_lifetimes_incomplete,
                                 l1_most_recent_read, l2_most_recent_read]`.

        Returns:
            None: Updates internal state (`l1_lifetimes`, `l2_lifetimes`,
                  `l1_most_recent_read`, `l2_most_recent_read`,
                  `l1_current_lifetime_index`, `l2_current_lifetime_index`).
        """
        # Unpack the cache states
        l1_lifetimes, l2_lifetimes, self.l1_most_recent_read, self.l2_most_recent_read = cache_states
        # Assign the lifetimes to the class variables
        self.l1_lifetimes = l1_lifetimes
        self.l2_lifetimes = l2_lifetimes
        # print length of the lifetimes
        print(
            f"Importing {len(self.l1_lifetimes)} L1 lifetimes and {len(self.l2_lifetimes)} L2 lifetimes.")
        # Rebuild the current lifetime index dictionaries
        # Find the last index for each address
        self.l1_current_lifetime_index = {}
        for i, lt in enumerate(self.l1_lifetimes):
            self.l1_current_lifetime_index[lt.address] = i
        self.l2_current_lifetime_index = {}
        for i, lt in enumerate(self.l2_lifetimes):
            self.l2_current_lifetime_index[lt.address] = i


def run_parser(log_file_path: str, log_file_base: str, config_file_path: str):
    """
    Main function to run the simulation log parsing process for all kernels.

    Reads the grouped kernel data using `read_cache_log`, iterates through each
    kernel, creates a `SimulationParser` instance, imports state from the previous
    kernel (if any), parses the current kernel's logs, and collects both
    fine-grained (per-lifetime) and coarse-grained (per-kernel) statistics.
    Finally, saves the aggregated statistics to CSV files using Dask DataFrames.

    Args:
        log_file_path (str): Path to the directory containing the log files.
        log_file_base (str): Base name of the log files (e.g., "program_timestamp").
        config_file_path (str): Path to the GPGPU-Sim configuration file used for simulation.

    Returns:
        None: Generates CSV output files:
              - `<log_file_base>.sim.csv` (coarse-grained kernel stats)
              - `<log_file_base>.sim_l1.csv` (fine-grained L1 lifetimes)
              - `<log_file_base>.sim_l2.csv` (fine-grained L2 lifetimes)

    Raises:
        SystemExit: If no kernels are found in the log file.
    """
    groups = read_cache_log(log_file_path, log_file_base)
    kernel_names = read_function_names(log_file_path, log_file_base)
    overall_load = 0
    overall_store = 0
    kernels = []

    print(f"Found {len(groups)} kernels in log file.")
    if len(groups) == 0:
        print("No kernels found in log file. Exiting.")
        sys.exit(1)

    coarse_grain_stats = []
    l1_fine_grain_df = pd.DataFrame()
    l2_fine_grain_df = pd.DataFrame()

    cache_state = None
    print(config_file_path)

    for kernel in groups:
        kernel_id = kernel["kernel_id"]
        kernel_name = kernel_names.get(kernel_id, kernel["kernel_name"])
        print(
            f"Processing kernel {kernel_name} (ID: {kernel_id}) with {len(kernel['lines'])} lines.")
        try:
            parser_instance = SimulationParser(
                kernel, log_file_path, log_file_base, kernel_name, config_file_path)
        except Exception as e:
            print(f"Error parsing kernel {kernel_name} (ID: {kernel_id}): {e}")
            continue
        if cache_state is not None:
            parser_instance.import_cache_states(cache_state)
        cache_state = parser_instance.parse_log_file()
        l1_df, l2_df = parser_instance.fine_grained_df()
        # Concatenate the fine-grained dataframes
        l1_fine_grain_df = pd.concat([l1_fine_grain_df, l1_df])
        l2_fine_grain_df = pd.concat([l2_fine_grain_df, l2_df])
        coarse_grain_stats.append(parser_instance.coarse_grained_dict())

    coarse_grain_df = pd.DataFrame(coarse_grain_stats)
    coarse_csv = os.path.join(log_file_path, f"{log_file_base}.sim.csv")

    # coarse_grain_df.to_csv(coarse_csv, index=False)
    # before turning into a Dask dataframe, cast any StringDtype columns to object
    # coarse_dd = dd.from_pandas(coarse_grain_df, npartitions=32)
    # coarse_dd.to_csv(coarse_csv, index=False, single_file=True)
    coarse_grain_df.to_csv(coarse_csv, index=False)
    print(f"Coarse-grained CSV file for all kernels saved to: {log_file_path}")
    l1_csv = os.path.join(log_file_path, f"{log_file_base}.sim_l1.csv")
    l2_csv = os.path.join(log_file_path, f"{log_file_base}.sim_l2.csv")

    # l1_dd = dd.from_pandas(l1_fine_grain_df, npartitions=32)
    # l2_dd = dd.from_pandas(l2_fine_grain_df, npartitions=32)
    # l1_dd.to_csv(l1_csv, index=False, single_file=True)
    # l2_dd.to_csv(l2_csv, index=False, single_file=True)
    l1_fine_grain_df.to_csv(l1_csv, index=False)
    l2_fine_grain_df.to_csv(l2_csv, index=False)
    print(f"Fine-grained CSV files for all kernels saved to: {log_file_path}")
    print("All kernels processed successfully.")


if __name__ == "__main__":
    # Warning: This does not work if log_file_base contains a dot (.)
    parser = argparse.ArgumentParser(
        description="Parse cache log files."
    )
    parser.add_argument("log_file", type=str, help="The log file to be parsed")
    args = parser.parse_args()
    log_file_base = os.path.basename(args.log_file).split(".")[0]
    log_file_path = os.path.dirname(args.log_file)
    print(f"Reading log file: {log_file_base} from {log_file_path}")
    run_parser(log_file_path, log_file_base)
