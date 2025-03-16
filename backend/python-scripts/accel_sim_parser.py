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
Module for parsing simulation logs and generating cache lifetime statistics.

This module contains functions and a class to process simulation trace logs,
plot histogram data, and generate CSV reports from outputs of Accel-Sim.

TODO: 
- Define cache policies
- Define data lifetime calculation for different cache policies
- Implement data lifetime calculation
- Implement dynamic configuration of GPGPU-Sim based on CLI parameters
- Stretch goal: pull new Accel-Sim features into the code -- specifically Lovelace and Hopper GPU configurations
"""

import os
import sys
import time
import enum
import re
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
# matplotlib.use('TkAgg')


# Cache policy enums
class WriteAllocation(enum.Enum):
    """Cache write allocation policies."""
    WRITE_ALLOCATE = 1
    NO_WRITE_ALLOCATE = 2

class WritePolicy(enum.Enum):
    """Cache write policies."""
    WRITE_BACK = 1
    WRITE_THROUGH = 2

def find_and_append(kernels, current_index, key, line, dtype=int):
    # if "gpu_sim_cycle" in line:
    #     m = re.search(r"gpu_sim_cycle = (\d+)", line)
    #     if m:
    #         kernels[current_index]["gpu_sim_cycle"] = int(m.group(1))
    if key in line:
        num = dtype(line.split("=")[1].strip())
        kernels[current_index][key] = num


def convert_size(size_str: str) -> int:
    """Convert a size string to an integer."""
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
    """Read all lines from the log file and group them by kernel name and ID."""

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
            m = re.search(r"launching kernel name: (\S+) uid: (\d+)", line)
            if m:
                current_index += 1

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


def get_cache_policy(line: str) -> tuple:
    """
    Extract cache write policy and allocation policy from a GPGPU-Sim configuration line.
    
    Parses a line from the GPGPU-Sim configuration file to determine the cache's
    write policy (write-back or write-through) and write allocation policy
    (write-allocate or no-write-allocate) based on specific position markers.
    
    Args:
        line (str): A configuration line in GPGPU-Sim format, expected to have format like:
            -gpgpu_cache:dl1 <sector?>:<nsets>:<bsize>:<assoc>,<rep>:<wr>:<alloc>:<wr_alloc>:<set_index_fn>,<mshr>:<N>:<merge>,<mq>:**<fifo_entry>
    
    Returns:
        tuple: A tuple containing (write_policy, write_allocation) where:
            - write_policy is a WritePolicy enum value (WRITE_BACK or WRITE_THROUGH)
            - write_allocation is a WriteAllocation enum value (WRITE_ALLOCATE or NO_WRITE_ALLOCATE)
    
    Example:
        >>> get_cache_policy("-gpgpu_cache:dl1 S:4:128:256,L:T:m:L:L,A:384:48,16:0,32")
        (WritePolicy.WRITE_THROUGH, WriteAllocation.WRITE_ALLOCATE)
    """
    line = line.split(" ")[1]
    # split by colon
    parts = line.split(":")
    # get the parts corresponding to wr and wr_alloc
    wr = parts[4]
    wr_alloc = parts[6]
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
    def __init__(self, kernel: dict, log_file_path: str, log_file_base: str):
        # Constants
        # Lovelace GPU has frequency of 2235
        self.GPU_FREQ = int(os.getenv('GPU_FREQ', 2235))
        # Time in ns for one cycle
        self.CYCLE_TIME = 1e9 / (self.GPU_FREQ * 1e6)

        self.log_path = log_file_path
        self.log_file = log_file_base

        # Kernel identifiers
        self.kernel_name = kernel["kernel_name"]
        self.kernel_id = kernel["kernel_id"]
        self.sim_cycles = kernel["gpu_sim_cycle"]
        self.sim_insn = kernel["gpu_sim_insn"]
        self.ipc = kernel["gpu_ipc"]
        self.total_sim_cycles = kernel["gpu_tot_sim_cycle"]
        self.total_sim_insn = kernel["gpu_tot_sim_insn"]

        # Log lines for this kernel
        self.log_lines = kernel["lines"]

        # Data structures for cache lifetimes
        self.l1_size = kernel.get("l1_config", 128 * 1024)
        self.l2_size = convert_size(os.getenv('L2_SIZE', "50MB"))
        self.sector_size = 32
        self.l1_cache_lines = self.l1_size / self.sector_size
        self.l2_cache_lines = self.l2_size / self.sector_size
        self.l1_cache_dict = {}
        self.l2_cache_dict = {}
        self.l1_lifetime_addresses = []
        self.l1_lifetime_cycles = []
        self.l1_lifetime_ns = np.array([], dtype=np.float64)
        self.l2_lifetime_addresses = []
        self.l2_lifetime_cycles = []
        self.l2_lifetime_ns = np.array([], dtype=np.float64)

        # Counters for instructions
        self.l1_load_count = 0
        self.l1_store_count = 0
        self.l2_load_count = 0
        self.l2_store_count = 0
        self.l1_unique_addrs = 0
        self.l2_unique_addrs = 0
        
        # Cache configurations
        l1_config, l2_config = read_config_file()
        self.l1_write_policy = l1_config["write_policy"]
        self.l1_write_allocation = l1_config["write_allocation"]
        self.l2_write_policy = l2_config["write_policy"]
        self.l2_write_allocation = l2_config["write_allocation"]

    def process_cycle(self, line: str) -> int:
        cycle_str = line.split("Cycle ")[1].split()[0]
        cycle = int(cycle_str.strip(":"))
        return cycle

    def process_line(self, line: str):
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

            if status == 2:  # Miss
                # Look up the address in the cache dictionary
                if address not in self.l1_cache_dict:
                    # Create a new entry with the current cycle and None for the end cycle
                    self.l1_cache_dict[address] = [cycle, None]
                    self.l1_unique_addrs += 1
                else:
                    # If the end cycle is not None, calculate the lifetime and append to the list
                    if self.l1_cache_dict[address][1] is not None:
                        self.l1_lifetime_cycles.append(
                            self.l1_cache_dict[address][1] - self.l1_cache_dict[address][0])
                        self.l1_lifetime_addresses.append(address)
                        # Reset the end cycle to None
                        self.l1_cache_dict[address][1] = None
                    # Update the start cycle to the current cycle
                    self.l1_cache_dict[address][0] = cycle

            else:  # Hit
                if address not in self.l1_cache_dict:
                    self.l1_cache_dict[address] = [0, cycle]
                    self.l1_unique_addrs += 1
                else:
                    self.l1_cache_dict[address][1] = cycle

            # Process the instruction type
            if "Store" in line:
                self.l1_store_count += 1
            elif "Load" in line:
                self.l1_load_count += 1

        # Process L2 cache lines
        elif "L2 Address" in line:
            # GPGPU-Sim Cycle 12969: MEMORY_SUBPARTITION_UNIT -  2 - Store Request to L2 Address=71082d62bb60, status=0
            status = int(line.split("status=")[1].split()[0])
            if status >= 3:
                return
            cycle = int(line.split("Cycle ")[1].split()[0].strip(":"))
            address = int(line.split("Address=")[1].split(",")[0], 16)
            bank = int(line.split("MEMORY_SUBPARTITION_UNIT -")[1].split("-")[0].strip())
            if bank != 0:
                return
            if status == 2:  # Miss
                if address not in self.l2_cache_dict:
                    self.l2_cache_dict[address] = [cycle, None]
                    self.l2_unique_addrs += 1
                else:
                    if self.l2_cache_dict[address][1] is not None:
                        self.l2_lifetime_cycles.append(
                            self.l2_cache_dict[address][1] - self.l2_cache_dict[address][0])
                        self.l2_lifetime_addresses.append(address)
                        self.l2_cache_dict[address][1] = None
                    self.l2_cache_dict[address][0] = cycle
            else:  # Hit
                if address not in self.l2_cache_dict:
                    self.l2_cache_dict[address] = [0, cycle]
                    self.l2_unique_addrs += 1
                else:
                    self.l2_cache_dict[address][1] = cycle

            # Process the instruction type
            if "Load" in line:
                self.l2_load_count += 1
            elif "Store" in line:
                self.l2_store_count += 1

    def parse_log_file(self):
        for line in self.log_lines:
            self.process_line(line)
        # Process any remaining cache entries
        for address, cycles in self.l1_cache_dict.items():
            if cycles[0] is not None and address is not None:
                if cycles[1] is not None and cycles[1] > cycles[0]:
                    self.l1_lifetime_cycles.append(cycles[1] - cycles[0])
                    self.l1_lifetime_addresses.append(address)
                elif self.total_sim_cycles > cycles[0]:
                    self.l1_lifetime_cycles.append(
                        self.total_sim_cycles - cycles[0])
                    self.l1_lifetime_addresses.append(address)
        for address, cycles in self.l2_cache_dict.items():
            if cycles[0] is not None and address is not None:
                if cycles[1] is not None and cycles[1] > cycles[0]:
                    self.l2_lifetime_cycles.append(cycles[1] - cycles[0])
                    self.l2_lifetime_addresses.append(address)
                elif self.total_sim_cycles > cycles[0]:
                    self.l2_lifetime_cycles.append(
                        self.total_sim_cycles - cycles[0])
                    self.l2_lifetime_addresses.append(address)
        self.l1_lifetime_cycles = np.array(self.l1_lifetime_cycles)
        self.l2_lifetime_cycles = np.array(self.l2_lifetime_cycles)
        self.l1_lifetime_ns = self.CYCLE_TIME * self.l1_lifetime_cycles
        self.l2_lifetime_ns = self.CYCLE_TIME * self.l2_lifetime_cycles

        # Consistency check for arrays
        if len(self.l1_lifetime_cycles) != len(self.l1_lifetime_addresses):
            print(
                f"WARNING: L1 lifetime cycles ({len(self.l1_lifetime_cycles)}) and addresses ({len(self.l1_lifetime_addresses)}) arrays have different lengths!")
        if len(self.l2_lifetime_cycles) != len(self.l2_lifetime_addresses):
            print(
                f"WARNING: L2 lifetime cycles ({len(self.l2_lifetime_cycles)}) and addresses ({len(self.l2_lifetime_addresses)}) arrays have different lengths!")

        print(
            f"Kernel {self.kernel_name} (ID: {self.kernel_id}): Processed {len(self.log_lines)} lines."
        )
        print(
            f"Built L1 Lifetime DataFrame with {len(self.l1_lifetime_cycles)} entries."
        )
        print(
            f"Built L2 Lifetime DataFrame with {len(self.l2_lifetime_cycles)} entries."
        )

    def get_instruction_stats(self):
        if self.sim_cycles > 0:
            sim_time = self.sim_cycles * self.CYCLE_TIME
            l1_load_freq = self.l1_load_count / sim_time
            l1_store_freq = self.l1_store_count / sim_time
            l2_load_freq = self.l2_load_count / sim_time
            l2_store_freq = self.l2_store_count / sim_time
            load_freq = (self.l1_load_count + self.l2_load_count) / sim_time
            store_freq = (self.l1_store_count + self.l2_store_count) / sim_time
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
            'l1_load_count': self.l1_load_count,
            'l1_store_count': self.l1_store_count,
            'l1_load_frequency': l1_load_freq,
            'l1_store_frequency': l1_store_freq,
            'l2_load_count': self.l2_load_count,
            'l2_store_count': self.l2_store_count,
            'l2_load_frequency': l2_load_freq,
            'l2_store_frequency': l2_store_freq,
            "l1_unique_addrs": self.l1_unique_addrs,
            "l2_unique_addrs": self.l2_unique_addrs,
            "l1_utilization": self.l1_unique_addrs / self.l1_cache_lines,
            "l2_utilization": self.l2_unique_addrs / self.l2_cache_lines,
            'load_count': self.l1_load_count + self.l2_load_count,
            'store_count': self.l1_store_count + self.l2_store_count,
            'load_frequency': load_freq,
            'store_frequency': store_freq
        }

    def plot_histograms(self, time_unit: bool = True, bins: int = 50):
        base_name = f"{os.path.splitext(self.log_file)[0]}_{self.kernel_id}"
        if time_unit:
            sns.histplot(self.l1_lifetime_ns, bins=bins, kde=True)
            plt.title(f"L1 cache lifetime histogram (Kernel {self.kernel_id})")
            plt.xlabel("Lifetime (ns)")
            plt.ylabel("Density")
            plt.savefig(os.path.join(self.log_path, f"{base_name}.sim_l1.png"))
        else:
            sns.histplot(self.l1_lifetime_cycles, bins=bins, kde=True)
            plt.title(f"L1 cache lifetime histogram (Kernel {self.kernel_id})")
            plt.xlabel("Lifetime (cycles)")
            plt.ylabel("Density")
            plt.savefig(os.path.join(self.log_path,
                        f"{base_name}.sim_l1_cycles.png"))
        plt.clf()
        if time_unit:
            sns.histplot(self.l2_lifetime_ns, bins=bins, kde=True)
            plt.title(f"L2 cache lifetime histogram (Kernel {self.kernel_id})")
            plt.xlabel("Lifetime (ns)")
            plt.ylabel("Density")
            plt.savefig(os.path.join(self.log_path, f"{base_name}.sim_l2.png"))
        else:
            sns.histplot(self.l2_lifetime_cycles, bins=bins, kde=True)
            plt.title(f"L2 cache lifetime histogram (Kernel {self.kernel_id})")
            plt.xlabel("Lifetime (cycles)")
            plt.ylabel("Density")
            plt.savefig(os.path.join(self.log_path,
                        f"{base_name}.sim_l2_cycles.png"))
        plt.clf()
        print(
            f"Histograms for kernel {self.kernel_name} saved to: {self.log_path}")

    def fine_grained_df(self):
        """Dump the cache line-level data to CSV files."""
        # Ensure the arrays have the same length for creating DataFrames
        min_l1_len = min(len(self.l1_lifetime_cycles),
                         len(self.l1_lifetime_addresses))
        min_l2_len = min(len(self.l2_lifetime_cycles),
                         len(self.l2_lifetime_addresses))

        # Create the dataframes with consistent lengths
        l1_df = pd.DataFrame({
            "kernel_id": self.kernel_id,
            "address": self.l1_lifetime_addresses[:min_l1_len],
            "lifetime_cycles": self.l1_lifetime_cycles[:min_l1_len],
            "lifetime_ns": self.l1_lifetime_ns[:min_l1_len]
        })
        l2_df = pd.DataFrame({
            "kernel_id": self.kernel_id,
            "address": self.l2_lifetime_addresses[:min_l2_len],
            "lifetime_cycles": self.l2_lifetime_cycles[:min_l2_len],
            "lifetime_ns": self.l2_lifetime_ns[:min_l2_len]
        })
        return l1_df, l2_df

    def coarse_grained_dict(self):
        """Dump the kernel-level cache lifetime data to CSV files."""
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
            # TODO: Look up unmangled names and function names
            "L1 Lifetime": l1_mean / 1e3,
            "L1 Lifetime Median": l1_median / 1e3,
            "L1 Lifetime 90%-tile": l1_90 / 1e3,
            "L1 Lifetime Max": l1_max / 1e3,
            "L2 Lifetime": l2_mean / 1e3,
            "L2 Lifetime Median": l2_median / 1e3,
            "L2 Lifetime 90%-tile": l2_90 / 1e3,
            "L2 Lifetime Max": l2_max / 1e3,
            "L1 Read Count": stats["l1_load_count"],
            "L1 Write Count": stats["l1_store_count"],
            "L2 Read Count": stats["l2_load_count"],
            "L2 Write Count": stats["l2_store_count"],
            "L1 Read Frequency": stats["l1_load_frequency"] * 1e3,
            "L1 Write Frequency": stats["l1_store_frequency"] * 1e3,
            "L2 Read Frequency": stats["l2_load_frequency"] * 1e3,
            "L2 Write Frequency": stats["l2_store_frequency"] * 1e3,
            "L1 Utilization": stats["l1_utilization"],
            "L1 Size": self.l1_size,
            "L1 Unique Addresses": stats["l1_unique_addrs"],
            "L2 Utilization": stats["l2_utilization"],
            "L2 Size": self.l2_size,
            "L2 Unique Addresses": stats["l2_unique_addrs"],
            "Total Read Frequency": stats["load_frequency"],
            "Total Write Frequency": stats["store_frequency"],
            "Total Cycles": self.sim_cycles,
        }


def run_parser(log_file_path: str, log_file_base: str, histogram: bool = False):
    groups = read_cache_log(log_file_path, log_file_base)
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

    for kernel in groups:
        kernel_name = kernel["kernel_name"]
        kernel_id = kernel["kernel_id"]
        lines = kernel["lines"]
        parser_instance = SimulationParser(
            kernel, log_file_path, log_file_base)
        parser_instance.parse_log_file()
        l1_df, l2_df = parser_instance.fine_grained_df()
        # Concatenate the fine-grained dataframes
        l1_fine_grain_df = pd.concat([l1_fine_grain_df, l1_df])
        l2_fine_grain_df = pd.concat([l2_fine_grain_df, l2_df])
        coarse_grain_stats.append(parser_instance.coarse_grained_dict())
        if histogram:
            parser_instance.plot_histograms()

    coarse_grain_df = pd.DataFrame(coarse_grain_stats)
    coarse_csv = os.path.join(log_file_path, f"{log_file_base}.sim.csv")
    coarse_grain_df.to_csv(coarse_csv, index=False)
    print(f"Coarse-grained CSV file for all kernels saved to: {log_file_path}")
    l1_csv = os.path.join(log_file_path, f"{log_file_base}.sim_l1.csv")
    l2_csv = os.path.join(log_file_path, f"{log_file_base}.sim_l2.csv")
    l1_fine_grain_df.to_csv(l1_csv, index=False, float_format='%.2f')
    l2_fine_grain_df.to_csv(l2_csv, index=False, float_format='%.2f')
    print(f"Fine-grained CSV files for all kernels saved to: {log_file_path}")
    print("All kernels processed successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Parse cache log files and generate lifetime histograms."
    )
    parser.add_argument("log_file", type=str, help="The log file to be parsed")
    parser.add_argument(
        "--histogram",
        help="Plot histograms of the simulation results",
        action="store_true",
        default=False
    )
    args = parser.parse_args()
    log_file_base = os.path.basename(args.log_file).split(".")[0]
    log_file_path = os.path.dirname(args.log_file)
    print(f"Reading log file: {log_file_base} from {log_file_path}")
    run_parser(log_file_path, log_file_base, args.histogram)
