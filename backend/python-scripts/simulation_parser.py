#!/usr/bin/env python3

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

import sys
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
# matplotlib.use('TkAgg')
import seaborn as sns
import argparse
import re


def group_log_by_kernel(log_file_path: str):
    """Read all lines from the log file and group them by kernel name and ID."""
    with open(log_file_path, 'r') as f:
        lines = f.readlines()
    # groups = {}
    groups = []
    # current_key = None
    current_index = -1
    for line in lines:
        if "launching kernel name" in line:
            m = re.search(r"launching kernel name: (\S+) uid: (\d+)", line)
            if m:
                current_index += 1
                print(f"Found kernel: {m.group(1)} (ID: {m.group(2)})")
                groups.append({
                    "kernel_name": m.group(1),
                    "kernel_id": m.group(2),
                    "lines": []
                })
        else:
            if current_index >= 0:
                groups[current_index]["lines"].append(line)
    return groups


class SimulationParser:
    def __init__(self, kernel_name: str, kernel_id: str, log_lines: list, log_file_full: str):
        # Constants
        self.GPU_FREQ = 2235  # Freq in MHz for Ada Lovelace GPUs
        # Time in ns for one cycle
        self.CYCLE_TIME = 1e9 / (self.GPU_FREQ * 1e6)
        # Determine log path
        if 'PROJECT_ROOT' in os.environ:
            self.LOG_PATH = os.path.join(os.environ['PROJECT_ROOT'], 'logs')
        else:
            raise ValueError("PROJECT_ROOT environment variable not set.")
        base_log = os.path.basename(log_file_full)
        parent_dir = os.path.dirname(log_file_full)
        if parent_dir:
            self.LOG_PATH = parent_dir
        self.log_file = base_log

        # Kernel identifiers
        self.kernel_name = kernel_name
        self.kernel_id = kernel_id

        # Log lines for this kernel
        self.log_lines = log_lines

        # Data structures for cache lifetimes
        self.l1_cache_dict = {}
        self.l2_cache_dict = {}
        self.l1_lifetime_cycles = []
        self.l1_lifetime_ns = np.array([], dtype=np.float64)
        self.l2_lifetime_cycles = []
        self.l2_lifetime_ns = np.array([], dtype=np.float64)

        # Counters for instructions
        # TODO: separate L1 and L2 counts
        self.l1_load_count = 0
        self.l1_store_count = 0
        self.l2_load_count = 0
        self.l2_store_count = 0

    def process_cycle(self, line: str) -> int:
        cycle_str = line.split("Cycle ")[1].split()[0]
        cycle = int(cycle_str.strip(":"))
        return cycle

    def process_line(self, line: str):
        # Process L1 cache lines
        if "L1D cache at SM" in line:
            status = int(line.split("status ")[1].split()[0])
            if status >= 3:
                return
            cycle = self.process_cycle(line)
            address = int(line.split("addr ")[1].split()[0], 16)
            if status == 2:  # Miss
                if address not in self.l1_cache_dict:
                    self.l1_cache_dict[address] = [cycle, None]
                else:
                    if self.l1_cache_dict[address][1] is not None:
                        self.l1_lifetime_cycles.append(
                            self.l1_cache_dict[address][1] - self.l1_cache_dict[address][0])
                        self.l1_cache_dict[address][1] = None
                    self.l1_cache_dict[address][0] = cycle
            else:  # Hit
                if address not in self.l1_cache_dict:
                    self.l1_cache_dict[address] = [0, cycle]
                else:
                    self.l1_cache_dict[address][1] = cycle
            if "Store" in line:
                self.l1_store_count += 1
            elif "Load" in line:
                self.l1_load_count += 1
        # Process L2 cache lines
        elif "L2 Address" in line:
            status = int(line.split("status=")[1].split()[0])
            if status >= 3:
                return
            cycle = self.process_cycle(line)
            address = int(line.split("Address=")[1].split(",")[0], 16)
            if status == 2:  # Miss
                if address not in self.l2_cache_dict:
                    self.l2_cache_dict[address] = [cycle, None]
                else:
                    if self.l2_cache_dict[address][1] is not None:
                        self.l2_lifetime_cycles.append(
                            self.l2_cache_dict[address][1] - self.l2_cache_dict[address][0])
                        self.l2_cache_dict[address][1] = None
                    self.l2_cache_dict[address][0] = cycle
            else:  # Hit
                if address not in self.l2_cache_dict:
                    self.l2_cache_dict[address] = [0, cycle]
                else:
                    self.l2_cache_dict[address][1] = cycle
            if "Load" in line:
                self.l2_load_count += 1
            elif "Store" in line:
                self.l2_store_count += 1

    def parse_log_file(self):
        for line in self.log_lines:
            self.process_line(line)
        # Process any remaining cache entries
        for address, cycles in self.l1_cache_dict.items():
            if cycles[0] is not None and cycles[1] is not None:
                self.l1_lifetime_cycles.append(cycles[1] - cycles[0])
        for address, cycles in self.l2_cache_dict.items():
            if cycles[0] is not None and cycles[1] is not None:
                self.l2_lifetime_cycles.append(cycles[1] - cycles[0])
        self.l1_lifetime_cycles = np.array(self.l1_lifetime_cycles)
        self.l2_lifetime_cycles = np.array(self.l2_lifetime_cycles)
        self.l1_lifetime_ns = self.CYCLE_TIME * self.l1_lifetime_cycles
        self.l2_lifetime_ns = self.CYCLE_TIME * self.l2_lifetime_cycles
        print(
            f"Kernel {self.kernel_name} (ID: {self.kernel_id}): Processed {len(self.log_lines)} lines.")
        print(
            f"Built L1 Lifetime DataFrame with {len(self.l1_lifetime_cycles)} entries.")
        print(
            f"Built L2 Lifetime DataFrame with {len(self.l2_lifetime_cycles)} entries.")

    def get_instruction_stats(self):
        # total = self.load_count + self.store_count
        l1_total = self.l1_load_count + self.l1_store_count
        l2_total = self.l2_load_count + self.l2_store_count
        l1_load_freq = self.l1_load_count / l1_total if l1_total > 0 else 0
        l1_store_freq = self.l1_store_count / l1_total if l1_total > 0 else 0
        l2_load_freq = self.l2_load_count / l2_total if l2_total > 0 else 0
        l2_store_freq = self.l2_store_count / l2_total if l2_total > 0 else 0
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
            'load_count': self.l1_load_count + self.l2_load_count,
            'store_count': self.l1_store_count + self.l2_store_count,
            'load_frequency': (self.l1_load_count + self.l2_load_count) / (l1_total + l2_total) if (l1_total + l2_total) > 0 else 0,
            'store_frequency': (self.l1_store_count + self.l2_store_count) / (l1_total + l2_total) if (l1_total + l2_total) > 0 else 0
        }

    def plot_histograms(self, time_unit: bool = True, bins: int = 50):
        base_name = f"{os.path.splitext(self.log_file)[0]}_{self.kernel_id}"
        if time_unit:
            sns.histplot(self.l1_lifetime_ns, bins=bins, kde=True)
            plt.title(f"L1 cache lifetime histogram (Kernel {self.kernel_id})")
            plt.xlabel("Lifetime (ns)")
            plt.ylabel("Density")
            plt.savefig(os.path.join(self.LOG_PATH,
                        f"{base_name}.l1_lifetime_hist.png"))
        else:
            sns.histplot(self.l1_lifetime_cycles, bins=bins, kde=True)
            plt.title(f"L1 cache lifetime histogram (Kernel {self.kernel_id})")
            plt.xlabel("Lifetime (cycles)")
            plt.ylabel("Density")
            plt.savefig(os.path.join(self.LOG_PATH,
                        f"{base_name}.l1_lifetime_hist_cycles.png"))
        plt.clf()
        if time_unit:
            sns.histplot(self.l2_lifetime_ns, bins=bins, kde=True)
            plt.title(f"L2 cache lifetime histogram (Kernel {self.kernel_id})")
            plt.xlabel("Lifetime (ns)")
            plt.ylabel("Density")
            plt.savefig(os.path.join(self.LOG_PATH,
                        f"{base_name}.l2_lifetime_hist.png"))
        else:
            sns.histplot(self.l2_lifetime_cycles, bins=bins, kde=True)
            plt.title(f"L2 cache lifetime histogram (Kernel {self.kernel_id})")
            plt.xlabel("Lifetime (cycles)")
            plt.ylabel("Density")
            plt.savefig(os.path.join(self.LOG_PATH,
                        f"{base_name}.l2_lifetime_hist_cycles.png"))
        plt.clf()
        print(
            f"Histograms for kernel {self.kernel_name} saved to: {self.LOG_PATH}")

    def to_csv(self):
        base_name = f"{os.path.splitext(self.log_file)[0]}_{self.kernel_name}_{self.kernel_id}"
        l1_df = pd.DataFrame({
            "lifetime_cycles": self.l1_lifetime_cycles,
            "lifetime_ns": self.l1_lifetime_ns
        })
        l2_df = pd.DataFrame({
            "lifetime_cycles": self.l2_lifetime_cycles,
            "lifetime_ns": self.l2_lifetime_ns
        })
        l1_csv = os.path.join(self.LOG_PATH, f"{base_name}.l1_lifetime.csv")
        l2_csv = os.path.join(self.LOG_PATH, f"{base_name}.l2_lifetime.csv")
        l1_df.to_csv(l1_csv, index=False)
        l2_df.to_csv(l2_csv, index=False)
        print(
            f"CSV files for kernel {self.kernel_name} saved to: {self.LOG_PATH}")


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Parse cache log files and generate lifetime histograms.")
    parser.add_argument("log_file", type=str, help="The log file to be parsed")
    parser.add_argument("--histogram", 
                        help="Plot histograms of the simulation results",
                        action="store_true",
                        default=False)
    return parser.parse_args()


def main():
    args = parse_arguments()
    groups = group_log_by_kernel(args.log_file)
    overall_load = 0
    overall_store = 0
    kernels = []

    print(f"Found {len(groups)} kernels in log file.")
    if len(groups) == 0:
        print("No kernels found in log file. Exiting.")
        sys.exit(1)
    
    for kernel in groups:
        kernel_name = kernel["kernel_name"]
        kernel_id = kernel["kernel_id"]
        lines = kernel["lines"]
        parser_instance = SimulationParser(
            kernel_name, kernel_id, lines, args.log_file)
        parser_instance.parse_log_file()
        parser_instance.to_csv()
        if args.histogram:
            parser_instance.plot_histograms()
        stats = parser_instance.get_instruction_stats()
        # print(f"Kernel {stats['kernel_name']} (ID: {stats['kernel_id']}) - Load Count: {stats['load_count']}, Store Count: {stats['store_count']}, Load Frequency: {stats['load_frequency']:.2f}, Store Frequency: {stats['store_frequency']:.2f}")
        print(f"Kernel {stats['kernel_id']} ({stats['kernel_name']}) -" +
              f"L1 Load Frequency: {stats['load_frequency']:.2f}, L1 Store Frequency: {stats['store_frequency']:.2f} " +
              f"L2 Load Frequency: {stats['load_frequency']:.2f}, L2 Store Frequency: {stats['store_frequency']:.2f} "
        )
        overall_load += stats['load_count']
        overall_store += stats['store_count']
        kernels.append(stats)

    total_instr = overall_load + overall_store
    overall_load_freq = overall_load / total_instr if total_instr > 0 else 0
    overall_store_freq = overall_store / total_instr if total_instr > 0 else 0
    print("\nOverall Program Statistics:")
    print(f"Total Load Instructions: {overall_load}")
    print(f"Total Store Instructions: {overall_store}")
    print(f"Overall Load Frequency: {overall_load_freq:.2f}")
    print(f"Overall Store Frequency: {overall_store_freq:.2f}")


if __name__ == "__main__":
    main()
