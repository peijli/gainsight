#!/usr/bin/env python3

# Copyright 2024 Peijing Li and Stanford University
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

class SimulationParser:
    def __init__(self, log_file: str):
        # Constants
        self.GPU_FREQ = 2235  # Freq in MHz for Ada Lovelace GPUs
        self.CYCLE_TIME = 1e9 / (self.GPU_FREQ * 1e6)  # Time in ns for one cycle
        if 'PROJECT_ROOT' in os.environ:
            self.LOG_PATH = os.path.join(os.environ['PROJECT_ROOT'], 'logs')
        else:
            raise ValueError("PROJECT_ROOT environment variable not set.")
        # Use the log file name as the default log path
        base_log = os.path.basename(log_file)
        parent_dir = os.path.dirname(log_file)
        if parent_dir:
            self.LOG_PATH = parent_dir
        self.log_file = base_log
        # Initialize data structures
        self.l1_cache_dict = {}
        self.l2_cache_dict = {}
        self.l1_lifetime_cycles = []
        self.l1_lifetime_ns = np.array([], dtype=np.float64)
        self.l2_lifetime_cycles = []
        self.l2_lifetime_ns = np.array([], dtype=np.float64)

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

    def parse_log_file(self):

        log_file_path = os.path.join(self.LOG_PATH, self.log_file)
        print("Reading from file: %s" % log_file_path)
        with open(log_file_path, 'r') as f:
            counter = 0
            for line in f.readlines():
                self.process_line(line)
                counter += 1
                if counter % 100000 == 0:
                    print("Processed %d lines." % counter)
        # Process the remaining cache entries
        for address, cycles in self.l1_cache_dict.items():
            if cycles[0] is not None and cycles[1] is not None:
                self.l1_lifetime_cycles.append(cycles[1] - cycles[0])
        for address, cycles in self.l2_cache_dict.items():
            if cycles[0] is not None and cycles[1] is not None:
                self.l2_lifetime_cycles.append(cycles[1] - cycles[0])
        # Transform to numpy arrays
        self.l1_lifetime_cycles = np.array(self.l1_lifetime_cycles)
        self.l2_lifetime_cycles = np.array(self.l2_lifetime_cycles)
        self.l1_lifetime_ns = self.CYCLE_TIME * self.l1_lifetime_cycles
        self.l2_lifetime_ns = self.CYCLE_TIME * self.l2_lifetime_cycles
        print("Built L1 Lifetime DataFrame with %d entries." %
            len(self.l1_lifetime_cycles))
        print("Built L2 Lifetime DataFrame with %d entries." %
            len(self.l2_lifetime_cycles))

    def plot_histograms(self, time_unit: bool = True, bins: int = 50):
        base_name = self.log_file.split(".")[0]
        if time_unit:
            sns.histplot(self.l1_lifetime_ns, bins=bins, kde=True)
            plt.title("L1 cache lifetime histogram (%s)" % self.log_file)
            plt.xlabel("Lifetime (ns)")
            plt.ylabel("Density")
            plt.savefig(os.path.join(self.LOG_PATH, f"{base_name}.l1_lifetime_hist.png"))
        else:
            sns.histplot(self.l1_lifetime_cycles, bins=bins, kde=True)
            plt.title("L1 cache lifetime histogram (%s)" % self.log_file)
            plt.xlabel("Lifetime (cycles)")
            plt.ylabel("Density")
            plt.savefig(os.path.join(self.LOG_PATH, f"{base_name}.l1_lifetime_hist_cycles.png"))
        plt.clf()
        if time_unit:
            sns.histplot(self.l2_lifetime_ns, bins=bins, kde=True)
            plt.title("L2 cache lifetime histogram (%s)" % self.log_file)
            plt.xlabel("Lifetime (ns)")
            plt.ylabel("Density")
            plt.savefig(os.path.join(self.LOG_PATH, f"{base_name}.l2_lifetime_hist.png"))
        else:
            sns.histplot(self.l2_lifetime_cycles, bins=bins, kde=True)
            plt.title("L2 cache lifetime histogram (%s)" % self.log_file)
            plt.xlabel("Lifetime (cycles)")
            plt.ylabel("Density")
            plt.savefig(os.path.join(self.LOG_PATH, f"{base_name}.l2_lifetime_hist_cycles.png"))
        plt.clf()
        print("Histograms saved to: %s" % self.LOG_PATH)
        return
        
    def to_csv(self):
        base_name = self.log_file.split(".")[0]
        # Extract lifetime in ns and cycles from L1 and L2 caches
        l1_df = pd.DataFrame(data={
            "lifetime_cycles": self.l1_lifetime_cycles,
            "lifetime_ns": self.l1_lifetime_ns
        })
        l2_df = pd.DataFrame(data={
            "lifetime_cycles": self.l2_lifetime_cycles,
            "lifetime_ns": self.l2_lifetime_ns
        })
        l1_df.to_csv(os.path.join(self.LOG_PATH, f"{base_name}.l1_lifetime.csv"), index=False)
        l2_df.to_csv(os.path.join(self.LOG_PATH, f"{base_name}.l2_lifetime.csv"), index=False)
        print("Dataframes saved to: %s" % self.LOG_PATH)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Parse cache log files and generate lifetime histograms.")
    parser.add_argument("log_file", type=str, help="The log file to be parsed")
    parser.add_argument("--unit_tests", action="store_true",
                        help="Run unit tests")
    return parser.parse_args()

def main():
    args = parse_arguments()
    start = time.time()
    parser = SimulationParser(args.log_file)
    parser.parse_log_file()
    load_duration = time.time() - start
    print("Log file parsed in %.2f seconds." % load_duration)
    start_plot = time.time()
    parser.to_csv()
    parser.plot_histograms()
    print("Histograms generated in %.2f seconds." % (time.time() - start_plot))
    return

if __name__ == "__main__":
    main()
