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
import seaborn as sns
import argparse

# Constant definitions
# Ada GPU has frequency of 2235 MHz
GPU_FREQ = 2235
CYCLE_TIME = 1e9 / (GPU_FREQ * 1e6)  # in nanoseconds
# get $PROJECT_ROOT/logs as LOG_PATH from environment variable
if 'PROJECT_ROOT' in os.environ:
    LOG_PATH = os.path.join(os.environ['PROJECT_ROOT'], 'logs')
else:
    raise ValueError("PROJECT_ROOT environment variable not set, please rerun setup.sh")

# pandas dataframe for L1 cache accesses
# l1_cache_df = pd.DataFrame(columns=['cycle', 'address', 'sm_id', 'status'], dtype=np.int32)
# pandas dataframe for L2 cache accesses
# l2_cache_df = pd.DataFrame(columns=['cycle', 'address', 'status'], dtype=np.int32)

# Dicts for L1 and L2 cache accesses
# Keys are addresses, values are (int, int) tuples of last miss cycle and last hit cycle
l1_cache_dict = {}
l2_cache_dict = {}

# Lists for L1 and L2 data lifetimes
# l1_lifetime_addresses = []
l1_lifetime_cycles = []
# l1_lifetime_addresses = np.array([], dtype=np.int32)
# l1_lifetime_cycles = np.array([], dtype=np.int32)
l1_lifetime_ns = np.array([], dtype=np.float64)
# l2_lifetime_addresses = []
l2_lifetime_cycles = []
# l2_lifetime_addresses = np.array([], dtype=np.int32)
# l2_lifetime_cycles = np.array([], dtype=np.int32)
l2_lifetime_ns = np.array([], dtype=np.float64)

# Whether log file is in standard input or file
log_from_stdin = False


def process_cycle(line: str) -> int:
    # look for the word after "Cycle" for the cycle number
    cycle_str = line.split("Cycle ")[1].split()[0]
    # strip trailing colon
    cycle = int(cycle_str.strip(":"))
    return int(cycle)


def load_cache_data(log_file: str):
    parse_log_file(log_file)


def process_line(line: str):
    # Dicts for L1 and L2 cache accesses
    # Keys are addresses, values are (int, int) tuples of last miss cycle and last hit cycle
    global l1_cache_dict, l2_cache_dict
    global l1_lifetime_cycles, l1_lifetime_ns
    global l2_lifetime_cycles, l2_lifetime_ns
    if "L1D cache at SM" in line:
        # l1_cache_log(line)
        status = int(line.split("status ")[1].split()[0])
        if status >= 3:
            return
        cycle = process_cycle(line)
        address = int(line.split("addr ")[1].split()[0], 16)
        # print(f"Processing L1D cache access at address {address} with status {status}")

        if status == 2:  # cache miss
            if address not in l1_cache_dict:
                l1_cache_dict[address] = [cycle, None]
                # print(f"\tAdded address {address} to L1 cache dict")
            else:
                # if the address has a valid last_hit_cycle, then it is a capacity miss or write-back conflict
                if l1_cache_dict[address][1] is not None:
                    # l1_lifetime_addresses.append(address)
                    # calculate the lifetime in cycles and nanoseconds
                    l1_lifetime_cycles.append(
                        l1_cache_dict[address][1] - l1_cache_dict[address][0])
                    # reset the last_hit_cycle to None
                    l1_cache_dict[address][1] = None
                    # print(f"\tLifetime address {address} with cycles {l1_cache_dict[address][1] - l1_cache_dict[address][0]}")
                # update the last_miss_cycle to the current cycle
                l1_cache_dict[address][0] = cycle
        else:  # cache hit
            if address not in l1_cache_dict:
                l1_cache_dict[address] = [0, cycle]
            else:
                # update the last_hit_cycle to the current cycle
                l1_cache_dict[address][1] = cycle
    elif "L2 Address" in line:
        status = int(line.split("status=")[1].split()[0])
        if status >= 3:
            return
        cycle = process_cycle(line)
        address = int(line.split("Address=")[1].split(",")[0], 16)
        # print(f"Processing L2 cache access at address {address} with status {status}")

        if status == 2:  # cache miss
            if address not in l2_cache_dict:
                l2_cache_dict[address] = [cycle, None]
            else:
                # if the address has a valid last_hit_cycle, then it is a capacity miss or write-back conflict
                if l2_cache_dict[address][1] is not None:
                    # l2_lifetime_addresses.append(address)
                    # calculate the lifetime in cycles and nanoseconds
                    l2_lifetime_cycles.append(
                        l2_cache_dict[address][1] - l2_cache_dict[address][0])
                    # reset the last_hit_cycle to None
                    l2_cache_dict[address][1] = None
                # update the last_miss_cycle to the current cycle
                l2_cache_dict[address][0] = cycle
        else:  # cache hit
            if address not in l2_cache_dict:
                l2_cache_dict[address] = [0, cycle]
            else:
                # update the last_hit_cycle to the current cycle
                l2_cache_dict[address][1] = cycle
    else:
        return


def parse_log_file(log_file: str):
    global log_from_stdin, LOG_PATH
    global l1_lifetime_cycles, l1_lifetime_ns
    global l2_lifetime_cycles, l2_lifetime_ns
    log_file_base = log_file.split(".")[0]
    if log_from_stdin:
        print("Reading from standard input...")
        for line in sys.stdin:
            process_line(line)
    else:
        log_file_path = os.path.join(LOG_PATH, log_file)
        print("Reading from file %s..." % log_file_path)
        with open(log_file_path, 'r') as f:
            counter = 0
            for line in f.readlines():
                process_line(line)
                counter += 1
                if counter % 100000 == 0:
                    print("\tProcessed %d lines..." % counter)

    # Check for residual lifetimes
    for address, cycles in l1_cache_dict.items():
        if cycles[0] is not None and cycles[1] is not None:
            # l1_lifetime_addresses.append(address)
            l1_lifetime_cycles.append(cycles[1] - cycles[0])
    for address, cycles in l2_cache_dict.items():
        if cycles[0] is not None and cycles[1] is not None:
            # l2_lifetime_addresses.append(address)
            l2_lifetime_cycles.append(cycles[1] - cycles[0])

    # Convert cycles array to numpy array
    l1_lifetime_cycles = np.array(l1_lifetime_cycles)
    l2_lifetime_cycles = np.array(l2_lifetime_cycles)

    l1_lifetime_ns = CYCLE_TIME * l1_lifetime_cycles
    l2_lifetime_ns = CYCLE_TIME * l2_lifetime_cycles

    print("Built L1 Lifetime DataFrame with %d entries." %
          len(l1_lifetime_cycles))
    print("Built L2 Lifetime DataFrame with %d entries." %
          len(l2_lifetime_cycles))


def plot_histograms(log_file: str, time=True, bins=50):
    global l1_lifetime_cycles, l1_lifetime_ns
    global l2_lifetime_cycles, l2_lifetime_ns
    global LOG_PATH
    log_file_base = log_file.split(".")[0]
    # plot histograms of L1 cache lifetime
    if time:
        sns.histplot(l1_lifetime_ns, bins=bins, kde=True)
        plt.title("L1 Cache Lifetime Histogram for %s" % log_file)
        plt.xlabel("Lifetime (ns)")
        plt.ylabel("Density")
        plt.savefig(os.path.join(
            LOG_PATH, "%s.l1_lifetime_hist.png" % log_file_base))
    else:
        sns.histplot(l1_lifetime_cycles, bins=bins, kde=True)
        plt.title("L1 Cache Lifetime Histogram for %s" % log_file)
        plt.xlabel("Lifetime (cycles)")
        plt.ylabel("Density")
        plt.savefig(os.path.join(
            LOG_PATH, "%s.l1_lifetime_hist_cycles.png" % log_file_base))

    # clear the current figure
    plt.clf()

    # plot histograms of L2 cache lifetime
    if time:
        sns.histplot(l2_lifetime_ns, bins=bins, kde=True)
        plt.title("L2 Cache Lifetime Histogram for %s" % log_file)
        plt.xlabel("Lifetime (ns)")
        plt.ylabel("Density")
        plt.savefig(os.path.join(
            LOG_PATH, "%s.l2_lifetime_hist.png" % log_file_base))
    else:
        sns.histplot(l2_lifetime_cycles, bins=bins, kde=True)
        plt.title("L2 Cache Lifetime Histogram for %s" % log_file)
        plt.xlabel("Lifetime (cycles)")
        plt.ylabel("Density")
        plt.savefig(os.path.join(
            LOG_PATH, "%s.l2_lifetime_hist_cycles.png" % log_file_base))


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Parse cache log files and generate lifetime histograms.")
    parser.add_argument("log_file", type=str, help="The log file to be parsed")
    parser.add_argument("--stdin", action="store_true",
                        help="Indicates if the log file comes from stdin")
    parser.add_argument("--unit_tests", action="store_true",
                        help="Run unit tests")
    return parser.parse_args()


def main():
    global l1_cache_df, l2_cache_df, log_from_stdin, LOG_PATH
    args = parse_arguments()
    log_file_path = args.log_file
    log_file = os.path.basename(log_file_path)
    LOG_PATH = os.path.dirname(log_file_path)
    log_from_stdin = args.stdin
    if args.unit_tests:
        # unit_tests()
        return

    # l1_cache_df.drop(l1_cache_df.index, inplace=True)
    # l2_cache_df.drop(l2_cache_df.index, inplace=True)

    start_time = time.time()
    load_cache_data(log_file)
    load_time = time.time() - start_time
    print("Data loaded in %.2f seconds." % load_time)
    # l1_lifetime_df, l2_lifetime_df = load_lifetime_data(log_file)
    # lifetime_time = time.time() - start_time - load_time
    # print("Lifetime data processed in %.2f seconds." % lifetime_time)

    # print("L1 Cache Lifetime DataFrame:")
    # print(l1_lifetime_df.head())
    # print("L2 Cache Lifetime DataFrame:")
    # print(l2_lifetime_df.head())

    plot_start_time = time.time()
    # plot_histograms(l1_lifetime_df, l2_lifetime_df, log_file)
    plot_histograms(log_file)
    print("Histograms saved to disk at %s" % LOG_PATH)
    plot_time = time.time() - plot_start_time
    print("Histograms plotted in %.2f seconds." % plot_time)


if __name__ == "__main__":
    main()
    # unit_tests()
