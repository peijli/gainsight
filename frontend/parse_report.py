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

import sys, os, time
import numpy as np
import pandas as pd
# import cudf.pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import cudf
import cupy as cp
from concurrent.futures import ThreadPoolExecutor

# Constant definitions
# Ada GPU has frequency of 2235 MHz
GPU_FREQ = 2235
CYCLE_TIME = 1e9 / (GPU_FREQ * 1e6)  # in nanoseconds
LOG_PATH = "/home/peli/gpgpu-sim/logs"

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


# def l1_df_mru(address, sm_id, in_status = -1) -> tuple[int, int]:
#     global l1_cache_df
#     # get the most recently used entry in the L1 cache log, look up by address
#     # return -1 if address not found
#     if address not in l1_cache_df['address'].values:
#         return -1, -1
#     # return -1 if address not found in the same SM
#     address_query = l1_cache_df.query('address == @address')
#     if sm_id not in address_query['sm_id'].values:
#         return -1, -1
#     sm_query = address_query.query('sm_id == @sm_id')
#     if in_status == -1: # no status specified
#         # get the most recent cycle number for the address in the same SM
#         mru_cycle = sm_query['cycle'].max()
#         # get the status of the most recent cycle number for the address in the same SM
#         cycle_query = sm_query.query('cycle == @mru_cycle')
#         mru_status = cycle_query['status'].values[0]
#     else: # status specified
#         # check if the address is found with the specified status
#         if in_status not in sm_query['status'].values:
#             return -1, -1
#         # get the most recent cycle number for the address in the same SM with the specified status
#         status_query = sm_query.query('status == @in_status')
#         mru_cycle = status_query['cycle'].max()
#         mru_status = in_status
#     return mru_cycle, mru_status

# def l1_df_mru_device(l1_cache_df_device, address, sm_id, in_status = -1) -> tuple[int, int]:
#     if not l1_cache_df_device['address'].isin([address]).any():
#         return -1, -1

#     address_query = l1_cache_df_device.query('address == @address')

#     if not address_query['sm_id'].isin([sm_id]).any():
#         return -1, -1

#     sm_query = address_query.query('sm_id == @sm_id')

#     if in_status == -1:
#         mru_cycle = sm_query['cycle'].max()
#         mru_status = sm_query[sm_query['cycle'] == mru_cycle]['status'].values[0]
#     else:
#         status_df = sm_query[sm_query['status'] == in_status]
#         if status_df.empty:
#             return -1, -1
#         mru_cycle = status_df['cycle'].max()
#         mru_status = in_status

#     return mru_cycle, mru_status
 

# def l2_df_mru(address, in_status = -1) -> tuple[int, int]:
#     global l2_cache_df
#     # get the most recently used entry in the L2 cache log, look up by address
#     # return -1 if address not found
#     if address not in l2_cache_df['address'].values:
#         return -1, -1
#     address_query = l2_cache_df.query('address == @address')
#     if in_status == -1: # no status specified
#         # get the most recent cycle number for the address
#         mru_cycle = address_query['cycle'].max()
#         # get the status of the most recent cycle number for the address
#         cycle_query = address_query.query('cycle == @mru_cycle')
#         mru_status = cycle_query['status'].values[0]
#     else: # status specified
#         # check if the address is found with the specified status
#         if in_status not in address_query['status'].values:
#             return -1, -1
#         # get the most recent cycle number for the address with the specified status
#         status_query = address_query.query('status == @in_status')
#         mru_cycle = status_query['cycle'].max()
#         mru_status = in_status
#     return mru_cycle, mru_status

# def l2_df_mru_device(l2_cache_df_device, address, in_status = -1) -> tuple[int, int]:
#     if address not in l2_cache_df_device['address'].values:
#         return -1, -1

#     address_query = l2_cache_df_device[l2_cache_df_device['address'] == address]

#     if in_status == -1:
#         mru_cycle = address_query['cycle'].max()
#         mru_status = address_query[address_query['cycle'] == mru_cycle]['status'].values[0]
#     else:
#         status_df = address_query[address_query['status'] == in_status]
#         if status_df.empty:
#             return -1, -1
#         mru_cycle = status_df['cycle'].max()
#         mru_status = in_status

#     return mru_cycle, mru_status


# def l1_cache_log(line: str):
#     global l1_cache_df
#     # L1 Cache Log in the following format
#     # GPGPU-Sim Cycle 11827: L1D cache at SM 6 bank 0 addr c0000000 status 0
#     # extract status
#     status = int(line.split("status ")[1].split()[0])
#     # discard the line if status is none of 0, 1, or 2
#     if status >= 3:
#         return {}
#     # extract cycle number
#     cycle = process_cycle(line)
#     # extract SM ID
#     sm_id = int(line.split("SM ")[1].split()[0])
#     # extract bank ID
#     # bank_id = int(line.split("bank ")[1].split()[0])
#     # extract address in hex
#     address = int(line.split("addr ")[1].split()[0], 16)
#     # look up the most recent L1 cache access for the same address in the same SM
#     mru_cycle, mru_status = l1_df_mru(address, sm_id)

#     # if the status is 2, then it is a miss in the L1 cache
#     if status == 2:
#         # if the entry is not found, then it is a cold miss
#         # if the entry is found and previous access is a hit, then it is a capacity miss or write-back conflict
#         if mru_cycle == -1 or mru_status <= 1:
#             # append to pandas dataframe
#             l1_cache_df = pd.concat([l1_cache_df, pd.DataFrame([{'cycle': cycle, 'address': address, 'sm_id': sm_id, 'status': status}])], ignore_index=True)
#         else:
#             # entry is found in dataframe and previous access is a miss
#             # update cycle number and status in the dataframe
#             l1_cache_df.loc[l1_cache_df['address'] == address, 'cycle'] = cycle
#             l1_cache_df.loc[l1_cache_df['address'] == address, 'status'] = status
#     # if the status is 0 or 1, then it is a hit in the L1 cache
#     # look up the most recent L1 cache access for the same address in the same SM
#     else:
#         # if the previous access is a miss, then it is a "first touch" hit
#         if mru_status == 2:
#             # append to pandas dataframe
#             l1_cache_df = pd.concat([l1_cache_df, pd.DataFrame([{'cycle': cycle, 'address': address, 'sm_id': sm_id, 'status': status}])], ignore_index=True)
#         else: # previous access is a miss
#             # update cycle number and status in the dataframe
#             l1_cache_df.loc[l1_cache_df['address'] == address, 'cycle'] = cycle
#             l1_cache_df.loc[l1_cache_df['address'] == address, 'status'] = status

    
#     # return appended dict for unit testing
#     return {'cycle': cycle, 'address': address, 'sm_id': sm_id, 'status': status}


# def l2_cache_log(line: str):
#     global l2_cache_df
#     # L2 cache log in the following format
#     # GPGPU-Sim Cycle 10928: MEMORY_SUBPARTITION_UNIT -  10 - Probing L2 cache Address=c00037c0, status=2
#     # extract status
#     status = int(line.split("status=")[1].split()[0])
#     # discard the line if status is none of 0, 1, or 2
#     if status >= 3:
#         return {}
#     # extract cycle number
#     cycle = process_cycle(line)
#     # extract MPU ID aka bank ID
#     # mpu_id = int(line.split("MEMORY_SUBPARTITION_UNIT - ")[1].split()[0])
#     # extract address in hex
#     address = int(line.split("Address=")[1].split(",")[0], 16)
#     # look up the most recent L2 cache access for the same address
#     mru_cycle, mru_status = l2_df_mru(address)

#     # if the status is 2, then it is a miss in the L2 cache
#     if status == 2:
#         # if the entry is not found, then it is a cold miss
#         # if the entry is found and previous access is a hit, then it is a capacity miss or write-back conflict
#         if mru_cycle == -1 or mru_status <= 1:
#             # append to pandas dataframe
#             l2_cache_df = pd.concat([l2_cache_df, pd.DataFrame([{'cycle': cycle, 'address': address, 'status': status}])], ignore_index=True)
#         else:
#             # entry is found in dataframe and previous access is a miss
#             # update cycle number and status in the dataframe
#             l2_cache_df.loc[l2_cache_df['address'] == address, 'cycle'] = cycle
#             l2_cache_df.loc[l2_cache_df['address'] == address, 'status'] = status
            
#     # if the status is 0 or 1, then it is a hit in the L2 cache
#     # look up the most recent L2 cache access for the same address
#     else:
#         # if the previous access is a miss, then it is a "first touch" hit
#         if mru_status == 2:
#             # append to pandas dataframe
#             l2_cache_df = pd.concat([l2_cache_df, pd.DataFrame([{'cycle': cycle, 'address': address, 'status': status}])], ignore_index=True)
#         else: # previous access is a miss
#             # update cycle number and status in the dataframe
#             l2_cache_df.loc[l2_cache_df['address'] == address, 'cycle'] = cycle
#             l2_cache_df.loc[l2_cache_df['address'] == address, 'status'] = status
        
#     # return updated dict for unit testing
#     return {'cycle': cycle, 'address': address, 'status': status}


# def get_l1_cache_lifetime(l1_cache_df: pd.DataFrame):
#     l1_lifetime_df = pd.DataFrame(columns=['address', 'sm_id', 'lifetime_cycles', 'lifetime_ns'], dtype=np.float64)
#     print("Building L1 Cache Lifetime DataFrame...")
    
#     # return empty dataframe if the input dataframe is empty
#     if l1_cache_df.empty:
#         print("Empty L1 Cache DataFrame. Returning.")
#         return l1_lifetime_df

#     # 获取唯一的地址和 SM ID 对
#     unique_pairs = l1_cache_df[['address', 'sm_id']].drop_duplicates()

#     # 定义一个函数来计算生命周期
#     def calculate_lifetime(row):
#         address, sm_id = row['address'], row['sm_id']
#         # 获取所有具有相同地址和SM ID的行，并按周期号排序
#         access_df = l1_cache_df[(l1_cache_df['address'] == address) & (l1_cache_df['sm_id'] == sm_id)].sort_values(by='cycle')
        
#         cycles = access_df['cycle'].values
#         statuses = access_df['status'].values
        
#         miss_indices = np.where(statuses == 2)[0]
#         hit_indices = np.where((statuses == 0) | (statuses == 1))[0]
        
#         if len(miss_indices) == 0 or len(hit_indices) == 0:
#             return pd.DataFrame([[address, sm_id, np.nan, np.nan]], columns=['address', 'sm_id', 'lifetime_cycles', 'lifetime_ns'])
        
#         lifetime_cycles = []
#         last_miss_cycle = 0
#         last_hit_cycle = None

#         for i in range(len(cycles)):
#             cycle = cycles[i]
#             status = statuses[i]
#             if status == 2:
#                 if last_hit_cycle is not None:
#                     lifetime_cycles.append(last_hit_cycle - last_miss_cycle)
#                     last_hit_cycle = None
#                 last_miss_cycle = cycle
#             else:
#                 last_hit_cycle = cycle
        
#         if last_hit_cycle is not None:
#             lifetime_cycles.append(last_hit_cycle - last_miss_cycle)
        
#         if len(lifetime_cycles) == 0:
#             return pd.DataFrame([[address, sm_id, np.nan, np.nan]], columns=['address', 'sm_id', 'lifetime_cycles', 'lifetime_ns'])
#         else:
#             return_df = pd.DataFrame(
#                 [[address, sm_id, lifetime_cycles, lifetime_cycles*CYCLE_TIME] for lifetime_cycles in lifetime_cycles], 
#                 columns=['address', 'sm_id', 'lifetime_cycles', 'lifetime_ns'])
#             return return_df

#     # 使用 apply 方法来计算每个唯一对的生命周期
#     l1_lifetime_df = pd.DataFrame(columns=['address', 'sm_id', 'lifetime_cycles', 'lifetime_ns'])
#     with ThreadPoolExecutor() as executor:
#         results = executor.map(calculate_lifetime, unique_pairs.iterrows())
#         for result in results:
#             l1_lifetime_df = pd.concat([l1_lifetime_df, result], ignore_index=True)

#     # 删除包含 NaN 值的行
#     l1_lifetime_df = l1_lifetime_df.dropna()
#     return l1_lifetime_df


# def get_l2_cache_lifetime(l2_cache_df: pd.DataFrame):
#     l2_lifetime_df = pd.DataFrame(columns=['address', 'lifetime_cycles', 'lifetime_ns'], dtype=np.float64)
#     print("Building L2 Cache Lifetime DataFrame...")
    
#     # return empty dataframe if the input dataframe is empty
#     if l2_cache_df.empty:
#         return l2_lifetime_df

#     # 获取唯一的地址
#     unique_addresses = l2_cache_df['address'].drop_duplicates()

#     # 定义一个函数来计算生命周期
#     # 定义一个函数来计算生命周期
#     def calculate_lifetime(address):
#         address_query = l2_cache_df[l2_cache_df['address'] == address]
#         cycles = address_query['cycle'].values
#         statuses = address_query['status'].values

#         miss_indices = np.where(statuses == 2)[0]
#         hit_indices = np.where((statuses == 0) | (statuses == 1))[0]
        
#         if len(miss_indices) == 0 or len(hit_indices) == 0:
#             return pd.DataFrame([[address, np.nan, np.nan]], columns=['address', 'lifetime_cycles', 'lifetime_ns'])
        
#         lifetime_cycles = []
#         last_miss_cycle = 0
#         last_hit_cycle = None

#         for i in range(len(cycles)):
#             cycle = cycles[i]
#             status = statuses[i]
#             if status == 2:
#                 if last_hit_cycle is not None:
#                     lifetime_cycles.append(last_hit_cycle - last_miss_cycle)
#                     last_hit_cycle = None
#                 last_miss_cycle = cycle
#             else:
#                 last_hit_cycle = cycle
        
#         if last_hit_cycle is not None:
#             lifetime_cycles.append(last_hit_cycle - last_miss_cycle)

#         if len(lifetime_cycles) == 0:
#             return pd.DataFrame(
#                 [[address, np.nan, np.nan]], 
#                 columns=['address', 'lifetime_cycles', 'lifetime_ns'])
#         else:
#             lifetime_ns = np.array(lifetime_cycles) * CYCLE_TIME
#             return_df = pd.DataFrame(
#                 [[address, lc, lc * CYCLE_TIME] for lc in lifetime_cycles], 
#                 columns=['address', 'lifetime_cycles', 'lifetime_ns'])
#             return return_df

#     # 使用 ThreadPoolExecutor 并行计算每个唯一地址的生命周期
#     with ThreadPoolExecutor() as executor:
#         results = executor.map(calculate_lifetime, unique_addresses)
#         for result in results:
#             l2_lifetime_df = pd.concat([l2_lifetime_df, result], ignore_index=True)

#     # 删除包含 NaN 值的行
#     l2_lifetime_df = l2_lifetime_df.dropna()

#     return l2_lifetime_df


def load_cache_data(log_file: str):
    parse_log_file(log_file)

    # log_file_base = log_file.split(".")[0]
    # global l1_cache_df, l2_cache_df, LOG_PATH
    # try:
    #     l1_cache_path = os.path.join(LOG_PATH, "%s.l1_cache.csv" % log_file_base)
    #     l1_cache_df = pd.read_csv(l1_cache_path)
    #     l2_cache_path = os.path.join(LOG_PATH, "%s.l2_cache.csv" % log_file_base)
    #     l2_cache_df = pd.read_csv(l2_cache_path)
    #     print("Loaded L1 Cache DataFrame with %d entries." % len(l1_cache_df))
    #     print("Loaded L2 Cache DataFrame with %d entries." % len(l2_cache_df))
    # except FileNotFoundError:
    #     print("No existing CSV files found. Parsing log file...")
        
    # except Exception as e:
    #     handle_exception(e)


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
        
        if status == 2: # cache miss
            if address not in l1_cache_dict:
                l1_cache_dict[address] = [cycle, None]
                # print(f"\tAdded address {address} to L1 cache dict")
            else:
                # if the address has a valid last_hit_cycle, then it is a capacity miss or write-back conflict
                if l1_cache_dict[address][1] is not None:
                    # l1_lifetime_addresses.append(address)
                    # calculate the lifetime in cycles and nanoseconds
                    l1_lifetime_cycles.append(l1_cache_dict[address][1] - l1_cache_dict[address][0])
                    # reset the last_hit_cycle to None
                    l1_cache_dict[address][1] = None
                    # print(f"\tLifetime address {address} with cycles {l1_cache_dict[address][1] - l1_cache_dict[address][0]}")
                # update the last_miss_cycle to the current cycle
                l1_cache_dict[address][0] = cycle
        else: # cache hit
            if address not in l1_cache_dict:
                l1_cache_dict[address] = [0, cycle]
            else:
                # update the last_hit_cycle to the current cycle
                l1_cache_dict[address][1] = cycle
    elif "Probing L2 cache Address" in line:
        status = int(line.split("status=")[1].split()[0])
        if status >= 3:
            return
        cycle = process_cycle(line)
        address = int(line.split("Address=")[1].split(",")[0], 16)
        # print(f"Processing L2 cache access at address {address} with status {status}")

        if status == 2: # cache miss
            if address not in l2_cache_dict:
                l2_cache_dict[address] = [cycle, None]
            else:
                # if the address has a valid last_hit_cycle, then it is a capacity miss or write-back conflict
                if l2_cache_dict[address][1] is not None:
                    # l2_lifetime_addresses.append(address)
                    # calculate the lifetime in cycles and nanoseconds
                    l2_lifetime_cycles.append(l2_cache_dict[address][1] - l2_cache_dict[address][0])
                    # reset the last_hit_cycle to None
                    l2_cache_dict[address][1] = None
                # update the last_miss_cycle to the current cycle
                l2_cache_dict[address][0] = cycle
        else: # cache hit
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

    print("Built L1 Lifetime DataFrame with %d entries." % len(l1_lifetime_cycles))
    print("Built L2 Lifetime DataFrame with %d entries." % len(l2_lifetime_cycles))


# def load_lifetime_data(log_file: str):
#     global l1_cache_df, l2_cache_df, LOG_PATH
#     log_file_base = log_file.split(".")[0]
#     l1_lifetime_path = os.path.join(LOG_PATH, "%s.l1_lifetime.csv" % log_file_base)
#     l2_lifetime_path = os.path.join(LOG_PATH, "%s.l2_lifetime.csv" % log_file_base)
#     try:
#         l1_lifetime_df = pd.read_csv(l1_lifetime_path)
#         l2_lifetime_df = pd.read_csv(l2_lifetime_path)
#         print("Loaded L1 Cache Lifetime DataFrame with %d entries." % len(l1_lifetime_df))
#         print("Loaded L2 Cache Lifetime DataFrame with %d entries." % len(l2_lifetime_df))
#     except FileNotFoundError:
#         print("No existing lifetime CSV files found. Processing dataframes...")
#         l1_lifetime_df = get_l1_cache_lifetime(l1_cache_df)
#         l2_lifetime_df = get_l2_cache_lifetime(l2_cache_df)
#         l1_lifetime_df.to_csv(l1_lifetime_path, index=False)
#         l2_lifetime_df.to_csv(l2_lifetime_path, index=False)
#         print("Built L1 Cache Lifetime DataFrame with %d entries." % len(l1_lifetime_df))
#         print("Built L2 Cache Lifetime DataFrame with %d entries." % len(l2_lifetime_df))
#     except Exception as e:
#         handle_exception(e)
#     return l1_lifetime_df, l2_lifetime_df

# def handle_exception(e: Exception):
#     print(f"An error occurred: {e}")
#     # print backtrace
#     import traceback
#     traceback.print_exc()
#     sys.exit(1)

# def plot_histograms(l1_lifetime_df: pd.DataFrame, l2_lifetime_df: pd.DataFrame, log_file: str):
#     global LOG_PATH
#     log_file_base = log_file.split(".")[0]
#     sns.histplot(l1_lifetime_df['lifetime_ns'], bins=50, kde=True)
#     plt.title("L1 Cache Lifetime Histogram for %s" % log_file)
#     plt.xlabel("Lifetime (ns)")
#     plt.ylabel("Density")
#     plt.savefig(os.path.join(LOG_PATH, "%s.l1_lifetime_hist.png" % log_file_base))
    
#     # plot histograms of L2 cache lifetime
#     sns.histplot(l2_lifetime_df['lifetime_ns'], bins=50, kde=True)
#     plt.title("L2 Cache Lifetime Histogram for %s" % log_file)
#     plt.xlabel("Lifetime (ns)")
#     plt.ylabel("Density")
#     plt.savefig(os.path.join(LOG_PATH, "%s.l2_lifetime_hist.png" % log_file_base))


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
        plt.savefig(os.path.join(LOG_PATH, "%s.l1_lifetime_hist.png" % log_file_base))
    else:
        sns.histplot(l1_lifetime_cycles, bins=bins, kde=True)
        plt.title("L1 Cache Lifetime Histogram for %s" % log_file)
        plt.xlabel("Lifetime (cycles)")
        plt.ylabel("Density")
        plt.savefig(os.path.join(LOG_PATH, "%s.l1_lifetime_hist_cycles.png" % log_file_base))

    # clear the current figure
    plt.clf()

    # plot histograms of L2 cache lifetime
    if time:
        sns.histplot(l2_lifetime_ns, bins=bins, kde=True)
        plt.title("L2 Cache Lifetime Histogram for %s" % log_file)
        plt.xlabel("Lifetime (ns)")
        plt.ylabel("Density")
        plt.savefig(os.path.join(LOG_PATH, "%s.l2_lifetime_hist.png" % log_file_base))
    else:
        sns.histplot(l2_lifetime_cycles, bins=bins, kde=True)
        plt.title("L2 Cache Lifetime Histogram for %s" % log_file)
        plt.xlabel("Lifetime (cycles)")
        plt.ylabel("Density")
        plt.savefig(os.path.join(LOG_PATH, "%s.l2_lifetime_hist_cycles.png" % log_file_base))

def parse_arguments():
    parser = argparse.ArgumentParser(description="Parse cache log files and generate lifetime histograms.")
    parser.add_argument("log_file", type=str, help="The log file to be parsed")
    parser.add_argument("--stdin", action="store_true", help="Indicates if the log file comes from stdin")
    parser.add_argument("--unit_tests", action="store_true", help="Run unit tests")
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
   
# def unit_tests():
#     global l1_cache_df, l2_cache_df
#     # process_cycle unit test
#     assert process_cycle("GPGPU-Sim Cycle 5344: MEMORY_SUBPARTITION_UNIT -  24 - Probing L2 cache Address=c0003ea0, status=2") == 5344
#     print("Cycle number extracted successfully.")

#     # l1_cache_log unit test
#     l1_cache_dict = l1_cache_log(
#         """
#         GPGPU-Sim Cycle 11827: L1D cache at SM 6 bank 0 addr c0000000 status 0
#         """)
#     l1_cache_dict_2 = l1_cache_log("GPGPU-Sim Cycle 11826: L1D cache at SM 6 bank 0 addr c0000000 status 1")
#     # assert l1_cache_dict['cycle'] == 11827
#     # assert l1_cache_dict['address'] == 0xc0000000
#     # assert l1_cache_dict['sm_id'] == 6
#     # # assert l1_cache_dict['bank_id'] == 0
#     # assert l1_cache_dict['status'] == 0
#     # print("L1 cache log parsed successfully.")

#     # l2_cache_log unit test
#     l2_cache_dict = l2_cache_log("GPGPU-Sim Cycle 10928: MEMORY_SUBPARTITION_UNIT -  10 - Probing L2 cache Address=c00037c0, status=2")
#     assert l2_cache_dict['cycle'] == 10928
#     assert l2_cache_dict['address'] == 0xc00037c0
#     # assert l2_cache_dict['mpu_id'] == 10
#     assert l2_cache_dict['status'] == 2
#     print("L2 cache log parsed successfully.")

#     # l1_df_mru unit test
#     # clear the dataframe
#     l1_cache_df.drop(l1_cache_df.index, inplace=True)
#     # push a new entry
#     # l1_cache_df = l1_cache_df.append({'cycle': 11827, 'address': 0xc0000000, 'sm_id': 6, 'status': 0}, ignore_index=True)
#     l1_cache_df = pd.concat([l1_cache_df, pd.DataFrame([l1_cache_dict, l1_cache_dict_2])], ignore_index=True)
#     # look up entry in the dataframe
#     assert l1_df_mru(0xc0000000, 6) == (11827, 0)
#     # look up entry not in the dataframe
#     assert l1_df_mru(0xc0000001, 6) == (-1, -1)
#     assert l1_df_mru(0xc0000000, 7) == (-1, -1)
#     print("L1 cache MRU lookup successful.")

#     # l1_df_mru_device unit test
#     l1_cache_df_device = cudf.from_pandas(l1_cache_df)
#     print(l1_cache_df_device)
#     assert l1_df_mru_device(l1_cache_df_device, 3221225472, 6) == (11827, 0)
#     assert l1_df_mru_device(l1_cache_df_device, 3221225472, 6, 0) == (11827, 0)
#     assert l1_df_mru_device(l1_cache_df_device, 3221225472, 6, 1) == (11826, 1)
#     assert l1_df_mru_device(l1_cache_df_device, 3221225472, 6, 2) == (-1, -1)
#     assert l1_df_mru_device(l1_cache_df_device, 0xc0000001, 6) == (-1, -1)
#     assert l1_df_mru_device(l1_cache_df_device, 0xc0000000, 7) == (-1, -1)
#     print("GPU-accelerated L1 cache MRU lookup successful.")

#     # l2_df_mru unit test
#     # clear the dataframe
#     l2_cache_df.drop(l2_cache_df.index, inplace=True)
#     # push a new entry
#     # l2_cache_df = l2_cache_df.append({'cycle': 10928, 'address': 0xc00037c0, 'mpu_id': 10, 'status': 2}, ignore_index=True)
#     l2_cache_df = pd.concat([l2_cache_df, pd.DataFrame([l2_cache_dict])], ignore_index=True)
#     # look up entry in the dataframe
#     assert l2_df_mru(0xc00037c0) == (10928, 2)
#     # look up entry not in the dataframe
#     assert l2_df_mru(0xc00037c1) == (-1, -1)
#     print("L2 cache MRU lookup successful.")

#     # l2_df_mru_device unit test
#     l2_cache_df_device = cudf.from_pandas(l2_cache_df)
#     assert l2_df_mru_device(l2_cache_df_device, 0xc00037c0) == (10928, 2)
#     assert l2_df_mru_device(l2_cache_df_device, 0xc00037c1) == (-1, -1)
#     print("GPU-accelerated L2 cache MRU lookup successful.")

#     print("Unit tests passed.")


if __name__ == "__main__":
    main()
    # unit_tests()
