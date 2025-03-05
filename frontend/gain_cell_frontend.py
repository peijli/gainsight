#! /usr/bin/env python3
# -*- coding: utf-8 -*-

"""
 Copyright 2025 Peijing Li and Stanford University

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

      https://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
"""

"""
self.kernel_df
Index(['Kernel ID', 'Mangled Names', 'L1 Lifetime', 'L1 Lifetime Median',
       'L1 Lifetime 90%-tile', 'L1 Lifetime Max', 'L2 Lifetime',
       'L2 Lifetime Median', 'L2 Lifetime 90%-tile', 'L2 Lifetime Max',
       'L1 Read Count', 'L1 Write Count', 'L2 Read Count', 'L2 Write Count',
       'L1 Read Frequency', 'L1 Write Frequency', 'L2 Read Frequency',
       'L2 Write Frequency', 'L1 Utilization', 'L1 Size',
       'L1 Unique Addresses', 'L2 Utilization', 'L2 Size',
       'L2 Unique Addresses', 'Total Read Frequency', 'Total Write Frequency',
       'Total Cycles'],
      dtype='object')
self.l1_df
Index(['kernel_id', 'address', 'lifetime_cycles', 'lifetime_ns',
       'lifetime_us'],
      dtype='object')
self.l2_df
Index(['kernel_id', 'address', 'lifetime_cycles', 'lifetime_ns',
       'lifetime_us'],
      dtype='object')
self.cluster_df
Index(['Cluster ID', 'Kernel Count', 'Centroid Kernel ID',
       'Centroid Kernel Name'],
      dtype='object')
"""

import argparse
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime


def _convert_to_json_serializable(obj):
    """Convert NumPy types to native Python types for JSON serialization"""
    if isinstance(obj, (np.integer, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: _convert_to_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_to_json_serializable(i) for i in obj]
    else:
        return obj


class GainCellFrontend:
    def __init__(self, 
                 profile_results_path: str,
                 simulation: bool = True,
                 sample: bool = False,
                 cluster_path: str = None,
                 freq_retention_dict_path: str = "simple_gc_list.json",
                 ):
        # Constants
        # Lovelace GPU has frequency of 2235
        self.GPU_FREQ = int(os.getenv('GPU_FREQ', 2235))
        # Time in ns for one cycle
        self.CYCLE_TIME = 1e9 / (self.GPU_FREQ * 1e6)
        
        # profile_results_path is in the form of
        # logs/generate/generate_2025-03-03_18-20-21.sim.csv
        # Get the workload name from the path
        basename = os.path.basename(profile_results_path)
        try:
            self.workload_name = basename.split(".")[0].split("_")[-3]
            # Get the date from the path
            self.date = basename.split(".")[0].split("_")[-2]
            # Get the time from the path
            self.time = basename.split(".")[0].split("_")[-1]
        except:
            print(f"Warning: Exception occurred while parsing the workload name from {basename}.")
            self.workload_name = basename
            # Get the current date and time
            now = datetime.now()
            self.date = now.strftime("%Y-%m-%d")
            self.time = now.strftime("%H-%M-%S")
        
        # Read in the gain cell dictionary
        self._import_gc_dict(freq_retention_dict_path)
        self.silicon_ret_16nm = 77 # from Giterman
        self.silicon_ret_5nm = 1 # from Shuhan
        
        # Heuristics for now
        self.gain_cell_size = {
            "sram": 0.242,
            "silicon": 0.242 * 0.52,  # approximated from Giterman
            "hybrid": 0.125,
            "oxide": 0.192
        }
        
        # Initialize profile result dataframes
        self.kernel_df = None
        self.l1_df = None
        self.l2_df = None
        self.cluster_df = None
        self.sample = sample
        # Read in the profile data
        self._import_profile_data(
            profile_path=profile_results_path,
            simulation=simulation,
            sample=self.sample,
            cluster_path=cluster_path
        )
        
        # Assert that if cluster is True, simulation must also be True
        assert not (simulation == False and sample == True), \
            "If cluster is True, simulation must also be True"
              
    def _import_gc_dict(self, gc_list_path: str = "simple_gc_list.json"):
        """
        Import the gain cell dictionary from a JSON file.

        Args:
            gc_list_path (str): Path to the JSON file containing the gain cell list.

        Returns:
            dict: A dictionary containing the gain cell data.
        """
        with open(gc_list_path, "r") as f:
            freq_retention_dict = json.load(f)
            
        write_freq = [freq_retention_dict[i]["write_freq"]
                      for i in range(len(freq_retention_dict))]
        hybrid_retention = [freq_retention_dict[i]["hybrid_retention"]
                            for i in range(len(freq_retention_dict))]
        oxide_retention = [freq_retention_dict[i]["oxide_retention"]
                           for i in range(len(freq_retention_dict))]

        # Convert to numpy arrays
        write_freq = np.array(write_freq)
        hybrid_retention = np.array(hybrid_retention)
        oxide_retention = np.array(oxide_retention)

        # Convert write_freq to MHz
        write_freq = write_freq / 1e6
        # Convert retention time to microseconds
        hybrid_retention = hybrid_retention * 1e6
        oxide_retention = oxide_retention * 1e6
        
        # Convert to Dict
        self.freq_retention_dict = {
            "write_freq": write_freq,
            "hybrid_retention": hybrid_retention,
            "oxide_retention": oxide_retention
        }
        print(self.freq_retention_dict)

    def _import_profile_data(self, profile_path: str, simulation: bool = True, 
                            sample: bool = False, cluster_path: str = None):
        # Get the file name
        file_name = os.path.basename(profile_path).split(".")[0]
        # Get the directory name
        dir_name = os.path.dirname(profile_path)
        
        kernel_dir = os.path.join(dir_name, file_name + ".sim.csv")
        l1_dir = os.path.join(dir_name, file_name + ".sim_l1.csv")
        l2_dir = os.path.join(dir_name, file_name + ".sim_l2.csv")
        
        self.kernel_df = pd.read_csv(kernel_dir)
        self.l1_df = pd.read_csv(l1_dir)
        self.l2_df = pd.read_csv(l2_dir)
        
        # Convert lifetime_ns to lifetime_us
        self.kernel_df = self.kernel_df.dropna()
        self.l1_df["lifetime_us"] = self.l1_df["lifetime_ns"] / 1e3
        self.l2_df["lifetime_us"] = self.l2_df["lifetime_ns"] / 1e3
        
        if sample:
            if not cluster_path:
                # Get the cluster data
                cluster_dir = os.path.join(dir_name, "traces", "clusters.csv")
                self.cluster_df = pd.read_csv(cluster_dir)
            else:
                # Get the cluster data
                self.cluster_df = pd.read_csv(cluster_path)
            assert self.cluster_df is not None, "Cluster data is None"
            self.kernel_df["Kernel Count"] = np.nan
            for i in range(len(self.kernel_df)):
                kernel_id = self.kernel_df["Kernel ID"][i]
                self.kernel_df.loc[i, "Kernel Count"] = \
                    self.cluster_df[self.cluster_df["Centroid Kernel ID"] == kernel_id]["Kernel Count"].values[0]
        else:
            self.kernel_df["Kernel Count"] = np.ones(len(self.kernel_df))
            # Dummy values for cluster_df
            self.cluster_df = pd.DataFrame({
                "Cluster ID": self.kernel_df["Kernel ID"],
                "Kernel Count": self.kernel_df["Kernel Count"],
                "Centroid Kernel ID": self.kernel_df["Kernel ID"],
                "Centroid Kernel Name": self.kernel_df["Mangled Names"]
            })
            
    
    def analyze_write_freq(self, percentile=90):
        # TODO: weigh write frequency calculation by kernel count
        self.l1_total_writes = np.sum([
            self.kernel_df["L1 Write Count"][i] * self.kernel_df["Kernel Count"][i]
            for i in range(len(self.kernel_df))
        ])
        self.l2_total_writes = np.sum([
            self.kernel_df["L2 Write Count"][i] * self.kernel_df["Kernel Count"][i]
            for i in range(len(self.kernel_df))
        ])
        self.total_time = self.CYCLE_TIME * np.sum([
            self.kernel_df["Total Cycles"][i] * self.kernel_df["Kernel Count"][i]
            for i in range(len(self.kernel_df))
        ])
        self.l1_write_freq = {
            "max": self.kernel_df["L1 Write Frequency"].max(),
            "maxidx": self.kernel_df["L1 Write Frequency"].idxmax(),
            f"{percentile}%-tile": np.percentile(self.kernel_df["L1 Write Frequency"], percentile),
            "weighted": self.l1_total_writes / self.total_time * 1e3
        }
        self.l2_write_freq = {
            "max": self.kernel_df["L2 Write Frequency"].max(),
            "maxidx": self.kernel_df["L2 Write Frequency"].idxmax(),
            f"{percentile}%-tile": np.percentile(self.kernel_df["L2 Write Frequency"], percentile),
            "weighted": self.l2_total_writes / self.total_time * 1e3
        }
        # Count the number of lifetimes for each kernel
        l1_lifetimes_by_kernel = self.l1_df["kernel_id"].value_counts()
        l2_lifetimes_by_kernel = self.l2_df["kernel_id"].value_counts()
        # Multiply by kernel count
        # Match the entries in l1_lifetimes_by_kernel with cluster_df
        # Matching entries have the same value in l1_lifetimes_by_kernel and cluster_df["Centroid Kernel ID"]
        # Multiply by kernel count
        for kernel_id in l1_lifetimes_by_kernel.index:
            kernel_count = self.cluster_df[self.cluster_df["Centroid Kernel ID"] == kernel_id]["Kernel Count"].values[0]
            l1_lifetimes_by_kernel[kernel_id] *= kernel_count
        for kernel_id in l2_lifetimes_by_kernel.index:
            kernel_count = self.cluster_df[self.cluster_df["Centroid Kernel ID"] == kernel_id]["Kernel Count"].values[0]
            l2_lifetimes_by_kernel[kernel_id] *= kernel_count
        self.l1_lifetimes_weighted = np.sum(l1_lifetimes_by_kernel)
        self.l2_lifetimes_weighted = np.sum(l2_lifetimes_by_kernel)
        # Print the results
        print(f"L1 total writes: {self.l1_total_writes}")
        print(f"L2 total writes: {self.l2_total_writes}")
        print(f"L1 write frequency: {self.l1_write_freq}")
        print(f"L2 write frequency: {self.l2_write_freq}")
        
    def analyze_retention(self):
        # Find the entries of hybrid_retention and oxide_retention with write_freq
        # greater than the L1 and L2 write frequencies
        if self.l1_write_freq["max"] > self.freq_retention_dict["write_freq"][-1]:
            print("Warning: L1 write frequency is greater than the maximum write frequency in the retention dictionary.")
            l1_write_freq_index = len(self.freq_retention_dict["write_freq"]) - 1
        else:
            l1_write_freq_index = np.where(self.freq_retention_dict["write_freq"] >= self.l1_write_freq["max"])[0][0]
            
        if self.l2_write_freq["max"] > self.freq_retention_dict["write_freq"][-1]:
            print("Warning: L2 write frequency is greater than the maximum write frequency in the retention dictionary.")
            l2_write_freq_index = len(self.freq_retention_dict["write_freq"]) - 1    
        else:
            l2_write_freq_index = np.where(self.freq_retention_dict["write_freq"] >= self.l2_write_freq["max"])[0][0] 
            
        self.l1_gc_retention = {
            "5nm Silicon": self.silicon_ret_5nm,
            "16nm Silicon": self.silicon_ret_16nm,
            "Hybrid": self.freq_retention_dict["hybrid_retention"][l1_write_freq_index],
            "Oxide": self.freq_retention_dict["oxide_retention"][l1_write_freq_index],
        }
        self.l2_gc_retention = {
            "5nm Silicon": self.silicon_ret_5nm,
            "16nm Silicon": self.silicon_ret_16nm,
            "Hybrid": self.freq_retention_dict["hybrid_retention"][l2_write_freq_index],
            "Oxide": self.freq_retention_dict["oxide_retention"][l2_write_freq_index],
        }
        # TODO: What command line outputs should be printed?
        
    def analyze_refresh(self):
        self.l1_refreshes = np.zeros(len(self.l1_gc_retention))
        self.l2_refreshes = np.zeros(len(self.l2_gc_retention))    
        
        for l1_key, l2_key, i in zip(self.l1_gc_retention.keys(), self.l2_gc_retention.keys(), range(len(self.l1_refreshes))):
            # i is the index of the gain cell device under consideration
            # iterate through all kernels as recorded in the kernel_df
            for j in range(len(self.kernel_df)):
                # j is the index of the kernel under consideration
                # get all the L1 lifetime values for the kernel
                l1_lifetime = self.l1_df[self.l1_df["kernel_id"] == self.kernel_df["Kernel ID"][j]]["lifetime_us"].to_numpy()
                # get all the L2 lifetime values for the kernel
                l2_lifetime = self.l2_df[self.l2_df["kernel_id"] == self.kernel_df["Kernel ID"][j]]["lifetime_us"].to_numpy()
                # get the L1 refreshes for the kernel
                l1_refreshes = np.sum(np.floor(l1_lifetime / self.l1_gc_retention[l1_key]))
                # get the L2 refreshes for the kernel
                l2_refreshes = np.sum(np.floor(l2_lifetime / self.l2_gc_retention[l2_key]))
                # update the L1 and L2 refreshes for the gain cell device
                self.l1_refreshes[i] += l1_refreshes * self.kernel_df["Kernel Count"][j]
                self.l2_refreshes[i] += l2_refreshes * self.kernel_df["Kernel Count"][j]
                    
        # print the results
        print(f"L1 refreshes for each gain cell device for total of {self.l1_lifetimes_weighted} lifetimes:")
        for cell, refreshes in zip(self.l1_gc_retention.keys(), self.l1_refreshes):
            print(f"\t{cell}: {refreshes}, or {refreshes / self.l1_lifetimes_weighted:.2%} of total")
        print(f"L2 refreshes for each gain cell device for total writes of {self.l2_lifetimes_weighted} lifetimes:")
        for cell, refreshes in zip(self.l2_gc_retention.keys(), self.l2_refreshes):
            print(f"\t{cell}: {refreshes}, or {refreshes / self.l2_lifetimes_weighted:.2%} of total")
                    
    def analyze_area(self, block_size=32, area_efficiency=0.6):
        # Get the number of unique addresses for L1 and L2 caches for each kernel
        l1_unique_addresses = self.kernel_df["L1 Unique Addresses"].to_numpy()
        l2_unique_addresses = self.kernel_df["L2 Unique Addresses"].to_numpy()
        
        # Number of bits for L1 and L2 caches
        l1_bits = np.max(l1_unique_addresses) * block_size * 8
        l2_bits = np.max(l2_unique_addresses) * block_size * 8
        # Round to the nearest power of 2
        l1_rounded = (2 ** np.ceil(np.log2(l1_bits)))
        l2_rounded = (2 ** np.ceil(np.log2(l2_bits)))
        # Print out the results in kilobytes
        print(f"L1 cache size: {l1_rounded / 1024 / 8:.1f} KB")
        print(f"L2 cache size: {l2_rounded / 1024 / 8:.1f} KB")
        
        # Calculate the area for each gain cell device
        self.l1_area = np.zeros(len(self.gain_cell_size))
        self.l2_area = np.zeros(len(self.gain_cell_size))
        
        for i, cell in enumerate(self.gain_cell_size.keys()):
            self.l1_area[i] = l1_rounded * self.gain_cell_size[cell] / area_efficiency
            self.l2_area[i] = l2_rounded * self.gain_cell_size[cell] / area_efficiency
            
        # Print out the results in um^2
        print(f"L1 cache area for each gain cell device:")
        for cell, area in zip(self.gain_cell_size.keys(), self.l1_area):
            print(f"\t{cell}: {area:.2f} um^2")
        print(f"L2 cache area for each gain cell device:")
        for cell, area in zip(self.gain_cell_size.keys(), self.l2_area):
            print(f"\t{cell}: {area:.2f} um^2")
    
    def __dict__(self):
        l1_refreshes_dict, l2_refreshes_dict = {}, {}
        for cell, refreshes in zip(self.l1_gc_retention.keys(), self.l1_refreshes):
            l1_refreshes_dict[cell] = refreshes
        for cell, refreshes in zip(self.l2_gc_retention.keys(), self.l2_refreshes):
            l2_refreshes_dict[cell] = refreshes
        l1_area_dict, l2_area_dict = {}, {}
        for cell, area in zip(self.gain_cell_size.keys(), self.l1_area):
            l1_area_dict[cell] = area
        for cell, area in zip(self.gain_cell_size.keys(), self.l2_area):
            l2_area_dict[cell] = area
        result = {
            "Name": self.workload_name,
            "Date": self.date,
            "Time": self.time,
            "L1 Lifetime Count": self.l1_lifetimes_weighted,
            "L2 Lifetime Count": self.l2_lifetimes_weighted,
            "L1 Write Frequency": self.l1_write_freq,
            "L2 Write Frequency": self.l2_write_freq,
            "L1 Refreshes": l1_refreshes_dict,
            "L2 Refreshes": l2_refreshes_dict,
            "L1 Area": l1_area_dict,
            "L2 Area": l2_area_dict
        }
        return _convert_to_json_serializable(result)
        
    def run(self) -> dict:
        self.analyze_write_freq()
        self.analyze_retention()
        self.analyze_refresh()
        self.analyze_area()
        return self.__dict__()

if __name__ == "__main__":
    
    # parse command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--profile_results_path", type=str, default=None)
    parser.add_argument(
        "--simulation", action="store_true", default=True)
    parser.add_argument(
        "--sample", action="store_true", default=False)
    parser.add_argument(
        "--cluster_path", type=str, default=None)
    parser.add_argument(
        "--freq_retention_dict_path", type=str, default="simple_gc_list.json")
    parser.add_argument(
        "--output_path", type=str, default=None)
    args = parser.parse_args()
    
    # Get the project root directory from the environment variable
    project_root = os.getenv("PROJECT_ROOT", os.path.abspath(
        os.path.join(os.getcwd(), "..")))
    # default path for profile_results_path
    if args.profile_results_path is None:
        args.profile_results_path = os.path.join(
            project_root, "logs/generate/generate_2025-03-03_18-20-21.sim.csv")
        
    # Get the output path
    if args.output_path is None:
        args.output_path = args.profile_results_path.split(".")[0] + ".frontend.json"
    
    generate = GainCellFrontend(
        profile_results_path=args.profile_results_path,
        simulation=args.simulation,
        sample=args.sample,
        cluster_path=args.cluster_path,
        freq_retention_dict_path=args.freq_retention_dict_path
    )
    results = generate.run()
    # Write the results to a JSON file
    with open(args.output_path, "w") as f:
        json.dump(results, f, indent=4)
        f.write("\n")
    print(f"Results written to {args.output_path}")
