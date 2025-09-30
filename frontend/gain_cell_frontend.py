#! /usr/bin/env python3
# -*- coding: utf-8 -*-

#  Copyright 2025 Peijing Li and Stanford University

#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at

#       https://www.apache.org/licenses/LICENSE-2.0

#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

"""
gain_cell_frontend.py

Module for analyzing gain cell memory behavior in GPU workloads.

Provides the GainCellFrontend class to process profiling data and compute write frequencies,
retention times, refresh requirements, area, and energy for different gain cell technologies.

Contains helper functions for JSON serialization and command line execution.
"""

import argparse
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

def _convert_to_json_serializable(obj: object) -> object:
    """Convert NumPy types to native Python types for JSON serialization.

    Handles numpy integers, floats, arrays, dicts, and lists by converting them to native Python types.

    Args:
        obj (object): The object to convert.

    Returns:
        object: The converted object in a JSON serializable format.
    """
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
    """Frontend class for analyzing gain cell memory behavior in GPU workloads.

    Processes profiling data and computes write frequencies, retention times, refresh requirements,
    area, and energy for different gain cell technologies. Use the `run` method to execute
    the full analysis pipeline and return the results as a JSON-serializable dict.

    Args:
        profile_results_path (str): Path to the profiling results CSV file.
        simulation (bool): Whether the profiling results are from simulation. Defaults to True.
        sample (bool): Whether the profiling used sampling techniques. Defaults to False.
        cluster_path (str | None): CSV path for cluster data when sampling is used. Defaults to None.
        freq_retention_dict_path (str): Path to frequency-retention JSON dict. Defaults to "simple_gc_list.json".
        area_power_dict_path (str): Path to area-power JSON dict. Defaults to "area_power.json".

    Returns:
        None: Initializes the frontend instance.
    """

    def __init__(self,
                 profile_results_path: str,
                 simulation: bool = True,
                 sample: bool = False,
                 cluster_path: str = None,
                 freq_retention_dict_path: str = "simple_gc_list.json",
                 area_power_dict_path: str = "area_power.json") -> None:
        """Initialize the GainCellFrontend with profiling data.

        Sets up constants, loads dictionaries, and imports profile data for analysis.

        Args:
            profile_results_path (str): Path to the profiling results CSV file.
            simulation (bool): Indicates if data is from simulation. Defaults to True.
            sample (bool): Indicates if sampling was used. Defaults to False.
            cluster_path (str | None): Path to cluster CSV when sampling. Defaults to None.
            freq_retention_dict_path (str): Path to frequency-retention JSON dict. Defaults to "simple_gc_list.json".
            area_power_dict_path (str): Path to area-power JSON dict. Defaults to "area_power.json".

        Returns:
            None
        """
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
            basename_split = basename.split(".")
            basename_sans_ext = ".".join(basename_split[:-2])
            basename_parts = basename_sans_ext.split("_")
            self.time = basename_parts[-1]
            self.date = basename_parts[-2]
            self.workload_name = "_".join(basename_parts[:-2])
        except:
            print(
                f"Warning: Exception occurred while parsing the workload name from {basename}.")
            self.workload_name = basename
            # Get the current date and time
            now = datetime.now()
            self.date = now.strftime("%Y-%m-%d")
            self.time = now.strftime("%H-%M-%S")

        # Read in the gain cell dictionary
        self._import_gc_dict(freq_retention_dict_path)
        self.silicon_ret_16nm = 77  # from Giterman
        self.silicon_ret_5nm = 1  # from Shuhan
        self.edram_ret = 204.8  # from TSMC
        self.SM_COUNT = 114 # number of SMs in the H100 GPU

        # Read in the area and power dictionary
        self.gain_cell_size = {}
        self.gain_cell_power = {}
        with open(area_power_dict_path, "r") as f:
            area_power_list = list(json.load(f).items())
            self.gain_cell_size = {
                i[0]: i[1].get("area", 0) for i in area_power_list}
            self.gain_cell_power = {
                i[0]: i[1].get("power", 0) for i in area_power_list}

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

    def _import_gc_dict(self, gc_list_path: str = "simple_gc_list.json") -> None:
        """Import gain cell frequency and retention data from JSON file.

        Reads JSON file containing write frequencies and retention times and
        converts values to NumPy arrays stored in `self.freq_retention_dict`.

        Args:
            gc_list_path (str): Path to the frequency-retention JSON file. Defaults to "simple_gc_list.json".

        Returns:
            None: Populates `self.freq_retention_dict` attribute.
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

    def _import_profile_data(self, profile_path: str, simulation: bool = True,
                             sample: bool = False, cluster_path: str = None) -> None:
        """Import profiling data from CSV files for kernels, L1, and L2.

        Reads CSV files for kernel, L1, and L2 metrics, converts lifetimes,
        and attaches kernel counts based on sampling or default clustering.

        Args:
            profile_path (str): Path to the main profiling data CSV file.
            simulation (bool): Whether the data is from simulation. Defaults to True.
            sample (bool): Whether sampling was used. Defaults to False.
            cluster_path (str | None): Path to cluster CSV when sampling. Defaults to None.

        Returns:
            None: Initializes `self.kernel_df`, `self.l1_df`, `self.l2_df`, and `self.cluster_df`.
        """
        # Get the file name
        file_name = ".".join(os.path.basename(profile_path).split(".")[:-2])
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
                print(f"Attempting to read cluster data from {cluster_dir}")
                self.cluster_df = pd.read_csv(cluster_dir)
            else:
                # Get the cluster data
                print(f"Attempting to read cluster data from {cluster_path}")
                self.cluster_df = pd.read_csv(cluster_path)
            assert self.cluster_df is not None, "Cluster data is None"
            self.kernel_df["Kernel Count"] = np.nan
            # print unique values of self.kernel_df["Kernel ID"]
            # print(f"Unique Kernel IDs: {self.kernel_df['Kernel ID'].unique()}")
            # print unique values of self.cluster_df["Centroid Kernel ID"]
            # print(f"Unique Centroid Kernel IDs: {self.cluster_df['Centroid Kernel ID'].unique()}")
            for i in range(len(self.kernel_df)):
                kernel_id = self.kernel_df["Kernel ID"][i]
                if kernel_id in self.cluster_df["Centroid Kernel ID"].values:
                    self.kernel_df.loc[i, "Kernel Count"] = \
                        self.cluster_df[self.cluster_df["Centroid Kernel ID"]
                                        == kernel_id]["Kernel Count"].values[0]
                else:
                    print(f"Warning: Kernel ID {kernel_id} not found in cluster data.")
                    self.kernel_df.loc[i, "Kernel Count"] = 1
        else:
            self.kernel_df["Kernel Count"] = np.ones(len(self.kernel_df))
            # Dummy values for cluster_df
            self.cluster_df = pd.DataFrame({
                "Cluster ID": self.kernel_df["Kernel ID"],
                "Kernel Count": self.kernel_df["Kernel Count"],
                "Centroid Kernel ID": self.kernel_df["Kernel ID"],
                "Centroid Kernel Name": self.kernel_df["Mangled Names"]
            })
            print(self.cluster_df)

    def analyze_write_freq(self, percentile: int = 90) -> None:
        """Analyze write frequency for L1 and L2 caches across all kernels.

        Calculates maximum, percentile, and weighted average write frequencies based on kernel counts.

        Args:
            percentile (int): Percentile to compute (e.g., 90 for 90th percentile). Defaults to 90.

        Returns:
            None: Sets attributes `l1_write_freq`, `l2_write_freq`, `l1_total_writes`, `l2_total_writes`, and weighted lifetimes.
        """
        # TODO: weigh write frequency calculation by kernel count
        self.l1_total_writes = np.sum([
            self.kernel_df["L1 Write Count"][i] *
            self.kernel_df["Kernel Count"][i]
            for i in range(len(self.kernel_df))
        ])
        self.l2_total_writes = np.sum([
            self.kernel_df["L2 Write Count"][i] *
            self.kernel_df["Kernel Count"][i]
            for i in range(len(self.kernel_df))
        ])
        self.total_time = self.CYCLE_TIME * np.sum([
            self.kernel_df["Total Cycles"][i] *
            self.kernel_df["Kernel Count"][i]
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
        print(f"L1 lifetimes by kernel: {l1_lifetimes_by_kernel}")
        print(f"L2 lifetimes by kernel: {l2_lifetimes_by_kernel}")
        # Multiply by kernel count
        # Match the entries in l1_lifetimes_by_kernel with cluster_df
        # Matching entries have the same value in l1_lifetimes_by_kernel and cluster_df["Centroid Kernel ID"]
        # Multiply by kernel count
        for kernel_id in l1_lifetimes_by_kernel.index:
            if kernel_id not in self.cluster_df["Centroid Kernel ID"].values:
                print(f"Warning: Kernel ID {kernel_id} not found in cluster data.")
                kernel_count = 1
            else:
                kernel_count = self.cluster_df[self.cluster_df["Centroid Kernel ID"]
                                               == kernel_id]["Kernel Count"].values[0]
            l1_lifetimes_by_kernel[kernel_id] *= kernel_count
        for kernel_id in l2_lifetimes_by_kernel.index:
            if kernel_id not in self.cluster_df["Centroid Kernel ID"].values:
                print(f"Warning: Kernel ID {kernel_id} not found in cluster data.")
                kernel_count = 1
            else:
                kernel_count = self.cluster_df[
                    self.cluster_df["Centroid Kernel ID"] == kernel_id]["Kernel Count"].values[0]
            l2_lifetimes_by_kernel[kernel_id] *= kernel_count
        self.l1_lifetimes_weighted = np.sum(l1_lifetimes_by_kernel)
        self.l2_lifetimes_weighted = np.sum(l2_lifetimes_by_kernel)
        # Print the results
        print(f"L1 total writes: {self.l1_total_writes}")
        print(f"L2 total writes: {self.l2_total_writes}")
        print(f"L1 write frequency: {self.l1_write_freq}")
        print(f"L2 write frequency: {self.l2_write_freq}")

    def analyze_retention(self, percentile: int = 100) -> None:
        """Analyze retention times for different gain cell technologies.

        Determines retention times (in microseconds) for 5nm/16nm silicon, Hybrid, and Oxide
        based on computed write frequencies.

        Args:
            percentile (int): Percentile for selecting write frequency metric. Defaults to 100 (max).

        Returns:
            None: Populates `l1_gc_retention` and `l2_gc_retention` dictionaries.
        """
        if percentile >= 100:
            write_freq_key = "max"
        else:
            write_freq_key = f"{percentile}%-tile"

        # Find the entries of hybrid_retention and oxide_retention with write_freq
        # greater than the L1 and L2 write frequencies
        if self.l1_write_freq[write_freq_key] > self.freq_retention_dict["write_freq"][-1]:
            print("Warning: L1 write frequency is greater than the maximum write frequency in the retention dictionary.")
            l1_write_freq_index = len(
                self.freq_retention_dict["write_freq"]) - 1
        else:
            l1_write_freq_index = np.where(
                self.freq_retention_dict["write_freq"] >= self.l1_write_freq[write_freq_key])[0][0]

        if self.l2_write_freq[write_freq_key] > self.freq_retention_dict["write_freq"][-1]:
            print("Warning: L2 write frequency is greater than the maximum write frequency in the retention dictionary.")
            l2_write_freq_index = len(
                self.freq_retention_dict["write_freq"]) - 1
        else:
            l2_write_freq_index = np.where(
                self.freq_retention_dict["write_freq"] >= self.l2_write_freq[write_freq_key])[0][0]

        self.l1_gc_retention = {
            "5nm Silicon": self.silicon_ret_5nm,
            "16nm Silicon": self.silicon_ret_16nm,
            "eDRAM": self.edram_ret,
            "Hybrid": self.freq_retention_dict["hybrid_retention"][l1_write_freq_index],
            "Oxide": self.freq_retention_dict["oxide_retention"][l1_write_freq_index],
        }
        self.l2_gc_retention = {
            "5nm Silicon": self.silicon_ret_5nm,
            "16nm Silicon": self.silicon_ret_16nm,
            "eDRAM": self.edram_ret,
            "Hybrid": self.freq_retention_dict["hybrid_retention"][l2_write_freq_index],
            "Oxide": self.freq_retention_dict["oxide_retention"][l2_write_freq_index],
        }

    def analyze_refresh(self) -> None:
        """Analyze refresh requirements for gain cell technologies.

        Computes the total number of refresh operations needed for each device
        across all kernels for L1 and L2 caches.

        Args:
            None

        Returns:
            None: Sets `l1_refreshes` and `l2_refreshes` numpy arrays.
        """
        self.l1_refreshes = np.zeros(len(self.l1_gc_retention))
        self.l2_refreshes = np.zeros(len(self.l2_gc_retention))

        for l1_key, l2_key, i in zip(self.l1_gc_retention.keys(), self.l2_gc_retention.keys(), range(len(self.l1_refreshes))):
            # i is the index of the gain cell device under consideration
            # iterate through all kernels as recorded in the kernel_df
            for j in range(len(self.kernel_df)):
                # j is the index of the kernel under consideration
                # get all the L1 lifetime values for the kernel
                l1_lifetime = self.l1_df[self.l1_df["kernel_id"] ==
                                         self.kernel_df["Kernel ID"][j]]["lifetime_us"].to_numpy()
                # get all the L2 lifetime values for the kernel
                l2_lifetime = self.l2_df[self.l2_df["kernel_id"] ==
                                         self.kernel_df["Kernel ID"][j]]["lifetime_us"].to_numpy()
                # get the L1 refreshes for the kernel
                l1_refreshes = np.sum(
                    np.floor(l1_lifetime / self.l1_gc_retention[l1_key]))
                # get the L2 refreshes for the kernel
                l2_refreshes = np.sum(
                    np.floor(l2_lifetime / self.l2_gc_retention[l2_key]))
                # update the L1 and L2 refreshes for the gain cell device
                self.l1_refreshes[i] += l1_refreshes * \
                    self.kernel_df["Kernel Count"][j]
                self.l2_refreshes[i] += l2_refreshes * \
                    self.kernel_df["Kernel Count"][j]

        # print the results
        print(
            f"L1 refreshes for each gain cell device for total of {self.l1_lifetimes_weighted} lifetimes:")
        for cell, refreshes in zip(self.l1_gc_retention.keys(), self.l1_refreshes):
            print(
                f"\t{cell}: {refreshes}, or {refreshes / self.SM_COUNT / self.l1_lifetimes_weighted:.2%} of total")
        print(
            f"L2 refreshes for each gain cell device for total writes of {self.l2_lifetimes_weighted} lifetimes:")
        for cell, refreshes in zip(self.l2_gc_retention.keys(), self.l2_refreshes):
            print(
                f"\t{cell}: {refreshes}, or {refreshes / self.l2_lifetimes_weighted:.2%} of total")

    def analyze_area(self, block_size: int = 32, area_efficiency: float = 0.6) -> None:
        """Analyze area requirements for different gain cell technologies.

        Computes cache area based on unique addresses, block size, and device area factors.

        Args:
            block_size (int): Block size in bytes. Defaults to 32.
            area_efficiency (float): Area efficiency factor. Defaults to 0.6.

        Returns:
            None: Sets `l1_area` and `l2_area` numpy arrays.
        """
        # Get the number of unique addresses for L1 and L2 caches for each kernel
        l1_unique_addresses = self.kernel_df["L1 Unique Addresses"].to_numpy()
        l2_unique_addresses = self.kernel_df["L2 Unique Addresses"].to_numpy()

        # Number of bits for L1 and L2 caches
        l1_bits = np.max(l1_unique_addresses) * block_size * 8 / self.SM_COUNT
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
            self.l1_area[i] = l1_rounded * self.gain_cell_size[cell]
            self.l2_area[i] = l2_rounded * self.gain_cell_size[cell]

        # Print out the results in um^2
        print(f"L1 cache area for each gain cell device:")
        for cell, area in zip(self.gain_cell_size.keys(), self.l1_area):
            print(f"\t{cell}: {area:.2f} um^2")
        print(f"L2 cache area for each gain cell device:")
        for cell, area in zip(self.gain_cell_size.keys(), self.l2_area):
            print(f"\t{cell}: {area:.2f} um^2")

    def analyze_energy(self, block_size: int = 32) -> None:
        """Analyze energy requirements for different gain cell technologies.

        Calculates energy (uJ) for SRAM, silicon, and hybrid designs including refresh overheads.

        Args:
            block_size (int): Block size in bytes. Defaults to 32.

        Returns:
            None: Sets `l1_power` and `l2_power` dictionaries.
        """
        # Get the total number of reads and writes for L1 and L2 caches
        l1_total_reads = np.sum([
            self.kernel_df["L1 Read Count"][i] *
            self.kernel_df["Kernel Count"][i]
            for i in range(len(self.kernel_df))
        ])
        l2_total_reads = np.sum([
            self.kernel_df["L2 Read Count"][i] *
            self.kernel_df["Kernel Count"][i]
            for i in range(len(self.kernel_df))
        ])
        l1_total_writes = np.sum([
            self.kernel_df["L1 Write Count"][i] *
            self.kernel_df["Kernel Count"][i]
            for i in range(len(self.kernel_df))
        ])
        l2_total_writes = np.sum([
            self.kernel_df["L2 Write Count"][i] *
            self.kernel_df["Kernel Count"][i]
            for i in range(len(self.kernel_df))
        ])
        self.l1_read_count = l1_total_reads
        self.l2_read_count = l2_total_reads
        self.l1_write_count = l1_total_writes
        self.l2_write_count = l2_total_writes

        # Get the number of refreshes needed for L1 and L2 caches
        l1_refreshes_dict, l2_refreshes_dict = {}, {}
        for cell, refreshes in zip(self.l1_gc_retention.keys(), self.l1_refreshes):
            l1_refreshes_dict[cell] = refreshes
        for cell, refreshes in zip(self.l2_gc_retention.keys(), self.l2_refreshes):
            l2_refreshes_dict[cell] = refreshes

        # Initialize power dictionaries
        self.device_keys = ["sram", "silicon", "hybrid", "edram"]
        self.l1_power = { key: 0.0 for key in self.device_keys }
        self.l2_power = { key: 0.0 for key in self.device_keys }

        # Calculate SRAM active energy
        self.l1_power["sram"] = (l1_total_reads + l1_total_writes) * \
            self.gain_cell_power["sram"] * block_size * 8
        self.l2_power["sram"] = (l2_total_reads + l2_total_writes) * \
            self.gain_cell_power["sram"] * block_size * 8

        # Calculate silicon active energy
        self.l1_power["silicon"] = \
            (l1_total_reads + l1_total_writes +
                2 * l1_refreshes_dict["5nm Silicon"]) * \
            self.gain_cell_power["silicon"] * block_size * 8
        self.l2_power["silicon"] = \
            (l2_total_reads + l2_total_writes +
                2 * l2_refreshes_dict["5nm Silicon"]) * \
            self.gain_cell_power["silicon"] * block_size * 8

        # Calculate hybrid active energy
        self.l1_power["hybrid"] = \
            (l1_total_reads + l1_total_writes +
                2 * l1_refreshes_dict["Hybrid"]) * \
            self.gain_cell_power["hybrid"] * block_size * 8
        self.l2_power["hybrid"] = \
            (l2_total_reads + l2_total_writes +
                2 * l2_refreshes_dict["Hybrid"]) * \
            self.gain_cell_power["hybrid"] * block_size * 8

        # Calculate eDRAM active energy
        # eDRAM has destructive reads, so read has to be followed by a refresh
        self.l1_power["edram"] = \
            (l1_total_reads * 2 + l1_total_writes +
                2 * l1_refreshes_dict["eDRAM"]) * \
            self.gain_cell_power["edram"] * block_size * 8
        self.l2_power["edram"] = \
            (l2_total_reads * 2 + l2_total_writes +
                2 * l2_refreshes_dict["eDRAM"]) * \
            self.gain_cell_power["edram"] * block_size * 8

        # Print out the results in uJ
        print(f"L1 cache energy for each gain cell device:")
        for cell, power in self.l1_power.items():
            print(f"\t{cell}: {power:.2f} uJ")
        print(f"L2 cache energy for each gain cell device:")
        for cell, power in self.l2_power.items():
            print(f"\t{cell}: {power:.2f} uJ")

    def __dict__(self) -> dict:
        """Convert analysis results into a JSON-serializable dictionary.

        Gathers computed metrics for write frequency, retention, refresh, area, and energy.

        Args:
            None

        Returns:
            dict: Dictionary containing all analysis results ready for JSON serialization.
        """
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
            "L1 Read Count": self.l1_read_count,
            "L2 Read Count": self.l2_read_count,
            "L1 Write Count": self.l1_write_count,
            "L2 Write Count": self.l2_write_count,
            "L1 Write Frequency": self.l1_write_freq,
            "L2 Write Frequency": self.l2_write_freq,
            "L1 Refreshes": l1_refreshes_dict,
            "L2 Refreshes": l2_refreshes_dict,
            "L1 Area": l1_area_dict,
            "L2 Area": l2_area_dict,
            "L1 Energy": self.l1_power,
            "L2 Energy": self.l2_power,
        }
        return _convert_to_json_serializable(result)

    def run(self) -> dict:
        """Run the full analysis pipeline.

        Executes methods for write frequency, retention, refresh, area, and energy analysis sequentially.

        Args:
            None

        Returns:
            dict: JSON-serializable dictionary of complete analysis results.
        """
        self.analyze_write_freq()
        self.analyze_retention(percentile=90)
        self.analyze_refresh()
        self.analyze_area()
        self.analyze_energy()
        return self.__dict__()


if __name__ == "__main__":

    # parse command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "profile_results_path", type=str, nargs="?", default=None,
        help="Path to the profile results CSV file")
    parser.add_argument(
        "--simulation", action="store_true", default=True,
        help="Whether the logging results are from simulation")
    parser.add_argument(
        "--sample", action="store_true", default=False,
        help="Whether the logging results used sampling; --simulation must also be True")
    parser.add_argument(
        "--cluster_path", type=str, default=None,
        help="Path to the cluster CSV file; --sample must also be True")
    parser.add_argument(
        "--freq_retention_dict_path", type=str, default=None,
        help="Path to the gain cell frequency retention dictionary")
    parser.add_argument(
        "--area_power_dict_path", type=str, default=None,
        help="Path to the gain cell area and power dictionary")
    parser.add_argument(
        "--output_path", type=str, default=None,
        help="Path to the output JSON file")
    args = parser.parse_args()

    # Get the project root directory from the environment variable
    project_root = os.getenv("PROJECT_ROOT", os.path.abspath(
        os.path.join(os.getcwd(), "..")))
    # default path for profile_results_path
    if args.profile_results_path is None:
        args.profile_results_path = os.path.join(
            project_root, "logs/llama-3-8b/llama-3-8b_2025-03-27_07-37-20.sim.csv")

    # Get the output path
    if args.output_path is None:
        # Get all but the last two parts of the path split by "."
        path_parts = args.profile_results_path.split(".")
        # Get the last two parts of the path
        args.output_path = ".".join(path_parts[:-2]) + ".frontend.json"

    # Get the gain cell frequency retention dictionary path
    if args.freq_retention_dict_path is None:
        args.freq_retention_dict_path = os.path.join(
            project_root, "frontend/simple_gc_list.json")
    # Get the gain cell area and power dictionary path
    if args.area_power_dict_path is None:
        args.area_power_dict_path = os.path.join(
            project_root, "frontend/area_power.json")
        print(f"Using default area and power dictionary at {args.area_power_dict_path}")

    # Print the arguments
    print(f"Profile results path: {args.profile_results_path}")
    print(f"Simulation: {args.simulation}")
    print(f"Sample: {args.sample}")
    print(f"Cluster path: {args.cluster_path}")
    print(f"Gain cell frequency retention dictionary path: {args.freq_retention_dict_path}")
    print(f"Gain cell area and power dictionary path: {args.area_power_dict_path}")
    print(f"Output path: {args.output_path}")


    generate = GainCellFrontend(
        profile_results_path=args.profile_results_path,
        simulation=args.simulation,
        sample=args.sample,
        cluster_path=args.cluster_path,
        freq_retention_dict_path=args.freq_retention_dict_path,
        area_power_dict_path=args.area_power_dict_path
    )
    results = generate.run()
    # Write the results to a JSON file
    with open(args.output_path, "w") as f:
        json.dump(results, f, indent=4)
        f.write("\n")
    print(f"Results written to {args.output_path}")
