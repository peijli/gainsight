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

"""
GainSight HPCA Post Processing Script

This script processes memory profiling data for:
1. SCALE-Sim workloads (dataflow analysis)
2. GPGPU workloads (cache analysis)
3. Systolic Array analysis

Usage:
    python postprocess.py [options]
"""

import argparse
import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================================
# Constants and Configuration
# ============================================================================

# Retention definitions
SI_RETENTION = 1.0
EDRAM_RETENTION = 204.8

HYBRID_RETENTION_LIST = [
    {"write_freq": 6.8e7, "hybrid_retention": 1.03e-5, "oxide_retention": 5000},
    {"write_freq": 1.63e8, "hybrid_retention": 1.03e-5, "oxide_retention": 500},
    {"write_freq": 2.77e8, "hybrid_retention": 1.03e-5, "oxide_retention": 50},
    {"write_freq": 4.89e8, "hybrid_retention": 1.03e-5, "oxide_retention": 5},
    {"write_freq": 7.09e8, "hybrid_retention": 1.03e-5, "oxide_retention": 0.5},
    {"write_freq": 9.6e8, "hybrid_retention": 1.03e-5, "oxide_retention": 0.05},
    {"write_freq": 1.23e9, "hybrid_retention": 1.03e-5, "oxide_retention": 0.005},
    {"write_freq": 1.56e9, "hybrid_retention": 1.03e-5, "oxide_retention": 5.0e-4},
    {"write_freq": 1.87e9, "hybrid_retention": 9.8e-6, "oxide_retention": 5.0e-5},
    {"write_freq": 1.96e9, "hybrid_retention": 9.22e-6, "oxide_retention": 2.18e-5},
    {"write_freq": 2.12e9, "hybrid_retention": 6.8e-6, "oxide_retention": 5.0e-6},
    {"write_freq": 2.39e9, "hybrid_retention": 1.68e-6, "oxide_retention": 5.0e-7}
]

# Active energy and area definitions
AREA = {
    "sram": 0.0517,
    "silicon": 0.0217,
    "hybrid": 0.0117,
    "edram": 0.0157
}

ACTIVE_ENERGY = {
    "sram": 6.32,
    "silicon": 2.1,
    "hybrid": 5.36,
    "edram": 7.8125
}


# ============================================================================
# Helper Functions
# ============================================================================

def get_hybrid_retention(write_freq):
    """Get hybrid retention based on write frequency."""
    for retention in HYBRID_RETENTION_LIST:
        if write_freq <= retention["write_freq"]:
            return retention["hybrid_retention"]
    return HYBRID_RETENTION_LIST[-1]["hybrid_retention"]


def get_oxide_retention(write_freq):
    """Get oxide retention based on write frequency."""
    for retention in HYBRID_RETENTION_LIST:
        if retention["write_freq"] == write_freq:
            return retention["oxide_retention"]
    return HYBRID_RETENTION_LIST[-1]["oxide_retention"]


def get_retention(write_freq):
    """Get retention values for all memory types."""
    return {
        "silicon": SI_RETENTION,
        "hybrid": get_hybrid_retention(write_freq * 1e6) * 1e6,
        "edram": EDRAM_RETENTION
    }


# ============================================================================
# SCALE-Sim Processing
# ============================================================================

def process_scalesim(detail_file, output_path, verbose=False):
    """Process SCALE-Sim detailed profiling data."""
    if verbose:
        print(f"Processing SCALE-Sim data from {detail_file}...")

    # Read detailed profiling data
    df = pd.read_csv(detail_file, sep="\t")

    if verbose:
        print("Available columns in the DataFrame:")
        print(df["Path"].unique())
        print(df["Subdivision"].unique())

    # Path remapping
    path_remapped = {
        "resnet50_256x256.sim_is_detail": "is",
        "resnet50_256x256.sim_os_detail": "os",
        "resnet50_256x256.sim_ws_detail": "ws",
    }

    # Organize DataFrame by Path and Subdivision
    organized_df_dict = {
        path_remapped.get(path, path): {
            sub: df[(df["Path"] == path) & (df["Subdivision"] == sub)]
            for sub in df["Subdivision"].unique()
        }
        for path in df["Path"].unique()
    }

    if verbose:
        for path, sub_dict in organized_df_dict.items():
            for sub, sub_df in sub_dict.items():
                print(f"Path: {path}, Subdivision: {sub}, Size: {sub_df.shape[0]} rows")

    # Process each path and subdivision
    processed_df_dict = {}
    for path, sub_dict in organized_df_dict.items():
        aggr_filename = f"resnet50_256x256.sim_{path}_aggregate.csv"
        if not os.path.exists(aggr_filename):
            if verbose:
                print(f"Warning: {aggr_filename} not found, skipping {path}")
            continue

        aggr_df = pd.read_csv(aggr_filename)

        for sub, sub_df in sub_dict.items():
            sub_aggr_df = aggr_df[aggr_df["subdivision"] == sub]
            unique_addresses = sub_aggr_df["unique addresses"].max()
            write_freq = sub_aggr_df["write freq"].max()
            num_reads = sub_aggr_df["num reads"].sum()
            num_writes = sub_aggr_df["num writes"].sum()

            if verbose:
                print(f"\nPath: {path}, Subdivision: {sub}")
                print(f"Unique Addresses: {unique_addresses}, Num Reads: {num_reads}, Num Writes: {num_writes}, Write Frequency: {write_freq}")

            # Calculate retention values
            ret_dict = get_retention(write_freq)

            # Calculate number of refreshes needed
            refresh_count = {}
            for mem_type, retention in ret_dict.items():
                refreshes = np.floor(sub_df["Lifetime in us"] / retention).sum()
                refresh_count[mem_type] = refreshes

            if verbose:
                print(f"Refresh Count: {refresh_count}")

            # Calculate the area required
            capacity = np.power(2, np.ceil(np.log2(unique_addresses * 8)))
            area_required = {mem_type: capacity * area for mem_type, area in AREA.items()}

            # Calculate the active energy
            energy = {}
            energy["sram"] = num_reads * ACTIVE_ENERGY["sram"] + num_writes * ACTIVE_ENERGY["sram"]
            energy["silicon"] = num_reads * ACTIVE_ENERGY["silicon"] + num_writes * ACTIVE_ENERGY["silicon"] + refresh_count["silicon"] * ACTIVE_ENERGY["silicon"]
            energy["hybrid"] = num_reads * ACTIVE_ENERGY["hybrid"] + num_writes * ACTIVE_ENERGY["hybrid"] + refresh_count["hybrid"] * ACTIVE_ENERGY["hybrid"]
            energy["edram"] = num_reads * ACTIVE_ENERGY["edram"] * 2 + num_writes * ACTIVE_ENERGY["edram"] + refresh_count["edram"] * ACTIVE_ENERGY["edram"] + (num_reads - len(sub_df)) * ACTIVE_ENERGY["edram"]

            # Calculate heterogeneous memory system composition
            retention_portions = {}
            retention_portions["silicon"] = (sub_df["Lifetime in us"] < ret_dict["silicon"]).sum() / sub_df.shape[0]
            retention_portions["hybrid"] = ((sub_df["Lifetime in us"] > ret_dict["silicon"]) & (sub_df["Lifetime in us"] < ret_dict["hybrid"])).sum() / sub_df.shape[0]
            retention_portions["edram"] = (sub_df["Lifetime in us"] > ret_dict["hybrid"]).sum() / sub_df.shape[0]

            if verbose:
                print(f"Retention Portions: {retention_portions}")

            # Calculate capacity of each memory type
            hetero_capacity = {key: value * capacity for key, value in retention_portions.items()}
            hetero_reads = {key: value * num_reads for key, value in retention_portions.items()}
            hetero_writes = {key: value * num_writes for key, value in retention_portions.items()}

            # Recalculate weighted energy
            hetero_energy = (
                (hetero_reads["silicon"] + hetero_writes["silicon"]) * ACTIVE_ENERGY["silicon"] +
                (hetero_reads["hybrid"] + hetero_writes["hybrid"]) * ACTIVE_ENERGY["hybrid"] +
                (hetero_reads["edram"] * 2 + hetero_writes["edram"]) * ACTIVE_ENERGY["edram"]
            )

            # Recalculate weighted area
            hetero_area = np.sum([hetero_capacity[key] * AREA[key] for key in hetero_capacity.keys()])

            if verbose:
                print(f"Heterogeneous Energy: {hetero_energy}, compared to SRAM Energy: {energy['sram']}, saving: {energy['sram'] / hetero_energy:.4f}x")
                print(f"Heterogeneous Area: {hetero_area}, compared to SRAM Area: {area_required['sram']}, saving: {area_required['sram'] / hetero_area:.4f}x")

            if path not in processed_df_dict:
                processed_df_dict[path] = {}
            processed_df_dict[path][sub] = {
                "unique_addresses": unique_addresses,
                "num_reads": num_reads,
                "num_writes": num_writes,
                "write_freq": write_freq,
                "retention": ret_dict,
                "refresh_count": refresh_count,
                "area_required": area_required,
                "energy": energy,
                "hetero_capacity": hetero_capacity,
                "hetero_reads": hetero_reads,
                "hetero_writes": hetero_writes,
                "hetero_energy": hetero_energy,
                "hetero_area": hetero_area
            }

    # Generate plots
    if processed_df_dict:
        generate_scalesim_plots(processed_df_dict, output_path, verbose)

    return processed_df_dict


def generate_scalesim_plots(processed_df_dict, output_path, verbose=False):
    """Generate SCALE-Sim comparison plots."""
    # Create DataFrame for comparison
    data = {
        "Dataflow": ["Input St.", "Output St.", "Weight St."],
        "SRAM Energy (nJ)": [
            processed_df_dict["is"]["ifmap"]["energy"]["sram"] / 1e9,
            processed_df_dict["os"]["ofmap"]["energy"]["sram"] / 1e9,
            processed_df_dict["ws"]["filter"]["energy"]["sram"] / 1e9
        ],
        "SRAM Area (mm^2)": [
            processed_df_dict["is"]["ifmap"]["area_required"]["sram"] / 1e6,
            processed_df_dict["os"]["ofmap"]["area_required"]["sram"] / 1e6,
            processed_df_dict["ws"]["filter"]["area_required"]["sram"] / 1e6
        ],
        "Heterogeneous Energy (nJ)": [
            processed_df_dict["is"]["ifmap"]["hetero_energy"] / 1e9,
            processed_df_dict["os"]["ofmap"]["hetero_energy"] / 1e9,
            processed_df_dict["ws"]["filter"]["hetero_energy"] / 1e9
        ],
        "Heterogeneous Area (mm^2)": [
            processed_df_dict["is"]["ifmap"]["hetero_area"] / 1e6,
            processed_df_dict["os"]["ofmap"]["hetero_area"] / 1e6,
            processed_df_dict["ws"]["filter"]["hetero_area"] / 1e6
        ]
    }
    df_energy_area = pd.DataFrame(data)

    # Plot 1: Energy and Area comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6, 2.25))
    bar_width = 0.35
    x = np.arange(len(df_energy_area["Dataflow"]))

    ax1.bar(x - bar_width/2, df_energy_area["SRAM Energy (nJ)"], bar_width, label='SRAM Energy', color='#59B3A9')
    ax1.bar(x + bar_width/2, df_energy_area["Heterogeneous Energy (nJ)"], bar_width, label='Het. Energy', color='#e04f39')
    ax1.set_ylabel('Energy (nJ)')
    ax1.set_title('(a) Active Energy Comparison')
    ax1.set_xticks(x)
    ax1.set_xticklabels(df_energy_area["Dataflow"])
    ax1.legend(loc='upper center', bbox_to_anchor=(0.45, 1), fontsize='x-small')

    ax2.bar(x - bar_width/2, df_energy_area["SRAM Area (mm^2)"], bar_width, label='SRAM Area', color='#59B3A9')
    ax2.bar(x + bar_width/2, df_energy_area["Heterogeneous Area (mm^2)"], bar_width, label='Het. Area', color='#e04f39')
    ax2.set_ylabel('Area (mm²)')
    ax2.set_title('(b) Area Comparison')
    ax2.set_xticks(x)
    ax2.set_xticklabels(df_energy_area["Dataflow"])
    ax2.legend(loc='upper left', bbox_to_anchor=(0, 1), fontsize='x-small')

    plt.tight_layout()
    filename = os.path.join(output_path, "scalesim_hetero.svg")
    fig.savefig(filename, format='svg', bbox_inches='tight')
    if verbose:
        print(f"Saved plot to {filename}")
    plt.close()

    # Plot 2: Heterogeneous memory composition
    fig, ax = plt.subplots(1, 1, figsize=(5.4, 1.9))
    colors = {'silicon': '#E04F39', 'hybrid': '#279989', 'edram': '#F9A44A'}
    dataflows = df_energy_area["Dataflow"].tolist()

    dataflow_data = []
    for i, dataflow in enumerate(dataflows):
        if dataflow == "Input St.":
            path_key, sub_key = "is", "ifmap"
        elif dataflow == "Output St.":
            path_key, sub_key = "os", "ofmap"
        elif dataflow == "Weight St.":
            path_key, sub_key = "ws", "filter"

        retention_portions = processed_df_dict[path_key][sub_key]
        total_capacity = sum(retention_portions["hetero_capacity"].values())
        silicon_pct = (retention_portions["hetero_capacity"]["silicon"] / total_capacity) * 100
        hybrid_pct = (retention_portions["hetero_capacity"]["hybrid"] / total_capacity) * 100
        edram_pct = (retention_portions["hetero_capacity"]["edram"] / total_capacity) * 100

        dataflow_data.append({'silicon': silicon_pct, 'hybrid': hybrid_pct, 'edram': edram_pct})

    y_pos = np.arange(len(dataflows))
    bar_height = 0.5

    for i, data in enumerate(dataflow_data):
        ax.barh(i, data['edram'], bar_height, left=0, label='eDRAM' if i == 0 else "", color=colors['edram'])
        ax.barh(i, data['hybrid'], bar_height, left=data['edram'], label='Hybrid-GCRAM' if i == 0 else "", color=colors['hybrid'])
        ax.barh(i, data['silicon'], bar_height, left=data['edram'] + data['hybrid'], label='Si-GCRAM' if i == 0 else "", color=colors['silicon'])

    custom_yticklabels = ["Weight\nStationary", "Output\nStationary", "Input\nStationary"]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(custom_yticklabels)
    ax.set_xlim(0.001, 100)
    ax.set_xscale('log')
    ax.set_xticks([0.001, 0.01, 0.1, 1, 10, 100])
    ax.set_xticklabels(['0.001', '0.01', '0.1', '1', '10', '100'])
    ax.set_xlabel('Log-Scale Heterogeneous Composition (%)')

    fig.legend(loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.1), fontsize='small')
    plt.tight_layout()
    filename = os.path.join(output_path, "scalesim_hetero_comp.svg")
    fig.savefig(filename, format='svg', bbox_inches='tight')
    if verbose:
        print(f"Saved plot to {filename}")
    plt.close()


# ============================================================================
# GPGPU Processing
# ============================================================================

def process_gpgpu(logs_dir, merged_data_file, output_path, exclude_workloads=None, verbose=False):
    """Process GPGPU cache profiling data."""
    if verbose:
        print(f"Processing GPGPU data from {logs_dir}...")

    if exclude_workloads is None:
        exclude_workloads = []

    # Get all simulation files
    log_files = glob.glob(os.path.join(logs_dir, "**/*.sim.csv"), recursive=True)
    if verbose:
        print(f"Found {len(log_files)} log files.")

    # Read merged data
    if not os.path.exists(merged_data_file):
        print(f"Warning: {merged_data_file} not found, skipping GPGPU processing")
        return None

    merged_data_new = pd.read_csv(merged_data_file)
    log_dfs = {os.path.basename(os.path.dirname(file_path)): pd.read_csv(file_path) for file_path in log_files}

    if verbose:
        print(f"Processing workloads: {list(log_dfs.keys())}")

    # Extract log data
    log_data = {}
    for key, df in log_dfs.items():
        log_data[key] = {
            "l1_read_count": merged_data_new.loc[(merged_data_new["Name"] == key) & (merged_data_new["Cache Level"] == "L1"), "Read Count"].iloc[0] if not merged_data_new.loc[(merged_data_new["Name"] == key) & (merged_data_new["Cache Level"] == "L1"), "Read Count"].empty else 0,
            "l1_write_count": merged_data_new.loc[(merged_data_new["Name"] == key) & (merged_data_new["Cache Level"] == "L1"), "Write Count"].iloc[0] if not merged_data_new.loc[(merged_data_new["Name"] == key) & (merged_data_new["Cache Level"] == "L1"), "Write Count"].empty else 0,
            "l2_read_count": merged_data_new.loc[(merged_data_new["Name"] == key) & (merged_data_new["Cache Level"] == "L2"), "Read Count"].iloc[0] if not merged_data_new.loc[(merged_data_new["Name"] == key) & (merged_data_new["Cache Level"] == "L2"), "Read Count"].empty else 0,
            "l2_write_count": merged_data_new.loc[(merged_data_new["Name"] == key) & (merged_data_new["Cache Level"] == "L2"), "Write Count"].iloc[0] if not merged_data_new.loc[(merged_data_new["Name"] == key) & (merged_data_new["Cache Level"] == "L2"), "Write Count"].empty else 0,
            "l1_write_freq": df["L1 Write Frequency"].max(),
            "l2_write_freq": df["L2 Write Frequency"].max(),
            "l1_unique_addresses": df["L1 Unique Addresses"].max(),
            "l2_unique_addresses": df["L2 Unique Addresses"].max(),
        }

        # Calculate SRAM energy and area
        l1_energy = (log_data[key]["l1_read_count"] * ACTIVE_ENERGY["sram"] + log_data[key]["l1_write_count"] * ACTIVE_ENERGY["sram"]) * 8 * 32
        l2_energy = (log_data[key]["l2_read_count"] * ACTIVE_ENERGY["sram"] + log_data[key]["l2_write_count"] * ACTIVE_ENERGY["sram"]) * 8 * 32
        log_data[key]["l1_sram_energy"] = l1_energy
        log_data[key]["l2_sram_energy"] = l2_energy

        l1_cap = log_data[key]["l1_unique_addresses"] * 8 * 32
        l2_cap = log_data[key]["l2_unique_addresses"] * 8 * 32
        log_data[key]["l1_capacity"] = np.power(2, np.ceil(np.log2(l1_cap)))
        log_data[key]["l2_capacity"] = np.power(2, np.ceil(np.log2(l2_cap)))
        log_data[key]["l1_sram_area"] = log_data[key]["l1_capacity"] * AREA["sram"]
        log_data[key]["l2_sram_area"] = log_data[key]["l2_capacity"] * AREA["sram"]

    # Load detailed lifetime data
    for key, df in log_dfs.items():
        if verbose:
            print(f"Processing {key}...")

        l1_file = glob.glob(os.path.join(logs_dir, key, "*processed_l1.csv"))
        l2_file = glob.glob(os.path.join(logs_dir, key, "*processed_l2.csv"))

        l1_df = pd.read_csv(l1_file[0]) if l1_file else None
        l2_df = pd.read_csv(l2_file[0]) if l2_file else None

        if l1_df is None or l2_df is None:
            if verbose:
                print(f"Warning: Missing processed files for {key}")
            continue

        log_data[key]["l1_lifetime_count"] = l1_df.shape[0]
        log_data[key]["l2_lifetime_count"] = l2_df.shape[0]

        l1_retention = get_retention(log_data[key]["l1_write_freq"])
        l2_retention = get_retention(log_data[key]["l2_write_freq"])

        if verbose:
            print(f"L1 write freq: {log_data[key]['l1_write_freq']}, retention: {l1_retention}")
            print(f"L2 write freq: {log_data[key]['l2_write_freq']}, retention: {l2_retention}")

        # Calculate retention ratios
        if not l1_df.empty:
            l1_retention_counts = {
                "silicon": (l1_df["lifetime_ns"] / 1e3 < l1_retention["silicon"]).sum(),
                "hybrid": ((l1_df["lifetime_ns"] / 1e3 >= l1_retention["silicon"]) & (l1_df["lifetime_ns"] / 1e3 < l1_retention["hybrid"])).sum(),
                "edram": (l1_df["lifetime_ns"] / 1e3 >= l1_retention["hybrid"]).sum()
            }
            log_data[key]["l1_retention_ratios"] = {k: v / l1_df.shape[0] for k, v in l1_retention_counts.items()}
        else:
            log_data[key]["l1_retention_ratios"] = {"silicon": 1.0, "hybrid": 0.0, "edram": 0.0}

        if not l2_df.empty:
            l2_retention_counts = {
                "silicon": (l2_df["lifetime_ns"] / 1e3 < l2_retention["silicon"]).sum(),
                "hybrid": ((l2_df["lifetime_ns"] / 1e3 >= l2_retention["silicon"]) & (l2_df["lifetime_ns"] / 1e3 < l2_retention["hybrid"])).sum(),
                "edram": (l2_df["lifetime_ns"] / 1e3 >= l2_retention["hybrid"]).sum()
            }
            log_data[key]["l2_retention_ratios"] = {k: v / l2_df.shape[0] for k, v in l2_retention_counts.items()}
        else:
            log_data[key]["l2_retention_ratios"] = {"silicon": 1.0, "hybrid": 0.0, "edram": 0.0}

    # Calculate heterogeneous memory metrics
    for key in log_data.keys():
        l1_capacity = log_data[key]["l1_capacity"]
        l2_capacity = log_data[key]["l2_capacity"]

        l1_mix = {mem_type: log_data[key]["l1_retention_ratios"][mem_type] * l1_capacity for mem_type in log_data[key]["l1_retention_ratios"].keys()}
        l2_mix = {mem_type: log_data[key]["l2_retention_ratios"][mem_type] * l2_capacity for mem_type in log_data[key]["l2_retention_ratios"].keys()}

        # Calculate area
        l1_area = np.sum([l1_mix[k] * AREA[k] for k in l1_mix.keys()])
        l2_area = np.sum([l2_mix[k] * AREA[k] for k in l2_mix.keys()])
        log_data[key]["l1_area"] = l1_area
        log_data[key]["l2_area"] = l2_area

        log_data[key]["l1_area_savings"] = l1_area / log_data[key]["l1_sram_area"]
        log_data[key]["l2_area_savings"] = l2_area / log_data[key]["l2_sram_area"]

        if verbose:
            print(f"{key} L1 Area Savings: {log_data[key]['l1_sram_area'] / l1_area:.3f}x")
            print(f"{key} L2 Area Savings: {log_data[key]['l2_sram_area'] / l2_area:.3f}x")

        # Calculate energy
        l1_energy = 0
        l2_energy = 0

        l1_energy += log_data[key]["l1_retention_ratios"]["silicon"] * ACTIVE_ENERGY["silicon"] * (log_data[key]["l1_read_count"] + log_data[key]["l1_write_count"]) * 8 * 32
        l2_energy += log_data[key]["l2_retention_ratios"]["silicon"] * ACTIVE_ENERGY["silicon"] * (log_data[key]["l2_read_count"] + log_data[key]["l2_write_count"]) * 8 * 32

        l1_energy += log_data[key]["l1_retention_ratios"]["hybrid"] * ACTIVE_ENERGY["hybrid"] * (log_data[key]["l1_read_count"] + log_data[key]["l1_write_count"]) * 8 * 32
        l2_energy += log_data[key]["l2_retention_ratios"]["hybrid"] * ACTIVE_ENERGY["hybrid"] * (log_data[key]["l2_read_count"] + log_data[key]["l2_write_count"]) * 8 * 32

        l1_energy += log_data[key]["l1_retention_ratios"]["edram"] * ACTIVE_ENERGY["sram"] * (log_data[key]["l1_read_count"] + log_data[key]["l1_write_count"]) * 8 * 32
        l2_energy += log_data[key]["l2_retention_ratios"]["edram"] * ACTIVE_ENERGY["sram"] * (log_data[key]["l2_read_count"] + log_data[key]["l2_write_count"]) * 8 * 32

        log_data[key]["l1_energy"] = l1_energy
        log_data[key]["l2_energy"] = l2_energy
        log_data[key]["l1_energy_savings"] = l1_energy / log_data[key]["l1_sram_energy"]
        log_data[key]["l2_energy_savings"] = l2_energy / log_data[key]["l2_sram_energy"]

        if verbose:
            print(f"{key} L1 Energy Savings: {log_data[key]['l1_sram_energy'] / l1_energy:.3f}x")
            print(f"{key} L2 Energy Savings: {log_data[key]['l2_sram_energy'] / l2_energy:.3f}x")

    # Calculate averages
    if log_data:
        l1_area_savings = np.mean([log_data[key]["l1_area_savings"] for key in log_data.keys()])
        l2_area_savings = np.mean([log_data[key]["l2_area_savings"] for key in log_data.keys()])
        l1_energy_savings = np.mean([log_data[key]["l1_energy_savings"] for key in log_data.keys()])
        l2_energy_savings = np.mean([log_data[key]["l2_energy_savings"] for key in log_data.keys()])

        if verbose:
            print(f"\nAverage L1 Area Savings: {l1_area_savings:.2f}x")
            print(f"Average L2 Area Savings: {l2_area_savings:.2f}x")
            print(f"Average L1 Energy Savings: {l1_energy_savings:.2f}x")
            print(f"Average L2 Energy Savings: {l2_energy_savings:.2f}x")

        # Generate plots
        generate_gpgpu_plots(log_data, output_path, exclude_workloads, verbose)

    return log_data


def generate_gpgpu_plots(log_data, output_path, exclude_workloads, verbose=False):
    """Generate GPGPU comparison plots."""
    # Remove excluded workloads
    log_data_filtered = {k: v for k, v in log_data.items() if k not in exclude_workloads}

    if not log_data_filtered:
        print("Warning: No workloads to plot after filtering")
        return

    # Create comparison DataFrames
    l1_compare_df = pd.DataFrame({
        "Workload": list(log_data_filtered.keys()),
        "SRAM Energy": [log_data_filtered[key]["l1_sram_energy"] for key in log_data_filtered.keys()],
        "SRAM Area": [log_data_filtered[key]["l1_sram_area"] for key in log_data_filtered.keys()],
        "Heterogeneous Energy": [log_data_filtered[key]["l1_energy"] for key in log_data_filtered.keys()],
        "Heterogeneous Area": [log_data_filtered[key]["l1_area"] for key in log_data_filtered.keys()]
    })

    l2_compare_df = pd.DataFrame({
        "Workload": list(log_data_filtered.keys()),
        "SRAM Energy": [log_data_filtered[key]["l2_sram_energy"] for key in log_data_filtered.keys()],
        "SRAM Area": [log_data_filtered[key]["l2_sram_area"] for key in log_data_filtered.keys()],
        "Heterogeneous Energy": [log_data_filtered[key]["l2_energy"] for key in log_data_filtered.keys()],
        "Heterogeneous Area": [log_data_filtered[key]["l2_area"] for key in log_data_filtered.keys()]
    })

    l1_compare_df.sort_values(by="Workload", inplace=True)
    l2_compare_df.sort_values(by="Workload", inplace=True)

    x_labels = ["BERT", "GPT-J", "Llama-vision", "Llama-3.2", "2DConv", "3DConv", "ResNet-18", "ResNet-50", "Stab.-Diff."]
    x_labels = x_labels[:len(l1_compare_df)]  # Adjust based on actual data

    # Plot 1: Energy and Area KPI comparison
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(8, 6))
    bar_width = 0.35
    x_pos = np.arange(len(l1_compare_df))

    # L1 Energy
    ax1.bar(x_pos - bar_width/2, l1_compare_df["SRAM Energy"] / 1e15, bar_width, label='SRAM', color='#59B3A9')
    ax1.bar(x_pos + bar_width/2, l1_compare_df["Heterogeneous Energy"] / 1e15, bar_width, label='Het.', color='#e04f39')
    ax1.set_ylabel('Energy (J)')
    ax1.set_title('(a) L1 Cache Energy Comparison')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels, rotation=45, ha='right')
    ax1.legend(fontsize='small')
    ax1.set_yscale('log')

    # L1 Area
    ax2.bar(x_pos - bar_width/2, l1_compare_df["SRAM Area"], bar_width, label='SRAM', color='#59B3A9')
    ax2.bar(x_pos + bar_width/2, l1_compare_df["Heterogeneous Area"], bar_width, label='Het.', color='#e04f39')
    ax2.set_ylabel('Area (μm²)')
    ax2.set_title('(b) L1 Cache Area Comparison')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(x_labels, rotation=45, ha='right')
    ax2.legend(fontsize='small')
    ax2.set_yscale('log')

    # L2 Energy
    ax3.bar(x_pos - bar_width/2, l2_compare_df["SRAM Energy"] / 1e15, bar_width, label='SRAM', color='#59B3A9')
    ax3.bar(x_pos + bar_width/2, l2_compare_df["Heterogeneous Energy"] / 1e15, bar_width, label='Het.', color='#e04f39')
    ax3.set_ylabel('Energy (J)')
    ax3.set_title('(c) L2 Cache Energy Comparison')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(x_labels, rotation=45, ha='right')
    ax3.legend(fontsize='small')
    ax3.set_yscale('log')

    # L2 Area
    ax4.bar(x_pos - bar_width/2, l2_compare_df["SRAM Area"], bar_width, label='SRAM', color='#59B3A9')
    ax4.bar(x_pos + bar_width/2, l2_compare_df["Heterogeneous Area"], bar_width, label='Het.', color='#e04f39')
    ax4.set_ylabel('Area (μm²)')
    ax4.set_title('(d) L2 Cache Area Comparison')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(x_labels, rotation=45, ha='right')
    ax4.legend(fontsize='small')
    ax4.set_yscale('log')

    plt.tight_layout()
    filename = os.path.join(output_path, "gpu_hetero_kpi.svg")
    fig.savefig(filename, format='svg')
    if verbose:
        print(f"Saved plot to {filename}")
    plt.close()

    # Plot 2: Heterogeneous retention ratios
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3))

    workloads = list(log_data_filtered.keys())
    l1_silicon_ratios = [log_data_filtered[key]["l1_retention_ratios"]["silicon"] * 100 for key in workloads]
    l1_hybrid_ratios = [log_data_filtered[key]["l1_retention_ratios"]["hybrid"] * 100 for key in workloads]
    l1_edram_ratios = [log_data_filtered[key]["l1_retention_ratios"]["edram"] * 100 for key in workloads]

    l2_silicon_ratios = [log_data_filtered[key]["l2_retention_ratios"]["silicon"] * 100 for key in workloads]
    l2_hybrid_ratios = [log_data_filtered[key]["l2_retention_ratios"]["hybrid"] * 100 for key in workloads]
    l2_edram_ratios = [log_data_filtered[key]["l2_retention_ratios"]["edram"] * 100 for key in workloads]

    x = np.arange(len(workloads))
    bar_width = 0.6

    # L1 Cache
    ax1.bar(x, l1_silicon_ratios, bar_width, label='Si-GCRAM', color='#E04F39')
    ax1.bar(x, l1_hybrid_ratios, bar_width, bottom=l1_silicon_ratios, label='Hybrid-GCRAM', color='#279989')
    ax1.bar(x, l1_edram_ratios, bar_width, bottom=np.array(l1_silicon_ratios) + np.array(l1_hybrid_ratios), label='eDRAM', color='#F9A44A')
    ax1.set_title('(a) L1 Heterogeneous Compositions (%)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, rotation=45, ha='right')
    ax1.set_ylim(0, 100)

    # L2 Cache
    ax2.bar(x, l2_silicon_ratios, bar_width, label='Si-GCRAM', color='#E04F39')
    ax2.bar(x, l2_hybrid_ratios, bar_width, bottom=l2_silicon_ratios, label='Hybrid-GCRAM', color='#279989')
    ax2.bar(x, l2_edram_ratios, bar_width, bottom=np.array(l2_silicon_ratios) + np.array(l2_hybrid_ratios), label='eDRAM', color='#F9A44A')
    ax2.set_title('(b) L2 Heterogeneous Compositions (%)')
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, rotation=45, ha='right')
    ax2.set_ylim(0, 100)

    fig.legend(handles=ax2.get_legend_handles_labels()[0], labels=ax2.get_legend_handles_labels()[1],
               loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.07), fontsize='small')

    plt.tight_layout()
    filename = os.path.join(output_path, "gpu_hetero.svg")
    fig.savefig(filename, format='svg', bbox_inches='tight')
    if verbose:
        print(f"Saved plot to {filename}")
    plt.close()


# ============================================================================
# Systolic Array Processing
# ============================================================================

def process_systolic_array(array_size_file, output_path, verbose=False):
    """Process systolic array profiling data."""
    if verbose:
        print(f"Processing Systolic Array data from {array_size_file}...")

    if not os.path.exists(array_size_file):
        print(f"Warning: {array_size_file} not found, skipping Systolic Array processing")
        return None

    array_df = pd.read_csv(array_size_file)

    buffer_name_map = {
        "ifmap": "(a) Input Activations",
        "ofmap": "(c) Output Activations",
        "weight": "(b) Weights"
    }

    unique_buffers = array_df['buffer'].unique()
    fig, axes = plt.subplots(1, len(unique_buffers), figsize=(2.7 * len(unique_buffers), 2.25), sharey=True)

    if len(unique_buffers) == 1:
        axes = [axes]

    for i, buf in enumerate(unique_buffers):
        sub_df = array_df[array_df['buffer'] == buf]
        axes[i].plot(sub_df['array_size'], sub_df['avg'], marker='o', label='Average')
        axes[i].plot(sub_df['array_size'], sub_df['max'], marker='s', label='Maximum')
        axes[i].set_title(f"{buffer_name_map.get(buf, buf)}", fontsize=13)
        axes[i].set_xlabel('Systolic Array Size (n*n)', fontsize=12)
        if i == 0:
            axes[i].set_ylabel('Lifetime (μs)', fontsize=12)
        axes[i].set_xticks([32, 64, 128, 256])
        axes[i].legend(fontsize='small')

    plt.tight_layout()
    filename = os.path.join(output_path, "array_size.svg")
    fig.savefig(filename, format='svg', bbox_inches='tight')
    if verbose:
        print(f"Saved plot to {filename}")
    plt.close()

    return array_df


# ============================================================================
# Main Function
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='GainSight HPCA Post Processing Script',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all data types
  python postprocess.py --all --output ./output

  # Process only SCALE-Sim data
  python postprocess.py --scalesim --detail scalesim_detail.csv --output ./output

  # Process GPGPU data with verbose output
  python postprocess.py --gpgpu --logs-dir logs/ --merged-data merged_data_new.csv -v

  # Process systolic array data
  python postprocess.py --systolic --array-size array_size.csv --output ./output
        """
    )

    # General options
    parser.add_argument('-v', '--verbose', action='store_true', help='Enable verbose output')
    parser.add_argument('-o', '--output', type=str, default='./output', help='Output directory for plots (default: ./output)')

    # Processing mode selection
    parser.add_argument('--all', action='store_true', help='Process all data types')
    parser.add_argument('--scalesim', action='store_true', help='Process SCALE-Sim data')
    parser.add_argument('--gpgpu', action='store_true', help='Process GPGPU data')
    parser.add_argument('--systolic', action='store_true', help='Process Systolic Array data')

    # SCALE-Sim options
    parser.add_argument('--detail', type=str, default='scalesim_detail.csv', help='SCALE-Sim detailed CSV file (default: scalesim_detail.csv)')

    # GPGPU options
    parser.add_argument('--logs-dir', type=str, default='logs/', help='GPGPU logs directory (default: logs/)')
    parser.add_argument('--merged-data', type=str, default='merged_data_new.csv', help='Merged data CSV file (default: merged_data_new.csv)')
    parser.add_argument('--exclude', type=str, nargs='*', default=['llama-3-8b'], help='Workloads to exclude (default: llama-3-8b)')

    # Systolic Array options
    parser.add_argument('--array-size', type=str, default='array_size.csv', help='Array size CSV file (default: array_size.csv)')

    args = parser.parse_args()

    # Create output directory if it doesn't exist
    os.makedirs(args.output, exist_ok=True)

    # Determine what to process
    process_all = args.all or not (args.scalesim or args.gpgpu or args.systolic)

    # Process SCALE-Sim
    if args.scalesim or process_all:
        if os.path.exists(args.detail):
            print("=" * 80)
            print("Processing SCALE-Sim data...")
            print("=" * 80)
            process_scalesim(args.detail, args.output, args.verbose)
        else:
            print(f"Skipping SCALE-Sim: {args.detail} not found")

    # Process GPGPU
    if args.gpgpu or process_all:
        if os.path.exists(args.logs_dir):
            print("\n" + "=" * 80)
            print("Processing GPGPU data...")
            print("=" * 80)
            process_gpgpu(args.logs_dir, args.merged_data, args.output, args.exclude, args.verbose)
        else:
            print(f"Skipping GPGPU: {args.logs_dir} not found")

    # Process Systolic Array
    if args.systolic or process_all:
        if os.path.exists(args.array_size):
            print("\n" + "=" * 80)
            print("Processing Systolic Array data...")
            print("=" * 80)
            process_systolic_array(args.array_size, args.output, args.verbose)
        else:
            print(f"Skipping Systolic Array: {args.array_size} not found")

    print("\n" + "=" * 80)
    print(f"Processing complete! Plots saved to {args.output}")
    print("=" * 80)


if __name__ == '__main__':
    main()
