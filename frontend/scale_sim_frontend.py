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

import pandas as pd
import os
import json
import numpy as np

"""
scale_sim_frontend.py

Module for processing Scale-Sim workload data to produce frontend JSON summaries.

Provides functions to load gain cell retention and area-power data, process workload logs,
convert objects to JSON serializable forms, and aggregate results.

"""

project_root = os.environ.get("PROJECT_ROOT", os.path.join(
    os.path.dirname(__file__), ".."))
scale_sim_log_dir = os.path.join(project_root, "scalesim_logs")
scale_sim_output_dir = os.path.join(project_root, "scalesim_logs", "scale-sim-processed")
area_efficiency = 0.6
subdivisions = ["ifmap", "ofmap", "filter"]

def get_freq_retention(gc_list_path: str = None) -> dict:
    """Load and convert gain cell frequency retention data.

    Reads JSON gain cell list and converts to NumPy arrays for write frequencies and retention times.

    Args:
        gc_list_path (str): Path to gain cell frequency retention JSON. Defaults to None.

    Returns:
        dict: Dictionary with keys 'write_freq', 'hybrid_retention', 'oxide_retention' containing numpy arrays.
    """
    if gc_list_path is None:
        gc_list_path = os.path.join(
            os.path.dirname(__file__), "simple_gc_list.json")

    freq_retention_dict = None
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
    return {
        "write_freq": write_freq,
        "hybrid_retention": hybrid_retention,
        "oxide_retention": oxide_retention
    }

def get_area_power(area_power_dict_path: str = None) -> tuple:
    """Load area and power dictionaries from JSON file.

    Args:
        area_power_dict_path (str): Path to area-power JSON dict. Defaults to None.

    Returns:
        tuple: Two dictionaries (gain_cell_size, gain_cell_power) mapping device names to area and power values.
    """
    if area_power_dict_path is None:
        area_power_dict_path = os.path.join(
            os.path.dirname(__file__), "area_power.json")
    with open(area_power_dict_path, "r") as f:
        area_power_list = list(json.load(f).items())
        gain_cell_size = {
            i[0]: i[1].get("area", 0) for i in area_power_list}
        gain_cell_power = {
            i[0]: i[1].get("power", 0) for i in area_power_list}
        return gain_cell_size, gain_cell_power

def get_full_path(workload_name: str, workload_size: str, dataflow: str) -> str:
    """Construct full path to Scale-Sim log directory for a given workload.

    Args:
        workload_name (str): Name of the workload.
        workload_size (str): Size identifier of the workload.
        dataflow (str): Dataflow type string.

    Returns:
        str: Full filesystem path to the workload's Scale-Sim logs.
    """
    return os.path.join(scale_sim_log_dir, f"{workload_name}_{workload_size}_{dataflow}")


def convert_to_json_serializable(obj: object) -> object:
    """Convert NumPy types to native Python types for JSON serialization.

    Handles numpy integers, floats, arrays, dicts, and lists by converting them
    to native Python integers, floats, lists, and dicts.

    Args:
        obj (object): The object to convert (list, dict, numpy types).

    Returns:
        object: JSON-serializable version of the input object.
    """
    if isinstance(obj, (np.integer, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_to_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_json_serializable(i) for i in obj]
    else:
        return obj


def process_workload(full_path: str) -> dict:
    """Process a Scale-Sim workload directory and generate frontend JSON summary.

    Loads aggregate and detail CSVs for each layer, computes write frequencies,
    refresh counts, area, and energy for different gain cell devices, and dumps
    the results to a JSON file.

    Args:
        full_path (str): Filesystem path to the workload logs directory.

    Returns:
        dict: JSON-serializable dictionary summarizing the workload results.
    """
    freq_retention_dict = get_freq_retention()
    gain_cell_size, gain_cell_power = get_area_power()

    # Cell 2: import data
    workload_name = os.path.basename(full_path)
    workload_name_split = workload_name.split("_")
    dataflow = workload_name_split[-1]
    workload_size = workload_name_split[-2]
    workload_name = "_".join(workload_name_split[:-2])
    print(f"Processing {workload_name} with size {workload_size} and dataflow {dataflow}")
    layers = [d for d in os.listdir(full_path) if os.path.isdir(
        os.path.join(full_path, d))]
    layers.sort()

    print(f"Loading data from {len(layers)} layers")
    aggregate_data = {
        layer: pd.read_csv(os.path.join(
            full_path, layer, f"{layer}_aggregate_data.csv"))
        for layer in layers
    }
    detail_data = {
        layer: pd.read_csv(os.path.join(full_path, layer, f"{layer}_lifetime_data.csv"),
                           header=None,
                           names=["subdivision", "address", "lifetime_cycles"])
        for layer in layers
    }
    print(f"Loaded data from {len(layers)} layers")

    # Cell 3: process data
    # Add the layer name to both aggregate and detail dataframes as a new column
    # TODO: frquency adjustments, right now assumed to be 1GHz
    # All lifetimes assumed to be in nanoseconds
    # All read and write frequencies assumed to be in MHz

    # This new column will be the first column in the dataframe
    for layer in layers:
        # Drop the rows in detail_data where the lifetime is not positive
        detail_data[layer] = detail_data[layer][detail_data[layer]['lifetime_cycles'] > 0]
        # Add the layer name as a new column
        aggregate_data[layer]['layer'] = layer
        detail_data[layer]['layer'] = layer
        # Concatenate the layer column with the subdivision column and call it 'kernel_id'
        aggregate_data[layer]['kernel_id'] = aggregate_data[layer]['layer'] + \
            "_" + aggregate_data[layer]['subdivision']
        detail_data[layer]['kernel_id'] = detail_data[layer]['layer'] + \
            "_" + detail_data[layer]['subdivision']
        # Move the 'kernel_id' column to the first position
        # and the 'layer' column to the second position
        aggregate_data[layer] = \
            aggregate_data[layer][['kernel_id', 'layer'] +
            [col for col in aggregate_data[layer].columns \
                if col not in ['kernel_id', 'layer']]]
        detail_data[layer] = \
            detail_data[layer][['kernel_id', 'layer'] +
            [col for col in detail_data[layer].columns \
                if col not in ['kernel_id', 'layer']]]
        detail_data[layer]['lifetime_ns'] = detail_data[layer]['lifetime_cycles']
    print(f"Processed data from {len(layers)} layers, total {sum([len(aggregate_data[layer]) for layer in layers])} aggregate rows and {sum([len(detail_data[layer]) for layer in layers])} detail rows")
    # exit(0)

    # Cell 4
    # Concatenate all aggregate dataframes into one
    # Put layer_name as the first column
    aggregate_data_combined = pd.concat(aggregate_data.values(), ignore_index=True)
    detail_data_combined = pd.concat(detail_data.values(), ignore_index=True)
    # Drop NaN values in any column
    aggregate_data_combined = aggregate_data_combined.dropna(how='any')
    detail_data_combined = detail_data_combined.dropna(how='any')
    # Reset Indices
    aggregate_data_combined = aggregate_data_combined.reset_index(drop=True)
    detail_data_combined = detail_data_combined.reset_index(drop=True)
    aggregate_data_csv_path = os.path.join(
        scale_sim_output_dir, f"{workload_name}_{workload_size}.sim_{dataflow}_aggregate.csv")
    aggregate_data_combined.to_csv(aggregate_data_csv_path, index=False)
    # if len(detail_data_combined) < 200000000:
    # detail_data_combined.to_csv(os.path.join(
    #     scale_sim_output_dir, f"{workload_name}_{workload_size}.sim_{dataflow}_detail.csv"), index=False)
    # Convert to dask dataframe
    # Only keep the rows with indices divisible by 20
    # print dimension of detailedata_combined
    print(f"Concatenated aggregate data to {len(detail_data_combined)} rows")
    # print(detail_data_combined.columns.tolist())
    # print largest lifetime_ns
    # print(f"Largest lifetime_ns: {detail_data_combined['lifetime_ns'].max()}")
    # detail_data_combined.to_csv(os.path.join(
    #     scale_sim_output_dir, f"{workload_name}_{workload_size}.sim_{dataflow}_detail.csv"), index=False)
    # # print row headers
    # print(f"Written concatenated data to {scale_sim_output_dir}")

    # Cell 7
    # write_freq_max = aggregate_data_combined["write freq"].max()
    write_freq_max_dict = {
        "all": aggregate_data_combined["write freq"].max(),
        "ifmap": aggregate_data_combined[aggregate_data_combined["subdivision"] == "ifmap"]["write freq"].max(),
        "ofmap": aggregate_data_combined[aggregate_data_combined["subdivision"] == "ofmap"]["write freq"].max(),
        "filter": aggregate_data_combined[aggregate_data_combined["subdivision"] == "filter"]["write freq"].max(),
    }
    refresh_dict = {
        "all": {},
        "ifmap": {},
        "ofmap": {},
        "filter": {},
    }
    for key, value in write_freq_max_dict.items():
        if value > freq_retention_dict["write_freq"].max():
            write_freq_index = len(freq_retention_dict["write_freq"]) - 1
        else:
            write_freq_index = np.where(
                freq_retention_dict["write_freq"] >= value)[0][0]
    # if write_freq_max > freq_retention_dict["write_freq"].max():
    #     write_freq_index = len(freq_retention_dict["write_freq"]) - 1
    # else:
    #     write_freq_index = np.where(
    #         freq_retention_dict["write_freq"] >= write_freq_max)[0][0]
        gc_retention = {
            "silicon": 1,
            "edram": 204.8,
            "hybrid": freq_retention_dict["hybrid_retention"][write_freq_index],
            "oxide": freq_retention_dict["oxide_retention"][write_freq_index],
        }

        # Cell 8
        # analyze refresh
        refreshes = {
            "silicon": 0,
            "hybrid": 0,
            "oxide": 0,
            "edram": 0,
        }
        for device, i in zip(gc_retention.keys(), range(len(gc_retention))):
            if key == "all":
                lifetime = detail_data_combined["lifetime_cycles"].to_numpy() / 1e3
            else:
                lifetime = detail_data_combined[detail_data_combined["subdivision"] == key]["lifetime_cycles"].to_numpy() / 1e3
            refresh = np.sum(np.floor(lifetime / gc_retention[device]))
            if key == "all":
                print(f"lifetime counts: {len(lifetime)}, max lifetime: {np.max(lifetime)}")
                print(f"Device: {device}, Lifetime: {lifetime}, Refresh: {refresh}")
            refreshes[device] += refresh
        refresh_dict[key] = refreshes
    print("Finished calculating refreshes")

    # Cell 9
    # analyze area
    try:
        unique_addresses = aggregate_data_combined["unique addresses"].to_numpy()
        bit_size = np.max(unique_addresses) * 8
        bit_size_dict = {
            "all": np.max(aggregate_data_combined["unique addresses"].to_numpy()) * 8,
            "ifmap": np.max(aggregate_data_combined[aggregate_data_combined["subdivision"] == "ifmap"]["unique addresses"].to_numpy()) * 8,
            "ofmap": np.max(aggregate_data_combined[aggregate_data_combined["subdivision"] == "ofmap"]["unique addresses"].to_numpy()) * 8,
            "filter": np.max(aggregate_data_combined[aggregate_data_combined["subdivision"] == "filter"]["unique addresses"].to_numpy()) * 8,
        }
        for key, value in bit_size_dict.items():
            value_rounded = np.ceil(2 ** np.ceil(np.log2(value)))
            bit_size_dict[key] = value_rounded
        area = np.zeros(len(gain_cell_size))
        area_dict = {
            "all": area,
            "ifmap": area,
            "ofmap": area,
            "filter": area,
        }

        for key, value in bit_size_dict.items():
            for i, cell in enumerate(gain_cell_size.keys()):
                area_dict[key][i] = gain_cell_size[cell] * value

        area_keys = ["sram", "silicon", "hybrid",
                     "planar_oxide", "stacked_oxide", "edram"]
        area = {key: area[i] for key, i in zip(area_keys, range(len(area_keys)))}

        area_dict = {
            subdivision: {
                key: area_dict[subdivision][i]
                for key, i in zip(area_keys, range(len(area_keys)))
            }
            for subdivision in area_dict.keys()
        }
        print("Finished calculating area")
    except Exception as e:
        print(f"Error calculating area: {e}")
        area = None

    # Cell 10
    try:
        # total_writes = np.sum(
        #     aggregate_data_combined["num writes"].to_numpy())
        # total_reads = np.sum(
        #     aggregate_data_combined["num reads"].to_numpy())
        write_dict = {
            "all": np.sum(aggregate_data_combined["num writes"].to_numpy()),
            "ifmap": np.sum(aggregate_data_combined[aggregate_data_combined["subdivision"] == "ifmap"]["num writes"].to_numpy()),
            "ofmap": np.sum(aggregate_data_combined[aggregate_data_combined["subdivision"] == "ofmap"]["num writes"].to_numpy()),
            "filter": np.sum(aggregate_data_combined[aggregate_data_combined["subdivision"] == "filter"]["num writes"].to_numpy()),
        }
        read_dict = {
            "all": np.sum(aggregate_data_combined["num reads"].to_numpy()),
            "ifmap": np.sum(aggregate_data_combined[aggregate_data_combined["subdivision"] == "ifmap"]["num reads"].to_numpy()),
            "ofmap": np.sum(aggregate_data_combined[aggregate_data_combined["subdivision"] == "ofmap"]["num reads"].to_numpy()),
            "filter": np.sum(aggregate_data_combined[aggregate_data_combined["subdivision"] == "filter"]["num reads"].to_numpy()),
        }

        energy_dict = {
            "all": {},
            "ifmap": {},
            "ofmap": {},
            "filter": {},
        }

        for key, total_writes, total_reads in zip(write_dict.keys(), write_dict.values(), read_dict.values()):
            energy = {}
            energy["sram"] = (total_writes + total_reads) * gain_cell_power["sram"] * 8
            energy["silicon"] = \
                (total_writes + total_reads + refreshes["silicon"]) * \
                gain_cell_power["silicon"] * 8
            energy["hybrid"] = \
                (total_writes + total_reads + refreshes["hybrid"]) * \
                gain_cell_power["hybrid"] * 8
            energy["edram"] = \
                (total_writes + total_reads * 2 + refreshes["edram"]) * \
                gain_cell_power["edram"] * 8
            energy_dict[key] = energy

        print("Finished calculating energy")
    except Exception as e:
        print(f"Error calculating energy: {e}")
        energy = None

    result = convert_to_json_serializable({
        "Name": "_".join([workload_name, workload_size, dataflow]),
        "Specification": {
            "Workload": workload_name,
            "Size": workload_size,
            "Dataflow": dataflow,
        },
        "Lifetime Count": detail_data_combined["lifetime_cycles"].count(),
        "Write Frequency": write_freq_max_dict,
        "Refresh Count": refresh_dict,
        "Area": area_dict,
        "Energy": energy_dict,
    })

    # Dump to JSON
    output_path = os.path.join(
        scale_sim_output_dir, f"{workload_name}_{workload_size}.frontend_{dataflow}.json")
    with open(output_path, "w") as f:
        json.dump(result, f, indent=4)
    print(f"Output written to {output_path}")
    return result

if __name__ == "__main__":
    # Read the only command line argument for the parent directory
    import sys
    assert len(sys.argv) == 2, "Please provide the parent directory as an argument."
    parent_dir = sys.argv[1]
    # Process all logs in the parent directory
    process_workload(parent_dir)
