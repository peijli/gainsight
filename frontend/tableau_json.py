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
tableau_json.py

Module for reformatting frontend JSON results into a tabular DataFrame format suitable for CSV export.

Provides the `reformat_data` function to convert nested JSON objects into a flat list of records.
"""

import os
import sys
import numpy as np
import pandas as pd
import json

def reformat_data(data: list) -> list:
    """Convert a list of frontend JSON dictionaries into a flat list of rows for CSV export.

    Iterates over JSON objects containing L1/L2 cache metrics and extracts fields for each device type.
    Constructs a row for each combination of cache level and device type with Name, Date, Time, Cache Level,
    Type, Refresh, Area, and Energy fields.

    Args:
        data (list): List of JSON-loaded dictionaries with frontend analysis results.

    Returns:
        list: List of dicts, each representing a row suitable for pandas DataFrame creation and CSV export.
    """
    # Create a list to hold the reformatted data
    reformatted_data = []

    # Iterate through each JSON object in the data list
    for json_obj in data:
        name = json_obj["Name"]
        date = json_obj["Date"]
        time = json_obj["Time"]

        # Extract L1 and L2 data
        for cache_level in ["L1", "L2"]:
            # refreshes = json_obj[f"{cache_level} Refreshes"]
            area = json_obj[f"{cache_level} Area"]
            energy = json_obj[f"{cache_level} Energy"]
            refreshes = json_obj[f"{cache_level} Refreshes"]
            
            # Iterate through each type (sram, silicon, hybrid)
            for type_key in energy.keys():
                if type_key == "sram":
                    refresh = 0
                elif type_key == "silicon":
                    refresh = refreshes["5nm Silicon"]
                elif type_key == "hybrid":
                    refresh = refreshes["Hybrid"]
                else:
                    continue
                # Create a new row for the DataFrame
                row = {
                    "Name": name,
                    "Date": date,
                    "Time": time,
                    "Cache Level": cache_level,
                    "Type": type_key,
                    "Refresh": refresh,
                    "Area": area[type_key],
                    "Energy": energy[type_key]
                }
                # Append the row to the reformatted data list
                reformatted_data.append(row)
    # Return the reformatted data

    return reformatted_data


if __name__ == "__main__":
    # Look for all json files in the directory this script is in
    directory = os.path.dirname(__file__)
    # json_files = [f for f in os.listdir(directory) if f.endswith('.json')]
    project_root = os.environ.get("PROJECT_ROOT", os.path.join(directory, ".."))
    
    # Define the base directory
    input_file_prefix = os.path.join(project_root, "logs")

    # Create the python list of json files (changing .sim.csv to .json)
    json_files = [
        f"{input_file_prefix}/bert-base-uncased/bert-base-uncased_2025-03-20_02-39-26.frontend.json",
        f"{input_file_prefix}/bert-base-uncased/bert-base-uncased_2025-03-20_02-53-50.frontend.json",
        f"{input_file_prefix}/gpt-j-6b/gpt-j-6b_2025-03-19_07-05-39.frontend.json",
        f"{input_file_prefix}/llama-3.2-1b/llama-3.2-1b_2025-03-19_04-14-04.frontend.json",
        f"{input_file_prefix}/llama-3.2-11b-vision/llama-3.2-11b-vision_2025-03-20_02-39-26.frontend.json",
        f"{input_file_prefix}/llama-3.2-11b-vision/llama-3.2-11b-vision_2025-03-20_03-12-25.frontend.json",
        f"{input_file_prefix}/polybench-2DConvolution/polybench-2DConvolution_2025-03-20_02-39-26.frontend.json",
        f"{input_file_prefix}/polybench-2DConvolution/polybench-2DConvolution_2025-03-20_08-53-52.frontend.json",
        f"{input_file_prefix}/polybench-2mm/polybench-2mm_2025-03-18_19-39-00.frontend.json",
        f"{input_file_prefix}/polybench-3DConvolution/polybench-3DConvolution_2025-03-20_02-39-26.frontend.json",
        f"{input_file_prefix}/polybench-3DConvolution/polybench-3DConvolution_2025-03-20_02-41-17.frontend.json",
        f"{input_file_prefix}/polybench-3mm/polybench-3mm_2025-03-18_02-02-44.frontend.json",
        f"{input_file_prefix}/polybench-adi/polybench-adi_2025-03-18_02-02-44.frontend.json",
        f"{input_file_prefix}/polybench-atax/polybench-atax_2025-03-18_02-02-44.frontend.json",
        f"{input_file_prefix}/polybench-bicg/polybench-bicg_2025-03-18_02-02-44.frontend.json",
        f"{input_file_prefix}/polybench-fdtd2d/polybench-fdtd2d_2025-03-18_02-39-12.frontend.json",
        f"{input_file_prefix}/polybench-gemm/polybench-gemm_2025-03-18_02-57-44.frontend.json",
        f"{input_file_prefix}/polybench-gemver/polybench-gemver_2025-03-18_03-00-08.frontend.json",
        f"{input_file_prefix}/polybench-gesummv/polybench-gesummv_2025-03-18_03-44-15.frontend.json",
        f"{input_file_prefix}/polybench-gramschmidt/polybench-gramschmidt_2025-03-20_02-39-26.frontend.json",
        f"{input_file_prefix}/polybench-gramschmidt/polybench-gramschmidt_2025-03-20_06-02-58.frontend.json",
        f"{input_file_prefix}/polybench-jacobi1D/polybench-jacobi1D_2025-03-20_02-39-26.frontend.json",
        f"{input_file_prefix}/polybench-jacobi1D/polybench-jacobi1D_2025-03-20_02-39-42.frontend.json",
        f"{input_file_prefix}/polybench-jacobi2D/polybench-jacobi2D_2025-03-20_02-39-58.frontend.json",
        f"{input_file_prefix}/polybench-jacobi2D/polybench-jacobi2D_2025-03-20_02-54-19.frontend.json",
        f"{input_file_prefix}/polybench-lu/polybench-lu_2025-03-20_02-39-26.frontend.json",
        f"{input_file_prefix}/polybench-lu/polybench-lu_2025-03-20_02-45-42.frontend.json",
        f"{input_file_prefix}/polybench-mvt/polybench-mvt_2025-03-18_04-57-45.frontend.json",
        f"{input_file_prefix}/polybench-syrk/polybench-syrk_2025-03-13_18-57-06.frontend.json",
        f"{input_file_prefix}/resnet-18/resnet-18_2025-03-19_07-04-20.frontend.json",
        f"{input_file_prefix}/shoc-BFS/shoc-BFS_2025-03-13_04-55-31.frontend.json",
        f"{input_file_prefix}/shoc-FFT/shoc-FFT_2025-03-13_04-55-50.frontend.json",
        f"{input_file_prefix}/stable-diffusion/stable-diffusion_2025-03-19_13-11-49.frontend.json",
        f"{input_file_prefix}/XSBench/XSBench_2025-03-13_05-00-18.frontend.json"
    ]
    

    # Load the JSON files
    data = []
    for json_file in json_files:
        with open(json_file, 'r') as f:
            data.append(json.load(f))
            
    # Reformat the data
    reformatted_data = reformat_data(data)
    # Create a DataFrame from the reformatted data
    df = pd.DataFrame(reformatted_data, columns=[
        "Name", "Date", "Time", "Cache Level", "Type", "Refresh", "Area", "Energy", "Sampled", "Write-Allocate"
    ])
    # Save the DataFrame to a CSV file
    output_csv = "gpgpu_summary.csv"
    df.to_csv(output_csv, index=False)
    print(f"Reformatted data saved to {output_csv}")

