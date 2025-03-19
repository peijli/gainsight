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

import os
import sys
import numpy as np
import pandas as pd
import json

def reformat_data(data):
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

            # Iterate through each type (sram, silicon, hybrid)
            for type_key in energy.keys():
                # Create a new row for the DataFrame
                row = {
                    "Name": name,
                    "Date": date,
                    "Time": time,
                    "Cache Level": cache_level,
                    "Type": type_key,
                    # "Refreshes": refreshes[type_key],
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
    json_files = [f for f in os.listdir(directory) if f.endswith('.json')]

    # Load the JSON files
    data = []
    for json_file in json_file_names:
        with open(json_file, 'r') as f:
            data.append(json.load(f))
            
    # Reformat the data
    reformatted_data = reformat_data(data)
    # Create a DataFrame from the reformatted data
    df = pd.DataFrame(reformatted_data, columns=[
        "Name", "Date", "Time", "Cache Level", "Type", "Area", "Energy"
    ])
    # Save the DataFrame to a CSV file
    output_csv = "frontend_summary.csv"
    df.to_csv(output_csv, index=False)
    print(f"Reformatted data saved to {output_csv}")

