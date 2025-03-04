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

import os, sys, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

freq_retention_dict = json.load(
    open(os.path.join(os.path.dirname(__file__), "simple_gc_list.json"))
)

# Silicon gain cell reference
silicon_ret_16nm = 77  # from Giterman
silicon_ret_5nm = 1  # from Shuhan

def import_gc_dict(gc_list_path: str = "simple_gc_list.json") -> dict:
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
    return {
        "write_freq": write_freq,
        "hybrid_retention": hybrid_retention,
        "oxide_retention": oxide_retention
    }

    
def import_profile_data(profile_path: str, simulation: bool = True, cluster: bool = False, cluster_path: str = None):
    # Get the file name
    file_name = os.path.basename(profile_path).split(".")[0]
    # Get the directory name
    dir_name = os.path.dirname(profile_path)
    
    kernel_dir = os.path.join(dir_name, file_name + ".sim.csv")
    l1_dir = os.path.join(dir_name, file_name + ".sim_l1.csv")
    l2_dir = os.path.join(dir_name, file_name + ".sim_l2.csv")
    
    kernel_df = pd.read_csv(kernel_dir)
    l1_df = pd.read_csv(l1_dir)
    l2_df = pd.read_csv(l2_dir)
    
    # Convert lifetime_ns to lifetime_us
    l1_df["lifetime_us"] = l1_df["lifetime_ns"] / 1e3
    l2_df["lifetime_us"] = l2_df["lifetime_ns"] / 1e3
    
    if cluster and not cluster_path:
        # Get the cluster data
        cluster_dir = os.path.join(dir_name, "traces", "clusters.csv")
        cluster_df = pd.read_csv(cluster_dir)
        return kernel_df, l1_df, l2_df, cluster_df
    elif cluster and cluster_path:
        # Get the cluster data
        cluster_df = pd.read_csv(cluster_path)
        return kernel_df, l1_df, l2_df, cluster_df
    else:
        return kernel_df, l1_df, l2_df
    
    