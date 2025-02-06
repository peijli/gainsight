#! /usr/bin/env python3
# -*- coding: utf-8 -*-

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

# TODO list
# 1. Implement basic PCA and K-means clustering analysis based on raw metrics

import os
import json
from typing import List
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import *
from sklearn.cluster import KMeans
from matplotlib import pyplot as plt

import numpy as np
import pandas as pd
import ncu_report


def load_metrics() -> List[str]:
    metrics_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "metrics_list.json")
    with open(metrics_path, "r") as metrics_file:
        metrics = json.load(metrics_file)
    concatenated_metrics = []
    for key, value in metrics.items():
        concatenated_metrics.extend(value)
    return concatenated_metrics


def read_ncu_report(report_path: str, metrics: List[str]):
    # Load the NCU report
    ncu_context = ncu_report.load_report(report_path)
    # Get the first range in the report, containing all the kernels
    ncu_range = ncu_context[0]
    # Issue a warning if there are multiple ranges in the report
    # since it is undefined which range to use
    if ncu_context.num_ranges() > 1:
        print("Warning: Multiple ranges found in the input file. Using the first range.")
    print(f"Loaded {ncu_range.num_actions()} kernels from {ncu_input_file}")
    # Get the IDs and names of the kernels
    kernel_ids = range(ncu_range.num_actions())
    kernel_names = [action.name() for action in ncu_range]
    # Initialize the data dictionary
    data = {
        "Kernel Name": kernel_names,
        "Kernel ID": kernel_ids,
    }
    # Iterate over the metrics and add them to the data dictionary
    for metric in metrics:
        data[metric] = [action[metric].value() for action in ncu_range]
    # Create a pandas dataframe from the data dictionary
    df = pd.DataFrame(data)
    # Print the number of rows and columns in the dataframe
    print(f"Dataframe shape: {df.shape}")
    # Print the first few rows and columns of the dataframe
    print(df.iloc[:5, :5])
    return df


def pca(data: pd.DataFrame, metrics: List[str] = [], var_threshold: float = 0.95):
    """Perform PCA on the input dataframe
    Args:
        data (pd.Dataframe): Input data containing NCU profiling results.
        var_threshold (float, optional): The variance threshold to retain. Defaults to 0.9.
    """
    # Operate on a copy of the input data
    data_copy = data.copy()
    # Drop the kernel name and ID columns
    data_copy.drop(columns=["Kernel Name", "Kernel ID"], inplace=True)
    # Normalize the data
    data_copy = StandardScaler().fit_transform(data_copy)
    # Extract required metrics if provided
    # if metrics:
    #     data_copy = data_copy.loc[:, metrics]
    # Perform PCA
    pca = PCA(n_components=var_threshold)
    transformed_data = pca.fit_transform(data_copy)
    transformed_df = pd.DataFrame(transformed_data, columns=[f"PC{i}" for i in range(pca.n_components_)])
    # Add the kernel name and ID columns back to the transformed data
    # transformed_df["Kernel Name"] = data["Kernel Name"]
    # transformed_df["Kernel ID"] = data["Kernel ID"]
    return transformed_df, transformed_data


def kmeans(data: pd.DataFrame, n_clusters: int = 3):
    """Perform K-means clustering on the input dataframe
    Args:
        data (pd.Dataframe): Input data containing NCU profiling results.
        n_clusters (int, optional): The number of clusters to create. Defaults to 3.
    """
    # Drop the kernel name and ID columns
    # data.drop(columns=["Kernel Name", "Kernel ID"], inplace=True)
    kmeans_result = KMeans(n_clusters=n_clusters, random_state=12).fit(data)
    score = davies_bouldin_score(data, kmeans_result.labels_)
    return kmeans_result.labels_, kmeans_result.cluster_centers_, score


def kmeans_scan(data: pd.DataFrame, lower_bound: int = 2, upper_bound: int = 20):
    """Scan for ideal number of clusters using K-means clustering

    Args:
        data (pd.DataFrame): Input data containing NCU profiling results.
        lower_bound (int, optional): Lower bound for the number of clusters. Defaults to 1.
        upper_bound (int, optional): Upper bound for the number of clusters. Defaults to 20.
        
    Returns:
        int: The ideal number of clusters
        list: The labels assigned by K-means clustering for the optimal number of clusters
    """
    scores = []
    centers = []
    kmeans_labels = []
    for i in range(lower_bound, upper_bound+1):
        label, center, score = kmeans(data, i)
        print(f"Number of clusters: {i}, Davis-Bouldin score: {score}")
        scores.append(score)
        centers.append(center)
        kmeans_labels.append(label)
    # Get the maximum silhouette score
    min_score = min(scores)
    # Get the minumum number of clusters with a score within 10% of the minimum score
    for i, score in enumerate(scores):
        if score <= 1.05 * min_score:
            return i + lower_bound, kmeans_labels[i], centers[i]
        
        
def select_centroid(data, labels, clusters, centers):
    """Select the element closest to the centroid of each cluster

    Args:
        data (pd.DataFrame): Input data containing NCU profiling results.
        labels (List[int]): The labels assigned by K-means clustering.
        clusters (int): The number of clusters.
        centers (np.ndarray): The cluster centers.

    Returns:
        pd.DataFrame: The selected elements closest to the centroid of each cluster
    """
    selected = []
    for i in range(clusters):
        cluster_data = data[labels == i]
        distances = np.linalg.norm(cluster_data - centers[i], axis=1)
        closest = cluster_data.iloc[np.argmin(distances)]
        selected.append(closest)
    return pd.DataFrame(selected)
    
    
if __name__ == "__main__":
    # Load the metrics
    metrics = load_metrics()
    # Read the NCU report from command line argument
    ncu_input_file = "/home/peli/mem_profiler/logs/word_language_model/python3_2025-01-28_19-59-57.ncu-rep"
    ncu_data = read_ncu_report(ncu_input_file, metrics)
    # Perform PCA
    new_df, _ = pca(ncu_data, metrics)
    print(f"PCA shape: {new_df.shape}")
    print(new_df.head())
    # Perform K-means clustering
    clusters, labels, centers = kmeans_scan(new_df)
    print(f"Optimal number of clusters: {clusters}")
    # Count number of kernels in each cluster
    cluster_counts = np.bincount(labels)
    for i, count in enumerate(cluster_counts):
        print(f"Cluster {i}: {count} kernels")
    # Add the cluster labels to the dataframe as a new column
    # new_df["Cluster"] = labels
    print(new_df.head())
    print(centers)
    print(select_centroid(new_df, labels, clusters, centers))
    