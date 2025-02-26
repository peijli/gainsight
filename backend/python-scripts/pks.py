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

class PrincipalKernelSelector:
    def __init__(self, ncu_input_file: str):
        # Class member variables for main-function state.
        self.metrics = None
        self.ncu_input_file = None
        self.ncu_data = None
        self.pca_df = None
        self.clusters = None
        self.labels = None
        self.centers = None
        self.cluster_counts = None
        self.centroids = None
        
        metrics_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "metrics_list.json")
        with open(metrics_path, "r") as metrics_file:
            metrics = json.load(metrics_file)
        concatenated_metrics = []
        for key, value in metrics.items():
            concatenated_metrics.extend(value)
        self.metrics = concatenated_metrics
        # print(self.metrics)
        
        ncu_context = ncu_report.load_report(ncu_input_file)
        ncu_range = ncu_context[0]
        if ncu_context.num_ranges() > 1:
            print("Warning: Multiple ranges found in the input file. Using the first range.")
        print(f"Loaded {ncu_range.num_actions()} kernels from {ncu_input_file}")
        kernel_ids = range(ncu_range.num_actions())
        kernel_names = [action.name() for action in ncu_range]
        data = {
            "Kernel Name": kernel_names,
            "Kernel ID": list(kernel_ids),
        }
        for metric in self.metrics:
            data[metric] = [action[metric].value() for action in ncu_range]
        self.ncu_data = pd.DataFrame(data)

    def pca(self, data: pd.DataFrame, var_threshold: float = 0.95):
        data_copy = data.copy()
        data_copy.drop(columns=["Kernel Name", "Kernel ID"], inplace=True)
        data_copy = StandardScaler().fit_transform(data_copy)
        pca_model = PCA(n_components=var_threshold)
        transformed_data = pca_model.fit_transform(data_copy)
        transformed_df = pd.DataFrame(transformed_data, columns=[f"PC{i}" for i in range(pca_model.n_components_)])
        return transformed_df, transformed_data

    def kmeans(self, data: pd.DataFrame, n_clusters: int = 3):
        kmeans_result = KMeans(n_clusters=n_clusters, random_state=12).fit(data)
        score = davies_bouldin_score(data, kmeans_result.labels_)
        return kmeans_result.labels_, kmeans_result.cluster_centers_, score

    def kmeans_scan(self, data: pd.DataFrame, lower_bound: int = 2, upper_bound: int = 20):
        scores = []
        centers = []
        kmeans_labels = []
        for i in range(lower_bound, upper_bound + 1):
            label, center, score = self.kmeans(data, i)
            print(f"Number of clusters: {i}, Davis-Bouldin score: {score}")
            scores.append(score)
            centers.append(center)
            kmeans_labels.append(label)
        min_score = min(scores)
        for i, score in enumerate(scores):
            if score <= 1.05 * min_score:
                self.clusters = i + lower_bound
                self.labels = kmeans_labels[i]
                self.centers = centers[i]

    def select_centroid(self):
        selected = []
        for i in range(self.clusters):
            cluster_data = self.pca_df[self.labels == i]
            distances = np.linalg.norm(cluster_data - self.centers[i], axis=1)
            closest = cluster_data.iloc[np.argmin(distances)]
            selected.append(closest)
        self.centroids = pd.DataFrame(selected)

    def generate_kernelslist(self, output_file: str = "kernelslist.g"):
        selected_indices = list(self.centroids.index + 1)
        selected_indices.sort()
        with open(output_file, "w") as f:
            for index in selected_indices:
                f.write(f"kernel-{index}.traceg\n")

    def run_pks(self, output_file: str = "kernelslist.g"):
        self.pca_df, _ = self.pca(self.ncu_data)
        print(f"PCA shape: {self.pca_df.shape}")
        self.kmeans_scan(self.pca_df)
        print(f"Optimal number of clusters: {self.clusters}")
        self.cluster_counts = np.bincount(self.labels)
        for i, count in enumerate(self.cluster_counts):
            print(f"Cluster {i}: {count} kernels")
        self.select_centroid()
        self.generate_kernelslist(output_file)

if __name__ == "__main__":
    PrincipalKernelSelector("/home/peli/mem_profiler/logs/word_language_model/python3_2025-01-28_19-59-57.ncu-rep").run_pks()
