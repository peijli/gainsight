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
from sklearn.metrics import davies_bouldin_score
from sklearn.cluster import KMeans
from matplotlib import pyplot as plt

import numpy as np
import pandas as pd
import ncu_report

class PrincipalKernelSelector:
    def __init__(self):
        # Class member variables for main-function state.
        self.metrics = None
        self.ncu_input_file = None
        self.ncu_data = None
        self.new_df = None
        self.clusters = None
        self.labels = None
        self.centers = None
        self.cluster_counts = None

    def load_metrics(self) -> List[str]:
        metrics_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "metrics_list.json")
        with open(metrics_path, "r") as metrics_file:
            metrics = json.load(metrics_file)
        concatenated_metrics = []
        for key, value in metrics.items():
            concatenated_metrics.extend(value)
        return concatenated_metrics

    def read_ncu_report(self, report_path: str, metrics: List[str]):
        # Load the NCU report
        ncu_context = ncu_report.load_report(report_path)
        ncu_range = ncu_context[0]
        if ncu_context.num_ranges() > 1:
            print("Warning: Multiple ranges found in the input file. Using the first range.")
        print(f"Loaded {ncu_range.num_actions()} kernels from {report_path}")
        kernel_ids = range(ncu_range.num_actions())
        kernel_names = [action.name() for action in ncu_range]
        data = {
            "Kernel Name": kernel_names,
            "Kernel ID": list(kernel_ids),
        }
        for metric in metrics:
            data[metric] = [action[metric].value() for action in ncu_range]
        df = pd.DataFrame(data)
        print(f"Dataframe shape: {df.shape}")
        print(df.iloc[:5, :5])
        return df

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
                return i + lower_bound, kmeans_labels[i], centers[i]

    def select_centroid(self, data, labels, clusters, centers):
        selected = []
        for i in range(clusters):
            cluster_data = data[labels == i]
            distances = np.linalg.norm(cluster_data - centers[i], axis=1)
            closest = cluster_data.iloc[np.argmin(distances)]
            selected.append(closest)
        return pd.DataFrame(selected)

    def generate_kernelslist(self, selected):
        selected_indices = list(selected.index + 1)
        selected_indices.sort()
        with open("kernelslist.g", "w") as f:
            for index in selected_indices:
                f.write(f"kernel-{index}.traceg\n")

    def run(self):
        # Move the main function logic into run(); assign variables as class members.
        self.metrics = self.load_metrics()
        self.ncu_input_file = "/home/peli/mem_profiler/logs/word_language_model/python3_2025-01-28_19-59-57.ncu-rep"
        self.ncu_data = self.read_ncu_report(self.ncu_input_file, self.metrics)
        self.new_df, _ = self.pca(self.ncu_data)
        print(f"PCA shape: {self.new_df.shape}")
        print(self.new_df.head())
        self.clusters, self.labels, self.centers = self.kmeans_scan(self.new_df)
        print(f"Optimal number of clusters: {self.clusters}")
        self.cluster_counts = np.bincount(self.labels)
        for i, count in enumerate(self.cluster_counts):
            print(f"Cluster {i}: {count} kernels")
        selected_df = self.select_centroid(self.new_df, self.labels, self.clusters, self.centers)
        self.generate_kernelslist(selected_df)

if __name__ == "__main__":
    PrincipalKernelSelector().run()
