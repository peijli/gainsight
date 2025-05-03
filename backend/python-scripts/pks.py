#!/usr/bin/env python3
# -*- coding: utf-8 -*-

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

"""Principal Kernel Selection implementation for CUDA kernel profiling.

This module implements the Principal Kernel Selection (PKS) algorithm,
which uses PCA and K-means clustering to identify representative CUDA kernels
from an NVIDIA NSight Compute report. This helps reduce simulation time
by focusing on a smaller set of representative kernels.

The functionalities of this module is an adaptation and reproduction of the 
following work:
Cesar Avalos Baddouh, Mahmoud Khairy, Roland N. Green, Mathias Payer, and Timothy G. Rogers. 2021. 
Principal Kernel Analysis: A Tractable Methodology to Simulate Scaled GPU Workloads. 
In MICRO-54: 54th Annual IEEE/ACM International Symposium on Microarchitecture (MICRO '21). 
Association for Computing Machinery, New York, NY, USA, 724–737. 
https://doi.org/10.1145/3466752.3480100

TODO: Implement real-time monitoring of read/write frequencies, bursts, and lifetime trends.

Typical usage:
    pks = PrincipalKernelSelector(
        ncu_input_file="path/to/report.ncu-rep",
        output_dir="path/to/traces_dir"
    )
    pks.run_pks()
"""

# Standard library imports
import os
import json
from typing import List, Tuple, Optional

# Third-party imports
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score
from sklearn.cluster import KMeans

# Local imports
from ncu_import import import_ncu_report
ncu_report = import_ncu_report()


class PrincipalKernelSelector:
    """Analyzes CUDA kernel metrics to identify representative kernels.

    Implements the Principal Kernel Selection (PKS) algorithm using PCA and
    K-means clustering to select representative CUDA kernels for simulation.

    Args:
        ncu_input_file (str): Path to the NCU report file to analyze.
        output_dir (str, optional): Directory for saving output files. Defaults to script directory.

    Returns:
        None

    Attributes:
        metrics (List[str]): List of collected NCU metrics for analysis.
        ncu_data (pd.DataFrame): DataFrame containing raw kernel metrics.
        pca_df (pd.DataFrame): DataFrame with PCA-transformed kernel data.
        cluster_count (int): Optimal number of clusters determined.
        kernel_df (pd.DataFrame): DataFrame with kernel details and cluster assignments.
        cluster_df (pd.DataFrame): DataFrame with cluster details and centroids.
        output_dir (str): Directory for saving output files.
        bypass (bool): Flag indicating if PKS should be bypassed.
        sum_lts_t_sectors_op_write (float): Sum of 'lts__t_sectors_op_write.sum' for all kernels.
    """

    def __init__(self, ncu_input_file: str, output_dir: str = None):
        """Initialize the Principal Kernel Selector with an NCU report.

        Args:
            ncu_input_file (str): Path to the NCU report file to analyze.
            output_dir (str, optional): Directory for saving output files. Should be the directory
                containing trace files (kernel-1.traceg, etc.). Defaults to the
                directory of this script.

        Raises:
            ValueError: If the input file contains fewer than 2 kernels (unless bypass is triggered).
            FileNotFoundError: If the metrics_list.json file is not found.
            ImportError: If the ncu_report module cannot be imported.
        """
        # Class member variables for main-function state
        self.metrics = None
        self.ncu_data = None
        self.pca_df = None

        # Path to output directory for generated files
        # Defaults to path of this script if not provided or invalid
        self.output_dir = output_dir if output_dir and os.path.exists(output_dir) \
            else os.path.dirname(os.path.realpath(__file__))

        # Number of clusters
        self.cluster_count = None

        # DataFrame containing kernel details and cluster assignments
        self.kernel_df = None

        # DataFrame containing cluster details and centroids
        self.cluster_df = None

        # Load metrics from configuration file
        metrics_path = os.path.join(os.path.dirname(
            os.path.realpath(__file__)), "metrics_list.json")
        with open(metrics_path, "r") as metrics_file:
            metrics = json.load(metrics_file)

        # Flatten metrics dictionary into a list
        concatenated_metrics = []
        for key, value in metrics.items():
            concatenated_metrics.extend(value)
        self.metrics = concatenated_metrics

        # Load NCU report data
        ncu_context = ncu_report.load_report(ncu_input_file)
        ncu_range = ncu_context[0]  # Use first range in report

        if ncu_context.num_ranges() > 1:
            print("Warning: Multiple ranges found in the input file. "
                  "Using the first range.")

        print(
            f"Loaded {ncu_range.num_actions()} kernels from {ncu_input_file}")

        # Ensure we have enough kernels for clustering
        # if ncu_range.num_actions() <= 2:
        #     raise ValueError("The input file must contain at least 2 kernels.")
        self.bypass = ncu_range.num_actions() <= 20

        # Create initial dataframe with kernel information
        kernel_ids = range(ncu_range.num_actions())
        kernel_names = [action.name() for action in ncu_range]

        data = {
            "Kernel Name": kernel_names,
            "Kernel ID": list(kernel_ids),
        }

        # Add metrics data to dataframe
        for metric in self.metrics:
            data[metric] = [action[metric].value() for action in ncu_range]

        self.ncu_data = pd.DataFrame(data)

        # Initialize kernel_df with basic kernel information
        self.kernel_df = self.ncu_data[["Kernel ID", "Kernel Name"]].copy()
        
        self.sum_lts_t_sectors_op_write = self.ncu_data["lts__t_sectors_op_write.sum"].sum()

    def pca(self, data: pd.DataFrame, var_threshold: float = 0.95) -> Tuple[pd.DataFrame, np.ndarray]:
        """Perform Principal Component Analysis on kernel metrics.

        Args:
            data (pd.DataFrame): DataFrame containing kernel metrics.
            var_threshold (float): Variance threshold for PCA dimensionality reduction. Defaults to 0.95.

        Returns:
            Tuple[pd.DataFrame, np.ndarray]: A tuple containing:
                - pd.DataFrame: DataFrame with transformed data, columns named 'PC0', 'PC1', etc.
                - np.ndarray: Raw numpy array of the transformed data.
        """
        # Create a copy to avoid modifying original data
        data_copy = data.copy()

        # Remove non-metric columns
        data_copy.drop(columns=["Kernel Name", "Kernel ID"], inplace=True)

        # Standardize the data
        data_copy = StandardScaler().fit_transform(data_copy)

        # Apply PCA
        pca_model = PCA(n_components=var_threshold)
        transformed_data = pca_model.fit_transform(data_copy)

        # Create a dataframe with the transformed data
        transformed_df = pd.DataFrame(
            transformed_data,
            columns=[f"PC{i}" for i in range(pca_model.n_components_)]
        )

        return transformed_df, transformed_data

    def kmeans(self, data: pd.DataFrame, n_clusters: int = 3) -> Tuple[np.ndarray, np.ndarray, float]:
        """Perform K-means clustering with a specified number of clusters.

        Calculates cluster assignments, centroids, and a custom score based on the
        difference between the sum of 'lts__t_sectors_op_write.sum' for centroid-representative
        kernels (weighted by cluster size) and the total sum for all kernels.

        Args:
            data (pd.DataFrame): Data to cluster (typically PCA-transformed).
            n_clusters (int): Number of clusters to form. Defaults to 3.

        Returns:
            Tuple[np.ndarray, np.ndarray, float]: A tuple containing:
                - np.ndarray: Array of cluster labels for each data point.
                - np.ndarray: Array of cluster centers (centroids).
                - float: Custom score representing the relative error in 'lts__t_sectors_op_write.sum'.
        """
        # Apply K-means clustering
        kmeans_result = KMeans(
            n_clusters=n_clusters,
            random_state=12,  # For reproducibility
            n_init="auto"  # Use default initialization
        ).fit(data)
        
        labels = kmeans_result.labels_
        centers = kmeans_result.cluster_centers_
        
        cluster_lts_t_sectors_op_write = 0

        for i, center in enumerate(centers):
            closest_cluster = i
            # get number of kernels in the cluster
            num_kernels = np.sum(labels == closest_cluster)
            # get the indices of the points in the closest cluster
            indices = np.where(labels == closest_cluster)[0]
            min_distance = np.inf
            closest_point = None
            closest_index = None
            for index in indices:
                # get the principal component values for the point
                point = self.pca_df.iloc[index].values
                # calculate the distance from the point to the center of the cluster
                distance = np.linalg.norm(point - center)
                if distance < min_distance:
                    min_distance = distance
                    closest_point = point
                    closest_index = index
            # get the original data for the closest point
            original_data = self.ncu_data.iloc[closest_index]
            # get lts__t_sectors_op_write.sum
            lts_t_sectors_op_write = original_data["lts__t_sectors_op_write.sum"]
            cluster_lts_t_sectors_op_write += lts_t_sectors_op_write * num_kernels
            
        # Calculate custom score based on write count difference
        score = np.abs(cluster_lts_t_sectors_op_write -
                       self.sum_lts_t_sectors_op_write) / self.sum_lts_t_sectors_op_write

        # Return labels, centers, and the custom score
        return kmeans_result.labels_, kmeans_result.cluster_centers_, score

    def kmeans_scan(self, data: pd.DataFrame, lower_bound: int = 2, upper_bound: int = 20) -> None:
        """Find optimal number of clusters by scanning a range of values.

        Tries K-means with different numbers of clusters (from lower_bound to upper_bound).
        Selects the number of clusters corresponding to the lowest custom score calculated by `kmeans`.
        If multiple cluster counts yield scores within 5% of the minimum, the one with the
        fewest clusters is chosen. Updates class attributes `cluster_count`, `kernel_df`,
        and `cluster_df` with the results of the best clustering.

        Args:
            data (pd.DataFrame): Data to cluster (typically PCA-transformed).
            lower_bound (int): Minimum number of clusters to try. Defaults to 2.
            upper_bound (int): Maximum number of clusters to try. Defaults to 20.

        Returns:
            None: Updates class attributes with clustering results.
        """
        scores = []
        centers_list = []
        kmeans_labels_list = []

        # Try different numbers of clusters
        for i in range(lower_bound, upper_bound + 1):
            labels, centers, score = self.kmeans(data, i)
            print(f"Number of clusters: {i}, Write count error: {score}")
            scores.append(score)
            centers_list.append(centers)
            kmeans_labels_list.append(labels)

        # Find minimum score
        min_score = min(scores)

        # Use the first clustering within 5% of minimum score
        for i, score in enumerate(scores):
            if score <= 1.05 * min_score:
                self.cluster_count = i + lower_bound

                # Update kernel_df with cluster assignments
                self.kernel_df["Cluster ID"] = kmeans_labels_list[i]

                # Create cluster_df with centers and counts
                centers = centers_list[i]
                cluster_ids = range(self.cluster_count)
                counts = np.bincount(kmeans_labels_list[i])

                # Create dataframe with cluster details
                self.cluster_df = pd.DataFrame({
                    "Cluster ID": cluster_ids,
                    "Kernel Count": counts
                })

                # Ensure integer data types
                self.cluster_df["Cluster ID"] = pd.to_numeric(
                    self.cluster_df["Cluster ID"], errors='coerce').fillna(-1).astype(int)
                self.cluster_df["Kernel Count"] = pd.to_numeric(
                    self.cluster_df["Kernel Count"], errors='coerce').fillna(-1).astype(int)

                # Add center coordinates as separate columns
                for j in range(centers.shape[1]):
                    self.cluster_df[f"Center_PC{j}"] = [
                        centers[k, j] for k in range(self.cluster_count)]
                break

    def select_centroid(self) -> None:
        """Select representative kernels by finding points closest to cluster centers.

        For each cluster identified by K-means, this method finds the kernel
        (data point) in the PCA space that is closest to the cluster's center
        (centroid) using Euclidean distance. It marks this kernel as the
        representative for that cluster. Updates both `kernel_df` and `cluster_df`
        with centroid information (Kernel ID and Name).

        Returns:
            None: Updates `kernel_df` and `cluster_df` with centroid information.
        """
        # For each cluster, find the kernel closest to the center
        centroid_kernel_ids = []

        for cluster_id in range(self.cluster_count):
            # Get indices of kernels in this cluster
            cluster_mask = self.kernel_df["Cluster ID"] == cluster_id
            cluster_kernel_indices = self.kernel_df.index[cluster_mask].tolist(
            )

            # Handle empty clusters
            if not cluster_kernel_indices:
                print(f"Warning: No kernels found in cluster {cluster_id}")
                centroid_kernel_ids.append(None)
                continue

            # Get PCA coordinates for kernels in this cluster
            cluster_data = self.pca_df.iloc[cluster_kernel_indices]

            # Get center coordinates for this cluster
            center_coords = []
            for j in range(self.pca_df.shape[1]):
                center_coords.append(
                    self.cluster_df.loc[cluster_id, f"Center_PC{j}"])

            # Calculate Euclidean distances to center
            distances = np.linalg.norm(
                cluster_data.values - center_coords, axis=1)

            # Find the kernel closest to the center
            closest_idx = cluster_kernel_indices[np.argmin(distances)]
            kernel_id = int(self.kernel_df.loc[closest_idx, "Kernel ID"])
            centroid_kernel_ids.append(kernel_id)

            # Add centroid information to cluster_df
            self.cluster_df.at[cluster_id, "Centroid Kernel ID"] = kernel_id
            self.cluster_df.at[cluster_id, "Centroid Kernel Name"] = \
                self.kernel_df.loc[closest_idx, "Kernel Name"]

        # Update kernel_df with centroid assignments
        for idx, row in self.kernel_df.iterrows():
            cluster_id = row["Cluster ID"]
            centroid_id = self.cluster_df.loc[cluster_id, "Centroid Kernel ID"]
            self.kernel_df.at[idx, "Centroid Kernel ID"] = centroid_id

        # Ensure integer data types throughout
        self.kernel_df["Cluster ID"] = self.kernel_df["Cluster ID"].astype(int)
        self.kernel_df["Centroid Kernel ID"] = pd.to_numeric(
            self.kernel_df["Centroid Kernel ID"], errors='coerce').fillna(-1).astype(int)
        self.kernel_df["Kernel ID"] = self.kernel_df["Kernel ID"].astype(int)
        self.cluster_df["Centroid Kernel ID"] = pd.to_numeric(
            self.cluster_df["Centroid Kernel ID"], errors='coerce').fillna(-1).astype(int)

    def generate_kernelslist(self, delete: bool = False) -> None:
        """Generate a list file containing the selected representative kernels.

        Creates a `kernelslist.g` file in the `output_dir`. This file lists the
        trace file names (e.g., `kernel-1.traceg`, `kernel-5.traceg`) corresponding
        to the selected centroid kernels. Optionally, deletes trace files in the
        `output_dir` that do not correspond to the selected centroids.

        Args:
            delete (bool): If True, deletes trace files (`*.traceg`) in the `output_dir`
                           that are not selected as centroids. Defaults to False.

        Returns:
            None: Writes `kernelslist.g` to the output directory and potentially deletes files.
        """
        # Get unique centroid kernel IDs (already 1-indexed from run_pks)
        centroid_ids = self.cluster_df["Centroid Kernel ID"].unique()
        centroid_ids = sorted([cid for cid in centroid_ids if cid >= 0])

        # Write kernelslist.g file
        with open(os.path.join(self.output_dir, "kernelslist.g"), "w") as f:
            for index in centroid_ids:
                f.write(f"kernel-{index}.traceg\n")

        # Optionally delete non-centroid trace files
        if delete:
            # iterate over all files in the output directory
            for filename in os.listdir(self.output_dir):
                # check if the file is a trace file and not in the centroid list
                if filename.startswith("kernel-") and (filename.endswith(".traceg") or filename.endswith(".traceg.xz")):
                    kernel_id = int(filename.split("-")[1].split(".")[0])
                    if kernel_id not in centroid_ids:
                        os.remove(os.path.join(self.output_dir, filename))
                        print(f"Deleted {filename}")

    def generate_kernels_csv(self) -> None:
        """Generate CSV files containing the kernel and cluster data.

        Creates two CSV files in the `output_dir`:
        - `kernels.csv`: Contains information about all kernels, including their
          original ID, name, assigned cluster ID, and the ID of the centroid
          representing their cluster.
        - `clusters.csv`: Contains information about each cluster, including its ID,
          the number of kernels it contains, and the ID and name of its
          representative centroid kernel.

        Returns:
            None: Writes `kernels.csv` and `clusters.csv` to the output directory.
        """
        # Export kernel_df to CSV
        self.kernel_df.to_csv(os.path.join(
            self.output_dir, "kernels.csv"), index=False)

        # Export cluster_df for reference (without PCA center coordinates)
        cluster_cols = ["Cluster ID", "Kernel Count",
                        "Centroid Kernel ID", "Centroid Kernel Name"]
        cluster_cols_available = [
            col for col in cluster_cols if col in self.cluster_df.columns]
        cluster_df_to_export = self.cluster_df[cluster_cols_available].copy()

        cluster_df_to_export.to_csv(os.path.join(
            self.output_dir, "clusters.csv"), index=False)

    def run_pks(self, output_file: str = None, delete: bool = False) -> None:
        """Execute the complete Principal Kernel Selection workflow.

        Performs PCA on the kernel metrics, finds the optimal number of clusters
        using K-means scanning, selects representative centroid kernels for each cluster,
        and generates output files (`kernelslist.g`, `kernels.csv`, `clusters.csv`)
        summarizing the results. If the number of kernels is small (<= 20),
        it bypasses the PCA and clustering steps, treating each kernel as its own cluster.

        Args:
            output_file (str, optional): Path to the output `kernelslist.g` file.
                If None, defaults to `kernelslist.g` within the `output_dir`.
                The directory of this file will be used as the output directory
                for other generated files (`.csv`). Defaults to None.
            delete (bool): If True, deletes non-centroid trace files during the
                           `generate_kernelslist` step. Defaults to False.

        Returns:
            None: Generates output files with the results of the analysis.
        """

        if not self.bypass:
            # Apply PCA to reduce dimensionality
            self.pca_df, _ = self.pca(self.ncu_data)
            print(f"PCA shape: {self.pca_df.shape}")

            # Find optimal number of clusters
            self.kmeans_scan(self.pca_df)
            print(f"Optimal number of clusters: {self.cluster_count}")

            # Select representative kernels
            self.select_centroid()

        else:
            # Copy Kernel ID as Centroid Kernel ID for bypass case
            self.kernel_df["Centroid Kernel ID"] = self.kernel_df["Kernel ID"]
            # Copy Kernel ID as Cluster ID for bypass case
            self.kernel_df["Cluster ID"] = self.kernel_df["Kernel ID"]
            # Create cluster_df with all kernels as clusters
            self.cluster_df = pd.DataFrame({
                "Cluster ID": self.kernel_df["Kernel ID"],
                "Kernel Count": 1,
                "Centroid Kernel ID": self.kernel_df["Kernel ID"],
                "Centroid Kernel Name": self.kernel_df["Kernel Name"]
            })

        # Adjust for 1-based indexing used by trace files
        self.kernel_df["Kernel ID"] = \
            self.kernel_df["Kernel ID"].astype(int) + 1
        self.kernel_df["Centroid Kernel ID"] = \
            self.kernel_df["Centroid Kernel ID"].astype(int) + 1
        self.cluster_df["Centroid Kernel ID"] = \
            self.cluster_df["Centroid Kernel ID"].astype(int) + 1

        # Generate output files
        if output_file:
            output_dir = os.path.dirname(output_file)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir)
            self.output_dir = output_dir if output_dir else self.output_dir

        self.generate_kernelslist(delete=delete)
        self.generate_kernels_csv()

        # Display results summary
        print(
            f"Generated kernelslist.g with {len(self.cluster_df)} representative kernels")
        print(f"Selected {len(self.cluster_df)} out of {len(self.kernel_df)} kernels "
              f"({len(self.cluster_df)/len(self.kernel_df):.1%})")


if __name__ == "__main__":
    # Main entry point for running the Principal Kernel Selector
    # For testing purposes only, you should import this class in your own script
    project_root = os.environ.get("PROJECT_ROOT", 
                                  os.path.join(os.path.dirname(__file__), "..", ".."))
    PrincipalKernelSelector(
        ncu_input_file=os.path.join(project_root, "logs/word_language_model/python3_2025-01-28_19-59-57.ncu-rep"),
        output_dir=os.path.dirname(os.path.realpath(__file__))
    ).run_pks()
