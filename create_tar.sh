#!/bin/bash

# List of log folders
LOG_FOLDERS=(
    "logs/bert-base-uncased"
    "logs/llama-3.2-1b"
    "logs/llama-3.2-11b-vision"
    "logs/polybench-2DConvolution"
    "logs/polybench-3DConvolution"
    "logs/polybench-3mm"
    "logs/polybench-adi"
    "logs/polybench-atax"
    "logs/polybench-bicg"
    "logs/polybench-fdtd2d"
    "logs/polybench-gemm"
    "logs/polybench-gemver"
    "logs/polybench-gesummv"
    "logs/polybench-gramschmidt"
    "logs/polybench-jacobi1D"
    "logs/polybench-jacobi2D"
    "logs/polybench-lu"
    "logs/polybench-mvt"
    "logs/resnet-18"
    "logs/stable-diffusion"
    "logs/scale-sim-processed"
)

# Create a temporary file list
FILELIST=$(mktemp)

# Loop over each folder and append .csv and .json files to the file list
for folder in "${LOG_FOLDERS[@]}"; do
    find "$folder" -maxdepth 1 -type f \( -name "*.csv" -o -name "*.json" \) >> "$FILELIST"
done

# Add summary files to the file list
echo "frontend/gpgpu_summary.csv" >> "$FILELIST"
echo "frontend/scalesim_summary.csv" >> "$FILELIST"
echo "frontend/merged_summary.csv" >> "$FILELIST"

# Create a single tar archive using the file list
tar -czvf all_logs.tar.gz -T "$FILELIST"

# Clean up temporary file
rm "$FILELIST"

