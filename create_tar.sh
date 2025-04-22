#!/bin/bash

# List of log folders
LOG_FOLDERS=(
    "logs/polybench-2DConvolution"
    "logs/polybench-2DConvolution-nwa"
    "logs/polybench-3DConvolution"
    "logs/polybench-3DConvolution-nwa"
    "logs/llama-3.2-1b"
    "logs/llama-3.2-1b-nwa"
    "logs/llama-3-8b"
    "logs/llama-3-8b-nwa"
    "logs/llama-3.2-11b-vision"
    "logs/resnet-18"
    "logs/resnet-18-nwa"
    "logs/resnet-50"
    "logs/resnet-50-nwa"
    "logs/bert-base-uncased"
    "logs/bert-nwa"
    "logs/gpt-j-6b"
    "logs/gpt-j-6b-nwa"
    "logs/stable-diffusion"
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

