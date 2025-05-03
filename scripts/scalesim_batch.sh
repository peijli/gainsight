#!/bin/bash

# This is a bash script to iterate over all, or a subset of, scale-sim-v2 outputs
# and parse them with the GainSight backend processing script. This script assumes
# that scale-sim outputs are located in PARENT_DIR and the GainSight run.py script is located in
# PYTHON_SCRIPT_DIR, and will output to OUTPUT_DIR.

PARENT_DIR="path/to/scale-sim-v2/outputs"
OUTPUT_DIR="path/to/desired/output/directory/"
PYTHON_SCRIPT_DIR="/{gainsight-scalesim-root}/python/run.py"

# By changing this variable, you can direct the script to only process some subset
# of scale-sim-v2 outputs, depending on the expression specified in FILTER.
FILTER=resnet50

# iterate over items in PARENT_DIR
for folder in "$PARENT_DIR"/*; do
    if [[ -d "$folder" && "$(basename "$folder")" == *$FILTER* ]]; then
        folder_name=$(basename "$folder")  # extract folder name
        echo "Processing $folder_name"
        python3 $PYTHON_SCRIPT_DIR -s $PARENT_DIR/$folder_name -o $OUTPUT_DIR
    fi
done

echo "All folders processed!"
