# run setup.sh first to configure PROJECT_ROOT
# project root is ../ relative to this script
if [ -z "$PROJECT_ROOT" ]; then
    PROJECT_ROOT=$(dirname $(dirname $(realpath $0)))
fi
source $PROJECT_ROOT/setup.sh
rm -rf $PROJECT_ROOT/logs/render/traces
bash $PROJECT_ROOT/scripts/gpu_trace.sh --verbose $PROJECT_ROOT/workloads/cuda-render/render/render --size 256x256 rgb
bash $PROJECT_ROOT/scripts/gpu_replay.sh --replay-only --verbose --no-write-allocate $PROJECT_ROOT/workloads/cuda-render/render/render --size 256x256 rgb
rm -rf output_0000.ppm
