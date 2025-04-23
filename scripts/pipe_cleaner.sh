# run setup.sh first to configure PROJECT_ROOT
rm -rf $PROJECT_ROOT/logs/render_ref_x86/traces
bash $PROJECT_ROOT/scripts/gpu_trace.sh --verbose $PROJECT_ROOT/workloads/cuda-render/render/render --size 256x256 rgb
bash $PROJECT_ROOT/scripts/gpu_replay.sh --replay-only --verbose --no-write-allocate $PROJECT_ROOT/workloads/cuda-render/render/render --size 256x256 rgb
rm -rf output_0000.ppm
