# run setup.sh first to configure PROJECT_ROOT
rm -rf $PROJECT_ROOT/logs/render_ref_x86/traces
bash accel-sim_trace.slurm.sh --verbose $PROJECT_ROOT/workloads/cuda-render/render/render_ref_x86 --size 256x256 rgb
bash accel-sim_replay.slurm.sh --replay-only --verbose --no-write-allocate $PROJECT_ROOT/workloads/cuda-render/render/render_ref_x86 --size 256x256 rgb
