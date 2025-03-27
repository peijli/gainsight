rm -rf ~/mem_profiler/logs/render_ref_x86/traces
bash accel-sim_trace.slurm.sh --verbose ~/mem_profiler/workloads/cs-149-hw3/render/render_ref_x86 --size 256x256 rgb
bash accel-sim_replay.slurm.sh --replay-only --verbose --no-write-allocate ~/mem_profiler/workloads/cs-149-hw3/render/render_ref_x86 --size 256x256 rgb
