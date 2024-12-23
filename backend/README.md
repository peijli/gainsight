# Data Lifetime Profiler Backend Collection

Place for simulator and instrumentation backends. Should include AccelSim/GPGPU-Sim, NVBit, Thierry's ESP accelerator, and NVDLA eventually.

> GPGPU-Sim version 4.2.0 (build gpgpu-sim_git-commit-667834cf-modified_21.0) configured with AccelWattch.

## Nsight Compute Slowdown

```bash
(lt-prof) peli@tambe-server-1:~/mem_profiler/workloads/pytorch-examples/mnist$ time ~/mem_profiler/backend/ncu-cli/launch_ncu.sh $CONDA_PREFIX/bin/python3 main.py --dry-run --epochs=1
Running program: /tools/miniconda3/envs/lt-prof/bin/python3 with arguments: main.py --dry-run --epochs=1
Train Epoch: 1 [0/60000 (0%)]   Loss: 2.299824

Test set: Average loss: 2.3642, Accuracy: 1053/10000 (11%)

Check /home/peli/mem_profiler/logs/python3/python3_2024-12-23_06-35-35.csv for the Nsight Compute report

real    1m59.740s
user    0m26.829s
sys     1m6.090s
(lt-prof) peli@tambe-server-1:~/mem_profiler/workloads/pytorch-examples/mnist$ time python3 main.py --dry-run --epochs=1
Train Epoch: 1 [0/60000 (0%)]   Loss: 2.299824

Test set: Average loss: 2.3642, Accuracy: 1053/10000 (11%)


real    0m4.671s
user    0m10.162s
sys     0m1.676s
```

## TODO List 

- [ ] Get NVDLA models and determine which repositories to clone or fork
- [x] Modify environment setup scripts in accel-sim to work with new paths
- [ ] Modify README files in submodules to reflect contributor, versions, and other relevant information
- [ ] Rewrite this README to reflect the new structure and purpose of the repository
