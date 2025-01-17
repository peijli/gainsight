# Data Lifetime Profiler Backend Collection

Place for simulator and instrumentation backends. Should include AccelSim/GPGPU-Sim, NVBit, Thierry's ESP accelerator, and NVDLA eventually.

> GPGPU-Sim version 4.2.0 (build gpgpu-sim_git-commit-667834cf-modified_21.0) configured with AccelWattch.

## Running the NVIDIA backend

1. Run `source setup.sh` to set up the environment from the project root.
2. Run `backend/ncu-nvbit/launch_ncu.sh [application]` to run the application with instrumentation.
3. If you are using Python in an Anaconda environment, you can run `backend/ncu-nvbit/launch_ncu.sh $CONDA_PREFIX/bin/python3 [application]` to run the application with the correct Python interpreter.

## Using NVBit

```bash
# Assuming working directory is the root of the repository
CUDA_INJECTION64_PATH=./backend/ncu-nvbit/ncu-nvbit.so [application]
```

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

## Code stub for getting CUDA device properties

```cpp
// Call the cudaGetDeviceProperties function to get the properties of the CUDA device
int nDevices;
cudaGetDeviceCount(&nDevices);
for (int i = 0; i < nDevices; i++) {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, i);
    printf("Device Number: %d\n", i);
    printf("  Device name: %s\n", prop.name);
    printf("  Memory Bus Width (bits): %d\n", prop.memoryBusWidth);
    printf("  Peak Memory Bandwidth (GB/s): %f\n\n", 
            2.0 * prop.memoryClockRate * (prop.memoryBusWidth / 8) / 1.0e6);
}
```
