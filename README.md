# Root Repository for Cache Data Lifetime Profiler

Placeholder README for profiler git repository -- this is definitely long overdue

## Installation

It is essential to clone this repository with the `--recursive` flag to ensure that all submodules are cloned as well. If you have already cloned the repository without the `--recursive` flag, you can run the following command to clone the submodules:

```bash
git submodule update --init --recursive
```

This project uses conda to manage dependencies. To install the necessary dependencies, run the following commands:

```bash
conda env create -f environment.yml
conda activate mem_profiler
```

The environment will contain version 11.8 of the NVIDIA CUDA Toolkit.

After installing the environment, you can setup relevant environment variables by running the following command:

```bash
source setup.sh
```

## Building programs with custom CUDA runtime path

The setup script automatically configures the `LDFLAGS` and `LD_LIBRARY_PATH` environment variables to include the custom CUDA runtime path. 
Please ensure that you use these two environment variables when building CUDA programs for your own workloads.


## Submodules to Keep Track Of

```bash
[submodule "workloads/long-range-arena"]
	path = workloads/long-range-arena
	url = https://github.com/google-research/long-range-arena.git
[submodule "workloads/gpu-app-collection"]
	path = workloads/gpu-app-collection
	url = https://github.com/accel-sim/gpu-app-collection.git
[submodule "backend/accel-sim"]
	path = backend/accel-sim
	url = git@code.stanford.edu:dsa-cache-lifetime-profiler/accel-sim.git
[submodule "backend/esp-systolic-array"]
	path = backend/esp-systolic-array
	url = git@code.stanford.edu:dsa-cache-lifetime-profiler/esp-systolic-array.git
[submodule "lib/pytorch-gpgpu-sim"]
	path = lib/pytorch-gpgpu-sim
	url = https://github.com/gpgpu-sim/pytorch-gpgpu-sim.git
[submodule "workloads/DeepBench"]
	path = workloads/DeepBench
	url = https://github.com/baidu-research/DeepBench.git
[submodule "lib/pybind11"]
	path = lib/pybind11
	url = https://github.com/pybind/pybind11.git
[submodule "workloads/cs-149-hw3"]
	path = workloads/cs-149-hw3
	url = git@code.stanford.edu:peli/cs-149-hw3.git
```

## License

This blurb is repeated at the beginning of each source code file in the repository. It is also included in the `LICENSE` file in the root directory of the repository.

```plaintext
Copyright 2024 Peijing Li and Stanford University
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
    http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

## TODO List

- [x] Modify the `setup.sh` script and `deactivate.sh` script to work with the new paths
- [x] Modify the runtime scripts in the backend to ensure minimal data movement -- maybe write a new Python script to handle this
