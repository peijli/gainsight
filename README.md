# GainSight: Profile-Guided Design for Heterogeneous On-Chip Memories in Next-Generation AI Accelerators

> [!warning]
> **This repository is archived (December 2026) and is no longer maintained.**
> The final release is `v1.0.0`. The code is kept read-only for reference and for reproducing the results in the [GainSight paper](https://arxiv.org/abs/2504.14866).
> Prebuilt Docker images are no longer available. All submodules are now hosted on GitHub (see [Cloning the Repository](#cloning-the-repository)).

<div align="center">
<img src="logo.png" alt="GainSight Logo">
</div>

This repository contains the source code for the Gainsight project, which aims to profile memory access patterns in machine learning workloads to align program behavior with the characteristics of gain cell memories and other forms of emerging on-chip memory.

> [!important]
> Please refer to the [project wiki](https://github.com/peijli/gainsight/wiki) for more information about project usage. Artifacts and visualizations are hosted at <https://gainsight.stanford.edu>.

<!-- Include logo.png for left 20% of page width and org.png for right 75% of page width -->
<div align="center">
<img src="org.png" alt="GainSight project organization" width="75%">
</div>

## Quick Start

For more information about initializing and running the project, refer to the [installation guide](https://github.com/peijli/gainsight/wiki/Installation).

### Cloning the Repository

Please following the following steps to clone the repository and its submodules if you want to build the project from source or contribute to the project.

It is essential to clone this repository with the `--recursive` flag to ensure that all submodules are cloned as well. If you have already cloned the repository without the `--recursive` flag, you can run the following command to clone the submodules:

```bash
git clone --recursive https://github.com/peijli/gainsight.git
git submodule update --init --recursive
```

All submodules are public GitHub repositories, so no SSH key or account is needed:

| Path | Repository |
|---|---|
| `backend/accel-sim` | [peijli/accel-sim-framework](https://github.com/peijli/accel-sim-framework) (`dev`), with nested submodule `gpu-simulator/gpgpu-sim` → [peijli/gpgpu-sim](https://github.com/peijli/gpgpu-sim) (`dev`) |
| `backend/scalesim` | [peijli/gainsight-scalesim](https://github.com/peijli/gainsight-scalesim) |
| `lib/nvbit_release` | [peijli/NVBit](https://github.com/peijli/NVBit) (`gainsight`) |
| `lib/pybind11` | [pybind/pybind11](https://github.com/pybind/pybind11) |
| `workloads/polybenchGpu` | [peijli/polybenchGpu](https://github.com/peijli/polybenchGpu) |

> [!important]
> **Fetch the NVBit core before building from source.** NVIDIA's NVBit core (`libnvbit.a` and its headers) is proprietary, so the `lib/nvbit_release` submodule does not include it.
> Download it from NVIDIA's official NVBit 1.7.4 release (the script checks the archive's SHA-256; running it means you accept the NVIDIA EULA in `lib/nvbit_release/EULA.txt`):
>
> ```bash
> bash lib/nvbit_release/fetch_nvbit_core.sh
> ```
>
> The Docker build and `backend/accel-sim/util/tracer_nvbit/install_nvbit.sh` run this step automatically, so you only need it for manual builds.

### Python Environment with uv

Skip this step if you use Docker, which builds its own conda environment.
For manual builds, the Python environment for GainSight and all of its Python-using submodules (Accel-Sim's utility scripts, GPGPU-Sim's AerialVision, and the GainSight fork of SCALE-Sim v2) is defined in `pyproject.toml` and locked in `uv.lock`.
Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run the following from the repository root after checking out the submodules:

```bash
uv sync                      # Python 3.12 and every dependency group, including PyTorch for CUDA 11.8
source .venv/bin/activate    # or prefix commands with `uv run`
```

`uv sync` installs the default dependency groups, which together match the Docker image.
To skip PyTorch and the other workload, notebook and `pytorch/examples` packages, run `uv sync --no-default-groups` instead.
`setup.sh` (copied from `setup_template.sh`) and the scripts under `scripts/` activate `.venv` automatically when it exists and fall back to conda otherwise.
The CUDA toolkit and the Nsight Compute Python API (`ncu_report`) are not Python packages and still have to be installed separately; see the [installation guide](https://github.com/peijli/gainsight/wiki/Installation).

### Running with Docker

Docker is the preferred method of running this project.

> [!note]
> **Prebuilt Docker images are no longer available.** The images previously published to the Stanford Container Registry (`scr.svc.stanford.edu/tambe-lab/gainsight`) have been retired.
> Build the image locally from the `Dockerfile` instead (this requires all submodules to be checked out):

```bash
DOCKER_BUILDKIT=1 docker build --target final -t gainsight:latest .
docker run --gpus all -it --rm --cap-add=SYS_ADMIN gainsight:latest
```

You can then run a sample CUDA program using the GPU simulator backend by running the following command within the Docker container:

```bash
cd /gainsight && conda activate gainsight
bash scripts/pipe_cleaner.sh
```

After the script finishes, you can view the output in the `logs/render` directory.
You can refer to [the data format wiki page](https://github.com/peijli/gainsight/wiki/Data-Formats) for more information about what each of the output files means.

#### Arbitrary Workloads

Another quick example of running the arbitrary CUDA programs using the Accel-Sim GPU simulator backend is as follows:

```bash
cd /gainsight && conda activate gainsight
bash scripts/gpu_trace.sh <workload_name> <args>
bash scripts/gpu_replay.sh <workload_name> <args>
```

Then you can view the output in the `logs/<workload_name>` directory.

## Project File Structure

This section provides a brief overview of the project file structure; with each subsection describing the purpose of each directory.

The root directory contains the following files:

- `README.md`: This file. `logo.png` and `org.png` are image assets used in in this file.
- `Updates.md`: A description of features that were still work in progress when the repository was archived and were never documented in the wiki.
- Other essential documentation:
    - `LICENSE`: The license file for the project.
    - `CHANGELOG`: The changelog file for the project.
    - `CONTRIBUTING`: Contribution status (the project is archived and no longer accepts contributions).
    - `CITATION.cff`: Citation metadata; GitHub uses it for the "Cite this repository" button.
- `setup_template.sh`: A template script used to set up the project environment. Duplicate this file to `setup.sh` and modify it to set up your environment.
- `pyproject.toml`: The Python environment for the project and its submodules, for use with [uv](https://docs.astral.sh/uv/). `uv.lock` pins every package version, and `.python-version` selects Python 3.12.
- `requirements.txt`: The Python package requirements used by the `Dockerfile`'s conda environment.
- `Dockerfile`: The Dockerfile used to build the Docker image for the project.
    - The file `.dockerignore` is used to exclude files from the Docker image.
    - The file `.gitlab-ci.yml` was used for GitLab CI/CD to publish the Docker image. It is inactive since the repository was archived and is kept for reference.
- Other auxiliary Git files:
    - `.gitignore`: The gitignore file for the project.
    - `.gitmodules`: The gitmodules file for the project. This file is used to track the submodules in the project.

### Simulation or Execution-based Backend

The `backend` directory contains the source code for various supported backends.
Currently supported backends include the following two submodules:

- [`accel-sim`](https://github.com/peijli/accel-sim-framework): A modified fork of the [Accel-Sim framework](https://accel-sim.github.io) to simulate SASS traces from disassembled CUDA kernels to acquire fine-grained memory access information for the most precise profiling results.
- [`scale-sim`](https://github.com/peijli/gainsight-scalesim): A modified fork of the [SCALE-Sim-v2 framework](https://scalesim-project.github.io) to simulate systolic array accelerators for matrix algebra and machine learning workloads.

In addition, the `backend/python-scripts` directory contains Python scripts that can be used to run either backend and process the output data.
Refer to the [backend documentation](https://github.com/peijli/gainsight/wiki/Backend) for more information.

For further automation, the `scripts` directory contains shell scripts that can be used to run the backends and the frontend in a single command.

### Data Processing Frontend

The `frontend` directory contains the source code for the frontend that processes the memory access information acquired from the backend and calculates the cache data lifetime and other relevant metrics, and outputs JSON reports for each workload.
The JSON files are then used to generate visualizations of the memory access patterns and data lifetimes in <https://gainsight.stanford.edu>.

### Workloads

The `workloads` directory contains the source code for various workloads that can be used to test the profiler.
Currently supported workloads include:

- `polybenchGpu`: A set of CUDA kernels from the Polybench benchmark suite. Run each benchmark binary under the `workloads/polybenchGpu/bin` directory.
- `mlperf-hugging-face`: A set of models hosted on Hugging Face's Model Hub that are used in the MLPerf Inference benchmark suite. Run each individual model using their associated Python scripts: `python3 <model_name>.py`.

### Other Directories

The `lib` directory contains the source code for various libraries that are used by the profiler, namely PyBind 11 and NVBit 1.7.

The `logs` directory is created at runtime (it is not tracked in Git) and contains the logs generated by the profiler -- including those bridging the gap between the backend and the frontend.

The `scripts` directory contains shell scripts that can be used to run the backends and the frontend in a single command.

The `notebook` directory contains temporary Jupyter notebooks that assist in the postprocessing and visualization of the log data.

## Publication

For more information about technical details and experimental results, please refer to the publication located at <https://arxiv.org/abs/2504.14866>.
In order to cite this work, please use the following BibTeX entry:

```bibtex
@misc{gainsight,
    title={GainSight: Application-Guided Profiling for Composing Heterogeneous On-Chip Memories in AI Hardware Accelerators},
    author={Peijing Li and Matthew Hung and Yiming Tan and Konstantin Hoßfeld and Jake Cheng Jiajun and Shuhan Liu and Lixian Yan and Xinxin Wang and H. -S. Philip Wong and Thierry Tambe},
    year={2025},
    eprint={2504.14866},
    archivePrefix={arXiv},
    primaryClass={cs.AR},
    url={https://doi.org/10.48550/arXiv.2504.14866},
}
```

### License

This project is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.
