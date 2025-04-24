# Root Repository for Gainsight

This repository contains the source code for the Gainsight project, which aims to profile memory access patterns in machine learning workloads to align program behavior with the characteristics of gain cell memories and other forms of emerging on-chip memory.

## Wiki and Publication

**More detailed information about the implementation and usage of this project can be found in the [wiki](https://code.stanford.edu/tambe-lab/gainsight/-/wikis/home).**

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

## Quick Start

Docker is the preferred method of running this project.
It is assumed that you are running a *nix-based operation system of the x86_64 architecture with an NVIDIA GPU from anywhere between the Kepler and Hopper architectures.
Please refer to the [official Docker documentation](https://docs.docker.com/engine/install/) for instructions on how to install Docker and the [official NVIDIA Container Toolkit documentation](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) for instructions on how to install the NVIDIA Container Toolkit necessary for GPU support.

After building or pulling the Docker image, you can run the Docker container and interact with the tool by running the following command:

```bash
docker run --gpus all -it --rm gainsight:base
```

You can run a sample CUDA program using the GPU simulator backend by running the following command:

```bash
sh scripts/pipe_cleaner.sh
```

After the script finishes, you can view the output in the `logs/render` directory.

### Source Code

It is essential to clone this repository with the `--recursive` flag to ensure that all submodules are cloned as well. If you have already cloned the repository without the `--recursive` flag, you can run the following command to clone the submodules:

```bash
git clone --recursive git@code.stanford.edu:tambe-lab/gainsight.git
git submodule update --init --recursive
```

### License

This project is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.
