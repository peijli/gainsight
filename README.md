# Root Repository for Gainsight

This repository contains the source code for the Gainsight project, which aims to profile memory access patterns in machine learning workloads to align program behavior with the characteristics of gain cell memories and other forms of emerging on-chip memory.

## Wiki

**More detailed information about the project can be found in the [wiki](https://code.stanford.edu/tambe-lab/gainsight/-/wikis/home).**

## Project TODO List

- [ ] Incorporate domain knowledge about gain cell memories to reason about data retention times and benefits of gain cell memories.
- [ ] Update Wiki to reflect current state of unified scripts.
- [ ] Think of more turnkey solutions for profiling on any given backend and workload.

```
CUDA_VISIBLE_DEVICES=1 python3 main.py --model Transformer --emsize 32 --nlayers 4 --cuda --nhead 4 --batch_size 32 --epochs 5
python3 generate.py --words 10 --cuda --seed 114514 --log-interval 1
python3 /gainsight/backend/python-scripts/accel-sim.py python3 /gainsight/workloads/pytorch-examples/word_language_model/generate.py --checkpoint /gainsight/workloads/pytorch-examples/word_language_model/model.pt --words 10 --cuda --seed 114514 --log-interval 1

python3 /gainsight/backend/python-scripts/accel-sim.py python3 /gainsight/workloads/pytorch-examples/word_language_model/generate.py --checkpoint /gainsight/workloads/pytorch-examples/word_language_model/model.pt --data=/gainsight/workloads/pytorch-examples/word_language_model/data/wikitext-2/  --words 10 --cuda --seed 114514 --log-interval 1
```

## Installation

Docker is the preferred method of running this project.
This project was originally built with Docker version 27.3.1 and NVIDIA Container Toolkit version 1.17.4.
It is assumed that you are running a *nix-based operation system of the x86_64 architecture with an NVIDIA GPU from anywhere between the Kepler and Hopper architectures.
Please refer to the [official Docker documentation](https://docs.docker.com/engine/install/) for instructions on how to install Docker and the [official NVIDIA Container Toolkit documentation](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) for instructions on how to install the NVIDIA Container Toolkit.

After installing Docker and the NVIDIA Container Toolkit, you can build the Docker image by running the following command. 

```bash
DOCKER_BUILDKIT=1 docker build --target base -t gainsight:base --ssh default=[PATH TO SSH PRIVATE KEY] .
```

Note that you will need to replace `[PATH TO SSH PRIVATE KEY]` with the path to your SSH private key that can grant you access to this repository.
The build process will take about 10 minutes and requires about 33 GB of disk space.

After building the Docker image, you can run the Docker container and interact with the tool by running the following command:

```bash
docker run --gpus all -it --rm gainsight:base
```

### Source Code

It is essential to clone this repository with the `--recursive` flag to ensure that all submodules are cloned as well. If you have already cloned the repository without the `--recursive` flag, you can run the following command to clone the submodules:

```bash
git clone --recursive git@code.stanford.edu:tambe-lab/gainsight.git
git submodule update --init --recursive
```


