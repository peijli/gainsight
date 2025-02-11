# syntax=docker/dockerfile:1.0.0-experimental
# Copyright 2025 Peijing Li and Stanford University
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Build using the following command:
# DOCKER_BUILDKIT=1 docker build --target base -t tambe-lab/gainsight:base --ssh default=~/.ssh/id_ed25519 .
# docker run --gpus all -it --rm gainsight:base
# The built docker image has a size of 23.8GB

# Stage 1: Build the image and dependencies
# Pull base image and set shell
FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu20.04 AS base
SHELL ["/bin/bash", "-c"]
RUN ln -snf /bin/bash /bin/sh

# Install essential packages and update repositories
RUN apt-get update
RUN apt-get -y upgrade
# Pacific Time used as default timezone, change as needed
RUN ln -fs /usr/share/zoneinfo/America/Los_Angeles /etc/localtime
RUN DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends
RUN apt-get -y install apt-utils software-properties-common
RUN add-apt-repository ppa:deadsnakes/ppa
# RUN wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-keyring_1.1-1_all.deb
# dpkg -i cuda-keyring_1.1-1_all.deb
RUN apt-get update
RUN apt-get -y upgrade

# Install other build tools
RUN apt-get remove --purge python3.*
RUN apt-get -y autoremove
RUN apt-get -y autoclean
RUN apt-get -y install python3.12 python3.12-dev python3-pip
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1
RUN update-alternatives --install /usr/bin/python python3 /usr/bin/python3.12 1
RUN update-alternatives --set python /usr/bin/python3.12
RUN update-alternatives --set python3 /usr/bin/python3.12
RUN python3 -m pip install --upgrade pip
RUN python3 --version
RUN apt-get -y install git openssh-client wget build-essential g++ vim cmake \
    xutils-dev bison zlib1g-dev flex libglu1-mesa-dev libssl-dev  \
    libxml2-dev libboost-all-dev libxml2-dev 
RUN apt-get -y autoremove
RUN apt-get -y autoclean

# Clone git repositories
RUN mkdir -p -m 0600 ~/.ssh && ssh-keyscan github.com >> ~/.ssh/known_hosts && ssh-keyscan gitlab.com >> ~/.ssh/known_hosts && ssh-keyscan code.stanford.edu >> ~/.ssh/known_hosts
RUN --mount=type=ssh git clone --recursive git@code.stanford.edu:tambe-lab/gainsight.git

# Set environment variables
ENV CUDA_INSTALL_PATH=/usr/local/cuda-11.8
ENV PTXAS_CUDA_INSTALL_PATH=/usr/local/cuda-11.8
ENV CUDNN_PATH=/usr/include
ENV PROJECT_ROOT=/gainsight
ENV PYTHONPATH=/opt/nvidia/nsight-compute/2022.3.0/extras/python:${PYTHONPATH}
ENV PATH=${CUDA_INSTALL_PATH}/bin:${PATH}
RUN ln -sfn $CUDNN_PATH/lib $CUDNN_PATH/lib64
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64/stubs/:$CUDA_INSTALL_PATH/lib64:$CUDA_INSTALL_PATH/lib:$CUDNN_PATH:$LD_LIBRARY_PATH

# Install Python requirements
WORKDIR /gainsight
RUN MAKEFLAGS="-j$(nproc)" pip3 install torch torchdata torchtext torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
RUN MAKEFLAGS="-j$(nproc)" pip3 install -r requirements.txt
RUN python3 -c "import ncu_report"

# Set symbolic links
RUN rm -rf gainsight/backend/accel-sim/util/tracer_nvbit/nvbit_release
RUN ln -sfn /gainsight/lib/nvbit_release /gainsight/backend/accel-sim/util/tracer_nvbit/nvbit_release
RUN rm -rf /gainsight/backend/accel-sim/gpu-simulator/extern/pybind11
RUN mkdir -p /gainsight/backend/accel-sim/gpu-simulator/extern
RUN ln -sfn /gainsight/lib/pybind11 /gainsight/backend/accel-sim/gpu-simulator/extern/pybind11
RUN mkdir -p logs

# Install cuDNN
# Don't install cuDNN 9 for now unless workloads introduce breaking changes
# RUN apt-get -y install cudnn9-cuda-11
# RUN pip3 install nvidia_cudnn_frontend
# RUN python3 -c "import cudnn"

# Stage 2: Build GPGPU-Sim workloads
FROM base AS accel_sim
ENV ACCELSIM_ROOT=/gainsight/backend/accel-sim/gpu-simulator
ENV GPGPUSIM_ROOT=/gainsight/backend/accel-sim/gpu-simulator/gpgpu-sim
ENV GPUAPPS_ROOT=/gainsight/workloads/accel-sim-benchmarks
WORKDIR /gainsight/workloads/accel-sim-benchmarks
RUN source ./src/setup_environment
RUN make all -i -j -C ./src
RUN make data -C ./src

# Stage 3: Build Accel-Sim

# Make Accel-Sim Tracer
WORKDIR /gainsight/backend/accel-sim/util/tracer_nvbit
ENV BASH_ROOT=/gainsight/backend/accel-sim/util/tracer_nvbit
RUN make -j
ENV TRACER_PATH=/gainsight/backend/accel-sim/util/tracer_nvbit
ENV TRACER_TOOLS=/gainsight/backend/accel-sim/util/tracer_nvbit/tracer_tool
ENV TRACER_LIB=/gainsight/backend/accel-sim/util/tracer_nvbit/tracer_tool/tracer_tool.so
ENV TRACER_POST_PROCESS=/gainsight/backend/accel-sim/util/tracer_nvbit/tracer_tool/traces-processing/post-traces-processing

# Make Accel-Sim
WORKDIR /gainsight/backend/accel-sim
RUN source ./gpu-simulator/setup_environment.sh
RUN make -j -C ./gpu-simulator
