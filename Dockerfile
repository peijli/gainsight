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
# DOCKER_BUILDKIT=1 docker build -t gainsight:clean --ssh default=[PATH_TO_SSH_KEY] .
# docker run --gpus all -it --rm gainsight:clean
# The built docker image has a size of 23.8GB

# Stage 1: Build the image and dependencies
# Pull base image and set shell
FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu20.04 AS gainsight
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
RUN apt-get update

# Install other build tools
RUN apt-get -y install python3.12 python3.12-dev python3-pip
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
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64/stubs/:$LD_LIBRARY_PATH
ENV CUDA_INSTALL_PATH=/usr/local/cuda-11.8
ENV PTXAS_CUDA_INSTALL_PATH=/usr/local/cuda-11.8
ENV CUDNN_PATH=/usr/include
ENV PROJECT_ROOT=/gainsight
ENV GPUAPPS_ROOT=/gainsight/workloads/accel-sim-benchmarks
ENV PYTHONPATH=/opt/nvidia/nsight-compute/2022.3.0/extras/python:${PYTHONPATH}
ENV PATH=${CUDA_INSTALL_PATH}/bin:${PATH}

# Install Python requirements
WORKDIR /gainsight
RUN pip3 install torch torchdata torchtext torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
RUN pip3 install -r requirements.txt
RUN python3 -c "import ncu_report"

# Stage 2: Build GPGPU-Sim workloads
# FROM gainsight_base AS gainsight_wkld
WORKDIR /gainsight/workloads/accel-sim-benchmarks
RUN source ./src/setup_environment
RUN make all -i -j -C ./src
RUN make data -C ./src

# Stage 3: Build Accel-Sim
# FROM gainsight AS gainsight_accel_sim
# SHELL ["/bin/bash", "-c"]
# Set environment variables
# ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64/stubs/:$LD_LIBRARY_PATH
# ENV CUDA_INSTALL_PATH=/usr/local/cuda-11.8
# ENV PTXAS_CUDA_INSTALL_PATH=/usr/local/cuda-11.8
# ENV CUDNN_PATH=/usr/include
# ENV PROJECT_ROOT=/gainsight
# ENV GPUAPPS_ROOT=/gainsight/workloads/accel-sim-benchmarks
# ENV PYTHONPATH=/opt/nvidia/nsight-compute/2022.3.0/extras/python:${PYTHONPATH}
# ENV PATH=${CUDA_INSTALL_PATH}/bin:${PATH}

# Make Accel-Sim Tracer
WORKDIR /gainsight/backend/accel-sim/util/tracer_nvbit
ENV BASH_ROOT=/gainsight/backend/accel-sim/util/tracer_nvbit
RUN ln -sfn /gainsight/lib/nvbit_release /gainsight/backend/accel-sim/util/tracer_nvbit/nvbit_release
RUN make -j
# TODO: configure additional environment variables related to tracer_nvbit

# Make Accel-Sim
WORKDIR /gainsight/backend/accel-sim
RUN source ./gpu-simulator/setup_environment.sh
# ENV ACCELSIM_SETUP_ENVIRONMENT_WAS_RUN=1
# ENV GPGPUSIM_SETUP_ENVIRONMENT_WAS_RUN=1

# ENV ACCELSIM_ROOT=/gainsight/backend/accel-sim/gpu-simulator
# ENV GPGPUSIM_ROOT=/gainsight/backend/accel-sim/gpu-simulator/gpgpu-sim
# ENV ACCELSIM_CONFIG=release
# ENV PYTHONPATH=$ACCELSIM_ROOT/build/$ACCELSIM_CONFIG:$PYTHONPATH
# RUN mkdir -p $ACCELSIM_ROOT/extern
# RUN rm -rf $ACCELSIM_ROOT/extern/pybind11
# RUN git clone --depth 1 -b master https://github.com/pybind/pybind11.git $ACCELSIM_ROOT/extern/pybind11
# RUN source ./gpu-simulator/gpgpu-sim/setup_environment $ACCELSIM_CONFIG
RUN make -j -C ./gpu-simulator/

# Update repositories
# WORKDIR /gainsight
# RUN --mount=type=ssh git fetch --all
# RUN --mount=type=ssh git pull

# Build GPGPU-Sim
# TODO: there are bugs in the tracer build process
# WORKDIR /gainsight/backend/accel-sim/
# RUN ./util/tracer_nvbit/install_nvbit.sh
# RUN make -C ./util/tracer_nvbit/
# RUN source ./gpu-simulator/setup_environment.sh
# RUN make -j -C ./gpu-simulator/
# RUN export PATH=$CUDA_INSTALL_PATH/bin:$PATH \
# && git clone https://github.com/accel-sim/gpu-app-collection \
# && source ./gpu-app-collection/src/setup_environment \
# && make -j -C ./gpu-app-collection/src rodinia_2.0-ft \
# && make -j -C ./gpu-app-collection/src GPU_Microbenchmark \
# && make -j -C ./gpu-app-collection/src data \
# && rm gpucomputingsdk_4.2.9_linux.run \
# && rm -rf 4.2
