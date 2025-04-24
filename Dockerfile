# syntax=docker/dockerfile:1.0.0-experimental
# Copyright 2025 Peijing Li and Stanford University
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      https://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Build using the following command:
# DOCKER_BUILDKIT=1 docker build --target base -t tambe-lab/gainsight:base --ssh default=~/.ssh/id_ed25519 .
# Run using the following command:
# docker run --gpus all -it --rm tambe-lab/gainsight:base
# The built docker image has a size of 32.7GB over 617.7 seconds

# Pull base image and set shell
FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04 AS base
SHELL ["/bin/bash", "-c"]

# Define build arguments
ARG SSH_PRIVATE_KEY
ARG CI_BUILD="false"

# Install essential packages and update repositories
RUN apt-get update && apt-get -y upgrade
# Pacific Time used as default timezone, change as needed
RUN ln -fs /usr/share/zoneinfo/America/Los_Angeles /etc/localtime
RUN DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends
RUN apt-get -y install apt-utils software-properties-common

# Install other build tools
RUN apt-get -y install git openssh-client wget build-essential g++ vim \
    cmake xutils-dev bison zlib1g-dev flex libglu1-mesa-dev libssl-dev \
    libxml2-dev libboost-all-dev libxml2-dev freeglut3-dev libxmu-dev \
    libxi-dev nsight-compute-2025.1.0
# RUN apt remove --purge -y nsight-compute-2022.3.0
RUN apt-get -y autoremove && apt-get -y autoclean
WORKDIR /opt
ADD https://repo.anaconda.com/miniconda/Miniconda3-py38_23.11.0-2-Linux-x86_64.sh Miniconda3-py38_23.11.0-2-Linux-x86_64.sh
RUN bash Miniconda3-py38_23.11.0-2-Linux-x86_64.sh -b -p /opt/anaconda3
RUN rm Miniconda3-py38_23.11.0-2-Linux-x86_64.sh
ENV PATH=/opt/anaconda3/bin:$PATH
RUN ./anaconda3/bin/conda init bash
# RUN source /root/.bashrc
SHELL ["/bin/bash", "-c"]
RUN /opt/anaconda3/bin/conda create -y -n gainsight python=3.12

FROM base AS prereqs

# Setup repository - either from CI context or by cloning
# WORKDIR /
# RUN mkdir -p -m 0600 ~/.ssh && ssh-keyscan github.com >> ~/.ssh/known_hosts && ssh-keyscan gitlab.com >> ~/.ssh/known_hosts && ssh-keyscan code.stanford.edu >> ~/.ssh/known_hosts

# Copy repository if CI_BUILD is true, otherwise clone it
# RUN --mount=type=ssh if [ "$CI_BUILD" = "false" ]; then \
#     echo "Manual build detected. Cloning repository."; \
#     git clone --recursive git@code.stanford.edu:tambe-lab/gainsight.git; \
#     fi

# COMMENT THIS OUT IF NOT USING SSH
COPY . /gainsight
# COPY ./backend/accel-sim/util/tracer_nvbit /gainsight/backend/accel-sim/util/tracer_nvbit
# COPY ./lib /gainsight/lib
# COPY ./backend/accel-sim/gpu-simulator/extern /gainsight/backend/accel-sim/gpu-simulator/extern

# Set symbolic links
RUN rm -rf /gainsight/backend/accel-sim/util/tracer_nvbit/nvbit_release
# RUN mkdir -p /gainsight/backend/accel-sim/util/tracer_nvbit
RUN ln -sfn /gainsight/lib/nvbit_release /gainsight/backend/accel-sim/util/tracer_nvbit/nvbit_release
RUN rm -rf /gainsight/backend/accel-sim/gpu-simulator/extern/pybind11
RUN mkdir -p /gainsight/backend/accel-sim/gpu-simulator/extern
RUN ln -sfn /gainsight/lib/pybind11 /gainsight/backend/accel-sim/gpu-simulator/extern/pybind11
RUN mkdir -p logs
# RUN ln -sfn /gainsight/lib/nvbit_release/core/libnvbit.a /gainsight/backend/ncu-nvbit/libnvbit.a

# Set environment variables
ENV CUDA_INSTALL_PATH=/usr/local/cuda-11.8
ENV PTXAS_CUDA_INSTALL_PATH=/usr/local/cuda-11.8
ENV CUDNN_PATH=/usr/include
RUN ln -sfn /opt/anaconda3/envs/gainsight/lib /opt/anaconda3/envs/gainsight/lib64
RUN ln -sfn $CUDA_INSTALL_PATH/lib64 $CUDA_INSTALL_PATH/targets/x86_64-linux/lib
ENV PROJECT_ROOT=/gainsight
ENV PYTHONPATH=/opt/nvidia/nsight-compute/2025.1.0/extras/python:${PYTHONPATH}
ENV PATH=${CUDA_INSTALL_PATH}/bin:${PATH}
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64/stubs/:$CUDA_INSTALL_PATH/lib64:$CUDA_INSTALL_PATH/lib:$CUDNN_PATH:/usr/lib/x86_64-linux-gnu:/usr/lib:$LD_LIBRARY_PATH
ENV LDFLAGS="-L/usr/local/cuda/lib64/stubs/ -L$CUDA_INSTALL_PATH/lib64 -L$CUDA_INSTALL_PATH/lib -L$CUDNN_PATH -L/usr/lib/x86_64-linux-gnu -L/usr/lib"
ENV ACCELSIM_ROOT=/gainsight/backend/accel-sim/gpu-simulator
ENV GPGPUSIM_ROOT=/gainsight/backend/accel-sim/gpu-simulator/gpgpu-sim
ENV GPUAPPS_ROOT=/gainsight/workloads/accel-sim-benchmarks

FROM prereqs AS python_env

# Install Python requirements
WORKDIR /gainsight
RUN echo "conda activate gainsight" >> /root/.bashrc
SHELL ["/opt/anaconda3/bin/conda", "run", "--no-capture-output", "-n", "gainsight", "/bin/bash", "-c"]
RUN MAKEFLAGS="-j$(nproc)" pip3 install torch torchdata torchtext torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118 
SHELL ["/opt/anaconda3/bin/conda", "run", "--no-capture-output", "-n", "gainsight", "/bin/bash", "-c"]
RUN MAKEFLAGS="-j$(nproc)" pip3 install -I -r requirements.txt

# Install SCALE-Sim
WORKDIR /gainsight/backend/scalesim/scale-sim-v2
SHELL ["/opt/anaconda3/bin/conda", "run", "--no-capture-output", "-n", "gainsight", "/bin/bash", "-c"]
RUN python3 setup.py install

FROM python_env AS final

# Build Accel-Sim
# Make Accel-Sim Tracer
WORKDIR /gainsight/backend/accel-sim/util/tracer_nvbit
ENV BASH_ROOT=/gainsight/backend/accel-sim/util/tracer_nvbit
RUN make -j
ENV TRACER_PATH=/gainsight/backend/accel-sim/util/tracer_nvbit
ENV TRACER_TOOLS=/gainsight/backend/accel-sim/util/tracer_nvbit/tracer_tool
ENV TRACER_LIB=/gainsight/backend/accel-sim/util/tracer_nvbit/tracer_tool/tracer_tool.so
ENV TRACER_POST_PROCESS=/gainsight/backend/accel-sim/util/tracer_nvbit/tracer_tool/traces-processing/post-traces-processing

# Make Accel-Sim
WORKDIR /gainsight/backend/accel-sim/gpu-simulator/
RUN source setup_environment.sh && make -j$(nproc)

# Make NVBit Runtime
WORKDIR /gainsight/backend/ncu-nvbit
RUN make -j$(nproc)

# Make Polybench binaries
WORKDIR /gainsight/workloads/polybenchGpu/CUDA
RUN bash compileCodes.sh

# Install cuDNN
# Don't install cuDNN 9 for now unless workloads introduce breaking changes
# RUN apt-get -y install cudnn9-cuda-11
# RUN pip3 install nvidia_cudnn_frontend
# RUN python3 -c "import cudnn"

# Build GPGPU-Sim workloads
# WORKDIR /gainsight/workloads/accel-sim-benchmarks
# RUN source ./src/setup_environment && make all -i -j$(nproc) -C ./src 
# Download data manually to reduce size of Docker images
# RUN make data -C ./src
# RUN rm -rf all.gpgpu-sim-app-data.tgz

# Get CUDA samples manually to reduce size of Docker images
# WORKDIR /gainsight/workloads
# RUN wget https://github.com/NVIDIA/cuda-samples/archive/refs/tags/v11.8.tar.gz
# RUN tar -xzvf v11.8.tar.gz
# WORKDIR /gainsight/workloads/cuda-samples-11.8
# RUN make -j$(nproc)
