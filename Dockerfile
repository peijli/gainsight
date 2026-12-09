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

# Prebuilt images are no longer published (the Stanford Container Registry
# images were retired when the repository was archived). Build locally instead.
# Build using the following command:
# DOCKER_BUILDKIT=1 docker build --target final -t gainsight:latest .
# Run using the following command:
# docker run --gpus all -it --rm --cap-add=SYS_ADMIN gainsight:latest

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
RUN DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends apt-utils software-properties-common

# Install other build tools
ENV NCU_VERSION=2024.3.2
RUN apt-get clean && apt-get update
RUN apt-get -y install git openssh-client wget build-essential g++ vim \
    cmake xutils-dev bison zlib1g-dev flex libglu1-mesa-dev libssl-dev \
    libxml2-dev libboost-all-dev libxml2-dev freeglut3-dev libxmu-dev \
    libxi-dev fish bzip2 nsight-compute-${NCU_VERSION}
RUN apt remove --purge -y nsight-compute-2022.3.0
RUN apt-get -y autoremove && apt-get -y autoclean

# Install Miniconda
WORKDIR /opt
ADD https://repo.anaconda.com/miniconda/Miniconda3-py38_23.11.0-2-Linux-x86_64.sh Miniconda3-py38_23.11.0-2-Linux-x86_64.sh
RUN bash Miniconda3-py38_23.11.0-2-Linux-x86_64.sh -b -p /opt/anaconda3
RUN rm Miniconda3-py38_23.11.0-2-Linux-x86_64.sh
ENV PATH=/opt/anaconda3/bin:/opt/nvidia/nsight-compute/${NCU_VERSION}:$PATH
RUN /opt/anaconda3/bin/conda init bash

# Set common environment variables
ENV CUDA_INSTALL_PATH=/usr/local/cuda-11.8
ENV PTXAS_CUDA_INSTALL_PATH=/usr/local/cuda-11.8
ENV CUDNN_PATH=/usr/include
ENV PATH=${CUDA_INSTALL_PATH}/bin:${PATH}
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64/stubs/:$CUDA_INSTALL_PATH/lib64:$CUDA_INSTALL_PATH/lib:$CUDNN_PATH:/usr/lib/x86_64-linux-gnu:/usr/lib:$LD_LIBRARY_PATH
ENV LDFLAGS="-L/usr/local/cuda/lib64/stubs/ -L$CUDA_INSTALL_PATH/lib64 -L$CUDA_INSTALL_PATH/lib -L$CUDNN_PATH -L/usr/lib/x86_64-linux-gnu -L/usr/lib"
ENV PROJECT_ROOT=/gainsight
ENV PYTHONPATH=/opt/nvidia/nsight-compute/${NCU_VERSION}/extras/python:${PYTHONPATH}
RUN ln -sfn $CUDA_INSTALL_PATH/lib64 $CUDA_INSTALL_PATH/targets/x86_64-linux/lib

# --- Python Environment Setup Stage ---
FROM base AS python_deps
SHELL ["/bin/bash", "-c"]
# Create conda environment
RUN /opt/anaconda3/bin/conda create -y -n gainsight python=3.12
RUN echo "conda activate gainsight" >> /root/.bashrc
# Install PyTorch separately as it's large and changes less often than requirements.txt
SHELL ["/opt/anaconda3/bin/conda", "run", "--no-capture-output", "-n", "gainsight", "/bin/bash", "-c"]
RUN MAKEFLAGS="-j$(nproc)" pip3 install torch torchdata torchtext torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

WORKDIR ${PROJECT_ROOT}
# Copy only files needed for dependency installation
COPY requirements.txt ./

# Install Python requirements from requirements.txt
SHELL ["/opt/anaconda3/bin/conda", "run", "--no-capture-output", "-n", "gainsight", "/bin/bash", "-c"]
RUN MAKEFLAGS="-j$(nproc)" pip3 install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu118

FROM python_deps AS scale_sim
# Install SCALE-Sim
COPY backend/scalesim ./backend/scalesim 
WORKDIR ${PROJECT_ROOT}/backend/scalesim/scale-sim-v2
SHELL ["/opt/anaconda3/bin/conda", "run", "--no-capture-output", "-n", "gainsight", "/bin/bash", "-c"]
RUN python3 setup.py install
RUN ln -sfn /opt/anaconda3/envs/gainsight/lib /opt/anaconda3/envs/gainsight/lib64 # Link lib64 after install

# --- Builder Stage ---
FROM scale_sim as accel_sim
WORKDIR ${PROJECT_ROOT}

# Copy accel-sim and lib directories
COPY backend/accel-sim ./backend/accel-sim
COPY lib ./lib

# Download NVIDIA's proprietary NVBit core, which is not stored in git
# (skipped if lib/nvbit_release/core/libnvbit.a is already present)
RUN bash ${PROJECT_ROOT}/lib/nvbit_release/fetch_nvbit_core.sh

# Set symbolic links (dependent on the full code being present)
RUN rm -rf ${PROJECT_ROOT}/backend/accel-sim/util/tracer_nvbit/nvbit_release
RUN ln -sfn ${PROJECT_ROOT}/lib/nvbit_release ${PROJECT_ROOT}/backend/accel-sim/util/tracer_nvbit/nvbit_release
RUN rm -rf ${PROJECT_ROOT}/backend/accel-sim/gpu-simulator/extern/pybind11
RUN mkdir -p ${PROJECT_ROOT}/backend/accel-sim/gpu-simulator/extern
RUN ln -sfn ${PROJECT_ROOT}/lib/pybind11 ${PROJECT_ROOT}/backend/accel-sim/gpu-simulator/extern/pybind11
RUN mkdir -p ${PROJECT_ROOT}/logs

# Set environment variables dependent on code structure
ENV ACCELSIM_ROOT=${PROJECT_ROOT}/backend/accel-sim/gpu-simulator
ENV GPGPUSIM_ROOT=${PROJECT_ROOT}/backend/accel-sim/gpu-simulator/gpgpu-sim
ENV GPUAPPS_ROOT=${PROJECT_ROOT}/workloads/accel-sim-benchmarks
ENV TRACER_PATH=${PROJECT_ROOT}/backend/accel-sim/util/tracer_nvbit
ENV TRACER_TOOLS=${PROJECT_ROOT}/backend/accel-sim/util/tracer_nvbit/tracer_tool
ENV TRACER_LIB=${PROJECT_ROOT}/backend/accel-sim/util/tracer_nvbit/tracer_tool/tracer_tool.so
ENV TRACER_POST_PROCESS=${PROJECT_ROOT}/backend/accel-sim/util/tracer_nvbit/tracer_tool/traces-processing/post-traces-processing

# Build Accel-Sim Tracer
WORKDIR ${TRACER_PATH}
RUN ls .
RUN make -j$(nproc)

# Build Accel-Sim
WORKDIR ${ACCELSIM_ROOT}
RUN source setup_environment.sh && make -j$(nproc)

FROM accel_sim as polybench

# Copy Polybench workloads
WORKDIR ${PROJECT_ROOT}
COPY ./workloads/polybenchGpu ./workloads/polybenchGpu

# Build Polybench binaries
WORKDIR ${PROJECT_ROOT}/workloads/polybenchGpu/CUDA
RUN bash ./compileCodes.sh

# --- Final Stage ---
# Use the builder stage as the final image
FROM polybench AS final

# Copy the rest of the code
COPY . ${PROJECT_ROOT}
WORKDIR ${PROJECT_ROOT}
# Copy the setup script
RUN cp ./setup_template.sh ./setup.sh
# Setup script permissions
RUN chmod 777 ./setup.sh
RUN chmod 777 /tmp
RUN chmod 777 /var/tmp

# Example: Set default command
CMD ["/bin/bash"]

# Install cuDNN (Optional - kept commented as in original)
# Don't install cuDNN 9 for now unless workloads introduce breaking changes
# RUN apt-get -y install cudnn9-cuda-11
# RUN pip3 install nvidia_cudnn_frontend
# RUN python3 -c "import cudnn"

# Build GPGPU-Sim workloads (Optional - kept commented as in original)
# WORKDIR ${GPUAPPS_ROOT}
# RUN source ./src/setup_environment && make all -i -j$(nproc) -C ./src
# Download data manually to reduce size of Docker images
# RUN make data -C ./src
# RUN rm -rf all.gpgpu-sim-app-data.tgz

# Get CUDA samples manually (Optional - kept commented as in original)
# WORKDIR ${PROJECT_ROOT}/workloads
# RUN wget https://github.com/NVIDIA/cuda-samples/archive/refs/tags/v11.8.tar.gz
# RUN tar -xzvf v11.8.tar.gz
# WORKDIR ${PROJECT_ROOT}/workloads/cuda-samples-11.8
# RUN make -j$(nproc)
