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

# FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu20.04
FROM gainsight_peli

SHELL ["/bin/bash", "-c"]
# ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64/stubs/:$LD_LIBRARY_PATH
# RUN nvcc --version
# RUN apt-get update
# RUN apt-get -y upgrade
# RUN ln -fs /usr/share/zoneinfo/America/Los_Angeles /etc/localtime
# RUN DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends
# RUN apt-get -y install apt-utils software-properties-common

# RUN apt-get -y install git openssh-client wget build-essential g++ vim cmake
# RUN apt-get -y install xutils-dev bison zlib1g-dev flex libglu1-mesa-dev libssl-dev libxml2-dev libboost-all-dev libxml2-dev 
# RUN apt-get -y install python-setuptools python-dev python3-pip
# RUN apt-get -y autoremove
# RUN apt-get -y autoclean
# RUN pip3 install pyyaml plotly psutil scikit-learn pandas numpy matplotlib
# RUN mkdir -p -m 0600 ~/.ssh && ssh-keyscan github.com >> ~/.ssh/known_hosts && ssh-keyscan gitlab.com >> ~/.ssh/known_hosts && ssh-keyscan code.stanford.edu >> ~/.ssh/known_hosts
# RUN --mount=type=ssh git clone --recursive git@code.stanford.edu:tambe-lab/gainsight.git

WORKDIR /gainsight
RUN pip3 install -r requirements.txt
ENV CUDA_INSTALL_PATH=/usr/local/cuda-11.8
ENV PTXAS_CUDA_INSTALL_PATH=/usr/local/cuda-11.8
ENV CUDNN_PATH=/usr/include
ENV PROJECT_ROOT=/gainsight
ENV GPUAPPS_ROOT=/gainsight/workloads/accel-sim-benchmarks
ENV PYTHONPATH=/opt/nvidia/nsight-compute/2022.3.0/extras/python:${PYTHONPATH}
ENV PATH=${CUDA_INSTALL_PATH}/bin:${PATH}
# ENTRYPOINT ["tail", "-f", "/dev/null"]

# Build GPGPU-Sim
WORKDIR /gainsight/backend/accel-sim/
RUN ./util/tracer_nvbit/install_nvbit.sh
RUN make -C ./util/tracer_nvbit/
RUN source ./gpu-simulator/setup_environment.sh
RUN make -j -C ./gpu-simulator/
# RUN export PATH=$CUDA_INSTALL_PATH/bin:$PATH \
# && git clone https://github.com/accel-sim/gpu-app-collection \
# && source ./gpu-app-collection/src/setup_environment \
# && make -j -C ./gpu-app-collection/src rodinia_2.0-ft \
# && make -j -C ./gpu-app-collection/src GPU_Microbenchmark \
# && make -j -C ./gpu-app-collection/src data \
# && rm gpucomputingsdk_4.2.9_linux.run \
# && rm -rf 4.2
