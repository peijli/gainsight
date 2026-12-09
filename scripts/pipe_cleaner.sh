# Copyright 2025 Peijing Li and Stanford University
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# run setup.sh first to configure PROJECT_ROOT
# project root is ../ relative to this script
if [ -z "$PROJECT_ROOT" ]; then
    PROJECT_ROOT=$(dirname $(dirname $(realpath $0)))
fi
source $PROJECT_ROOT/setup.sh
rm -rf $PROJECT_ROOT/logs/render/traces
bash $PROJECT_ROOT/scripts/gpu_trace.sh --verbose $PROJECT_ROOT/workloads/cuda-render/render/render --size 256x256 rgb
bash $PROJECT_ROOT/scripts/gpu_replay.sh --replay-only --verbose --no-write-allocate $PROJECT_ROOT/workloads/cuda-render/render/render --size 256x256 rgb
rm -rf output_0000.ppm
