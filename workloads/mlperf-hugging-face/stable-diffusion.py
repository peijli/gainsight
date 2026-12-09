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

from diffusers import DiffusionPipeline
from huggingface_hub import login
import os

login(token=os.getenv('HUGGINGFACE_TOKEN', ''))
pipe = DiffusionPipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-medium")

prompt = "A snare drummer of the Leland Stanford Junior University Marching Band wearing a red vest, in the style of a Renaissance painting"
pipe = pipe.to("cuda")
# Generate image
image = pipe(prompt).images[0]
image.save("output.png")
