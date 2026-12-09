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

# Load model directly
from transformers import AutoTokenizer, AutoModelForMaskedLM
from huggingface_hub import login
import torch
import os

login(token=os.getenv('HUGGINGFACE_TOKEN', ''))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
model = AutoModelForMaskedLM.from_pretrained("google-bert/bert-base-uncased", use_safetensors=False).to(device)

# Prepare input
input_text = "The Leland Stanford Junior University Marching Band"
input_ids = tokenizer(input_text, return_tensors="pt").to(device)

# Generate text
outputs = model(**input_ids)
# Note: BERT is not a generative model, so we typically don't generate text like in causal LM models.
# Instead, we can use the outputs for masked language modeling or other tasks.
# Print result
# print("\nInput text:", input_text)
# print("\nModel outputs:")
# print(outputs)
