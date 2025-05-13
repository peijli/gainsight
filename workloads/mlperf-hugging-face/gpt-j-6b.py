"""
 Copyright 2025 Peijing Li and Stanford University

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

      https://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 """

from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import login
import torch, os

# Login to Hugging Face (consider using environment variables instead of hardcoded tokens)
login(token=os.getenv('HUGGINGFACE_TOKEN', ''))

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained("EleutherAI/gpt-j-6b")
# Set pad_token_id explicitly to avoid warnings
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

model = AutoModelForCausalLM.from_pretrained("EleutherAI/gpt-j-6b").to(device)

# Prepare input
input_text = "The Leland Stanford Junior University Marching Band"
input_ids = tokenizer(input_text, return_tensors="pt").to(device)

# Generate text
outputs = model.generate(
    **input_ids,
    max_new_tokens=20,
    do_sample=True,
    temperature=0.8,
    top_k=50,
    top_p=0.95,
    # Remove early_stopping as we're not using beam search
)

# Print result
print("\nInput text:", input_text)
print("\nGenerated output:")
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
