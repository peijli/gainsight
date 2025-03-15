from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import login
import torch

login(token='REDACTED_HF_TOKEN')
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B").to(device)

input_text = "Andrew Luck"
input_ids = tokenizer(input_text, return_tensors="pt").to(device)

outputs = model.generate(
    **input_ids,
    max_new_tokens=3,
    do_sample=True,
    temperature=0.8,
    top_k=50,
    top_p=0.95,
    early_stopping=True,
)

print(tokenizer.decode(outputs[0]))

