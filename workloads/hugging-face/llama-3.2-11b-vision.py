import torch, os
from PIL import Image
from transformers import MllamaForConditionalGeneration, AutoProcessor
from huggingface_hub import login

# Login to Hugging Face (consider using environment variables instead of hardcoded tokens)
login(token='REDACTED_HF_TOKEN')
# Check if CUDA is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

model_id = "meta-llama/Llama-3.2-11B-Vision"
model = MllamaForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="cuda",
)
processor = AutoProcessor.from_pretrained(model_id)

image_path = os.path.join(
    os.path.dirname(__file__), "20241118_Fall7.jpg"
)

image = Image.open(image_path).convert("RGB")

prompt = "<|image|><|begin_of_text|>If I had to write a haiku for this one"

inputs = processor(image, prompt, return_tensors="pt").to(model.device)

output = model.generate(**inputs, max_new_tokens=20)
output_text = processor.decode(output[0], skip_special_tokens=True)
print(f"Generated caption: {output_text}")
