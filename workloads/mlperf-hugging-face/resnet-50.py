# Load model directly
from transformers import AutoImageProcessor, AutoModelForImageClassification
from huggingface_hub import login
from PIL import Image
import torch, os

login(token=os.getenv('HUGGINGFACE_TOKEN', ''))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
processor = AutoImageProcessor.from_pretrained("microsoft/resnet-50")
model = AutoModelForImageClassification.from_pretrained("microsoft/resnet-50").to(device)
image_path = os.path.join(
    os.path.dirname(__file__), "20241118_Fall7.jpg"
)
image = Image.open(image_path).convert("RGB")
inputs = processor(image, return_tensors="pt").to(device)
with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits
    
predicted_class_idx = logits.argmax(-1).item()
print(f"Predicted class index: {predicted_class_idx}")
