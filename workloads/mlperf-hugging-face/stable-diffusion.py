from diffusers import DiffusionPipeline
from huggingface_hub import login
import torch, os

login(token=os.getenv('HUGGINGFACE_TOKEN', ''))
pipe = DiffusionPipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-medium")

prompt = "A snare drummer of the Leland Stanford Junior University Marching Band wearing a red vest, in the style of a Renaissance painting"
pipe = pipe.to("cuda")
# Generate image
image = pipe(prompt).images[0]
image.save("output.png")
