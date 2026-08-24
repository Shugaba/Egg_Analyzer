from utils.preprocessing import ImagePreprocessor
from PIL import Image

image = Image.new("RGB", (800, 600), color="white")

processed = ImagePreprocessor.prepare(image)

print("Shape:", processed.shape)
print("Type:", processed.dtype)
print("Min:", processed.min())
print("Max:", processed.max())