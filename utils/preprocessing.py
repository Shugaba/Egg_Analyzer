"""
=========================================================
Image Preprocessing
Egg Quality Assessment System
=========================================================
"""

from PIL import Image
import numpy as np
from config import IMAGE_SIZE


class ImagePreprocessor:

    @staticmethod
    def load_image(uploaded_file):
        """
        Load image from Streamlit uploader.
        """
        image = Image.open(uploaded_file)
        return image.convert("RGB")

    @staticmethod
    def resize(image):
        """
        Resize image to model input size.
        """
        return image.resize(IMAGE_SIZE)

    @staticmethod
    def normalize(image):
        """
        Convert image to float32 and normalize.
        """
        image = np.asarray(image).astype("float32")
        image = image / 255.0
        return image

    @staticmethod
    def prepare(image):
        """
        Full preprocessing pipeline.
        """
        image = ImagePreprocessor.resize(image)
        image = ImagePreprocessor.normalize(image)
        image = np.expand_dims(image, axis=0)
        return image