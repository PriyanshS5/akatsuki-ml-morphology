#!/usr/bin/env python3
"""
1_extract_embeddings.py

Reads PNG images from the filtered folder, uses MobileNetV2 (ImageNet weights)
to extract feature vectors (global-average pooled), and saves:
 - embeddings.npy        (N x D float32 array)
 - files.csv             (ordered list of filenames)

Assumes images are grayscale or RGB PNGs. Resizes to IMG_SIZE.
"""

import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image

# --- TensorFlow / Keras imports (important) ---
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array

# ---------------- CONFIG ----------------
FILTERED_DIR = "Akatsuki_filtered"   # folder with filtered PNGs (created by filter script)
OUT_DIR = os.path.join(FILTERED_DIR, "embeddings")
IMG_SIZE = (224, 224)                # input size for MobileNetV2
BATCH = 32
# ----------------------------------------

os.makedirs(OUT_DIR, exist_ok=True)

def load_image(path, target=IMG_SIZE):
    """Load image, convert to RGB, resize, return numpy array."""
    img = Image.open(path).convert("RGB").resize(target, Image.LANCZOS)
    arr = img_to_array(img)  # H W C, float32
    return arr

def make_model(input_shape=(224,224,3)):
    """Return a MobileNetV2 model that outputs pooled feature vectors."""
    base = MobileNetV2(weights="imagenet", include_top=False, pooling="avg", input_shape=input_shape)
    # We will use base output directly
    return base

def main():
    # find png files
    png_files = sorted([
        os.path.join(FILTERED_DIR, f) for f in os.listdir(FILTERED_DIR)
        if f.lower().endswith(".png")
    ])
    print("Found", len(png_files), "PNG files in", FILTERED_DIR)
    if len(png_files) == 0:
        print("No PNGs found. Check FILTERED_DIR.")
        return

    model = make_model(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    print("MobileNetV2 loaded. Extracting embeddings...")

    embeddings = []
    filenames = []

    # process in batches
    for i in tqdm(range(0, len(png_files), BATCH), desc="Batches"):
        batch_files = png_files[i:i+BATCH]
        batch_imgs = np.zeros((len(batch_files), IMG_SIZE[0], IMG_SIZE[1], 3), dtype=np.float32)
        for j, p in enumerate(batch_files):
            try:
                arr = load_image(p, target=IMG_SIZE)
                arr = preprocess_input(arr)   # MobileNetV2 preprocessing
                batch_imgs[j] = arr
            except Exception as e:
                print("Error loading", p, e)
        # get embeddings
        feats = model.predict(batch_imgs, verbose=0)   # shape (B, D)
        embeddings.append(feats)
        filenames.extend([os.path.basename(p) for p in batch_files])

    embeddings = np.vstack(embeddings).astype(np.float32)
    print("Embeddings shape:", embeddings.shape)

    # save outputs
    np.save(os.path.join(OUT_DIR, "embeddings.npy"), embeddings)
    pd.DataFrame({"file": filenames}).to_csv(os.path.join(OUT_DIR, "files.csv"), index=False)
    print("Saved embeddings and files.csv to", OUT_DIR)

if __name__ == "__main__":
    main()
