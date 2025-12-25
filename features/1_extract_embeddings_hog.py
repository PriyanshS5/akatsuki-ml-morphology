#!/usr/bin/env python3
# 1_extract_embeddings_hog.py
# Fast fallback to extract features with HOG (no TensorFlow needed).

import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from skimage.io import imread
from skimage.transform import resize
from skimage.color import rgb2gray
from skimage.feature import hog

FILTERED_DIR = "Akatsuki_filtered"   # change if needed
OUT_DIR = os.path.join(FILTERED_DIR, "embeddings_hog")
IMG_SIZE = (224, 224)

os.makedirs(OUT_DIR, exist_ok=True)

def load_img(path, target=IMG_SIZE):
    img = imread(path)
    if img.ndim == 2:
        img = np.stack([img]*3, axis=-1)
    img = resize(img, (target[0], target[1], 3), anti_aliasing=True)
    return img

files = sorted([os.path.join(FILTERED_DIR, f) for f in os.listdir(FILTERED_DIR) if f.lower().endswith(".png")])
print("Found", len(files), "files in", FILTERED_DIR)
if len(files) == 0:
    raise SystemExit("No PNG files found in FILTERED_DIR")

feats = []
names = []
for p in tqdm(files, desc="HOG features"):
    try:
        img = load_img(p)
        gray = rgb2gray(img)
        h = hog(gray, pixels_per_cell=(16,16), cells_per_block=(2,2), orientations=9, feature_vector=True)
        feats.append(h.astype(np.float32))
        names.append(os.path.basename(p))
    except Exception as e:
        print("ERR", p, e)

feats = np.vstack(feats)
print("Feats shape:", feats.shape)
np.save(os.path.join(OUT_DIR, "embeddings_hog.npy"), feats)
pd.DataFrame({"file": names}).to_csv(os.path.join(OUT_DIR, "files.csv"), index=False)
print("Saved HOG embeddings to", OUT_DIR)
