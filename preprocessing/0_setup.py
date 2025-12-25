# 0_setup.py
import os
import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import pandas as pd
from tqdm import tqdm


# ML imports
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras import layers, models, optimizers
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import umap
import hdbscan

# Paths (change if different)
FILTERED_DIR = "Akatsuki_filtered"    # contains filtered PNGs
LABELS_CSV = os.path.join(FILTERED_DIR, "filtered_metadata.csv")
EMB_DIR = os.path.join(FILTERED_DIR, "embeddings")
os.makedirs(EMB_DIR, exist_ok=True)

print("TensorFlow version:", tf.__version__)
