#!/usr/bin/env python3
# 3_make_folders.py
import os, shutil
import pandas as pd

CLUSTERS_CSV = "Akatsuki_filtered/clusters_hog.csv"
SRC_DIR = "Akatsuki_filtered"   # source pngs are here
OUT_DIR = os.path.join(SRC_DIR, "by_cluster")

df = pd.read_csv(CLUSTERS_CSV)
os.makedirs(OUT_DIR, exist_ok=True)

for _, r in df.iterrows():
    label = int(r["label"])
    fname = r["file"]
    src = os.path.join(SRC_DIR, fname)
    dest_dir = os.path.join(OUT_DIR, f"label_{label}")
    os.makedirs(dest_dir, exist_ok=True)
    dst = os.path.join(dest_dir, fname)
    try:
        shutil.copy2(src, dst)
    except Exception as e:
        print("copy failed:", src, e)

print("Copied images into", OUT_DIR)
