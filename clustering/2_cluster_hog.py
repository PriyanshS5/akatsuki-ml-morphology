#!/usr/bin/env python3
# 2_cluster_hog.py
import os, sys
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import umap
import hdbscan
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

EMB_DIR = "Akatsuki_filtered/embeddings_hog"
EMB_FILE = os.path.join(EMB_DIR, "embeddings_hog.npy")
FILES_CSV = os.path.join(EMB_DIR, "files.csv")
OUT_CSV = os.path.join("Akatsuki_filtered", "clusters_hog.csv")
UMAP_N_COMPONENTS = 2
PCA_N = 100   # reduce high-dim prior to UMAP

if not os.path.exists(EMB_FILE):
    print("Embeddings not found:", EMB_FILE); sys.exit(1)
X = np.load(EMB_FILE)
files = pd.read_csv(FILES_CSV)["file"].tolist()
print("Loaded embeddings:", X.shape, "files:", len(files))

# standardize
scaler = StandardScaler()
Xs = scaler.fit_transform(X)

# PCA
pca = PCA(n_components=min(PCA_N, Xs.shape[1]), random_state=0)
Xp = pca.fit_transform(Xs)
print("PCA ->", Xp.shape)

# UMAP to 2D for visualization
um = umap.UMAP(n_components=UMAP_N_COMPONENTS, random_state=42)
X_umap = um.fit_transform(Xp)
print("UMAP ->", X_umap.shape)

# HDBSCAN clustering
clusterer = hdbscan.HDBSCAN(min_cluster_size=8, min_samples=5, cluster_selection_epsilon=0.0)
labels = clusterer.fit_predict(Xp)
print("Clusters found (unique):", np.unique(labels))

# Save CSV with metadata
df = pd.DataFrame({
    "file": files,
    "label": labels,
    "umap0": X_umap[:,0],
    "umap1": X_umap[:,1]
})
df.to_csv(OUT_CSV, index=False)
print("Saved clusters to", OUT_CSV)
