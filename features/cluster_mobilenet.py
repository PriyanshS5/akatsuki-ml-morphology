import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import umap
import matplotlib.pyplot as plt

EMB_PATH = "Akatsuki_filtered/embeddings_mobilenet/embeddings_mobilenet.npy"
FILES_PATH = "Akatsuki_filtered/embeddings_mobilenet/files.txt"

X = np.load(EMB_PATH)
files = open(FILES_PATH).read().strip().split("\n")

print("Loaded:", X.shape)

# Dimensionality reduction (PCA → UMAP)
pca = PCA(n_components=50)
X_pca = pca.fit_transform(X)
print("PCA ->", X_pca.shape)

um = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
X_umap = um.fit_transform(X_pca)
print("UMAP ->", X_umap.shape)

# KMeans clustering
k = 4   # we can try different values later
kmeans = KMeans(n_clusters=k, random_state=42)
labels = kmeans.fit_predict(X_pca)

# Save cluster output
df = pd.DataFrame({
    "file": files,
    "cluster": labels,
    "umap_x": X_umap[:,0],
    "umap_y": X_umap[:,1]
})
df.to_csv("Akatsuki_filtered/clusters_mobilenet.csv", index=False)
print("Saved clusters to clusters_mobilenet.csv")

# Plot UMAP clusters
plt.figure(figsize=(7,6))
plt.scatter(X_umap[:,0], X_umap[:,1], c=labels, cmap="tab10", s=18)
plt.title("UMAP of Deep Features (MobileNetV2)")
plt.savefig("Akatsuki_filtered/umap_mobilenet.png", dpi=300)
plt.show()
