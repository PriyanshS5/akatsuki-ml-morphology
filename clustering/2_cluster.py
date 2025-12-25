# 2_cluster.py
emb = np.load(os.path.join(EMB_DIR, "embeddings.npy"))
files_df = pd.read_csv(os.path.join(EMB_DIR, "files.csv"))

# UMAP reduce to 2D for visualization and 20D for clustering stability
umap_2 = umap.UMAP(n_components=2, random_state=42, min_dist=0.1)
proj2 = umap_2.fit_transform(emb)
print("UMAP 2D shape:", proj2.shape)

umap_10 = umap.UMAP(n_components=10, random_state=42, min_dist=0.1)
proj10 = umap_10.fit_transform(emb)
print("UMAP 10D shape:", proj10.shape)

# HDBSCAN clustering on 10D embeddings
clusterer = hdbscan.HDBSCAN(min_cluster_size=8, metric='euclidean', cluster_selection_method='eom')
labels = clusterer.fit_predict(proj10)   # -1 = noise
print("Unique labels:", np.unique(labels), "counts:", np.bincount(labels + 1))  # shift for bincount

# attach labels
files_df['label'] = labels
files_df['umap_x'] = proj2[:,0]
files_df['umap_y'] = proj2[:,1]
files_df.to_csv(os.path.join(EMB_DIR, "files_with_labels.csv"), index=False)

# Visualize UMAP 2D with labels
plt.figure(figsize=(8,6))
palette = sns.color_palette("tab10", n_colors=len(np.unique(labels)))
sns.scatterplot(x=proj2[:,0], y=proj2[:,1], hue=labels, palette=palette, legend='full', s=30)
plt.title("UMAP projection colored by HDBSCAN label (-1 = noise)")
plt.legend(title="label", bbox_to_anchor=(1.05,1), loc='upper left')
plt.tight_layout()
plt.show()

