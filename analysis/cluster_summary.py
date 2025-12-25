# cluster_summary.py (updated)
import pandas as pd
import os

CSV = "Akatsuki_filtered/clusters_hog.csv"   # change if needed

df = pd.read_csv(CSV)

# If CSV uses 'label' and 'umap0/umap1' use them; otherwise assume 'cluster' exists
if "label" in df.columns:
    df = df.rename(columns={"label":"cluster", "umap0":"umap_x", "umap1":"umap_y"})

print("Total files:", len(df))
print("Clusters and counts:")
print(df["cluster"].value_counts())

# show cluster -> example images (first 3 per cluster)
outdir = "Akatsuki_filtered/cluster_examples"
os.makedirs(outdir, exist_ok=True)
for c, group in df.groupby("cluster"):
    print(f"\nCluster {c} (n={len(group)}):")
    for f in group["file"].head(3).tolist():
        print("  ", f)
    # optionally create small text list per cluster
    group["file"].to_csv(os.path.join(outdir, f"cluster_{c}_files.txt"), index=False, header=False)

print(f"\nWrote per-cluster filelists to {outdir}")
