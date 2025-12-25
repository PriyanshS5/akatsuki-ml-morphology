#!/usr/bin/env python3
"""
cluster_combined_figure.py
Produces a multi-panel publication figure combining:
 - UMAP scatter (colored by cluster)
 - daily timeline of cluster counts
 - medoid images per cluster (from embeddings)
 - average images per cluster
 - 3x3 sample grid per cluster (if exists)

Requires:
 - Akatsuki_filtered/clusters_mobilenet.csv
 - Akatsuki_filtered/embeddings_mobilenet/embeddings_mobilenet.npy (for medoid)
 - Akatsuki_filtered/embeddings_mobilenet/files.txt
 - Akatsuki_filtered/figures_mobilenet/* (averages, samples, medoids if present)
Outputs:
 - Akatsuki_filtered/figures_mobilenet/combined_figure.png
"""

import os, sys
import numpy as np, pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import datetime

# ---------- CONFIG ----------
BASE = "Akatsuki_filtered"
CSV = os.path.join(BASE, "clusters_mobilenet.csv")
EMB_NPY = os.path.join(BASE, "embeddings_mobilenet", "embeddings_mobilenet.npy")
EMB_FILES = os.path.join(BASE, "embeddings_mobilenet", "files.txt")
FIG_OUTDIR = os.path.join(BASE, "figures_mobilenet")
OUT_FILE = os.path.join(FIG_OUTDIR, "combined_figure.png")
UMAP_IMG = os.path.join(BASE, "umap_mobilenet.png")  # optional precomputed
# sizes
MEDOID_SIZE = (224,224)
SAMPLE_THUMB = (100,100)
SAMPLE_GRID = (3,3)
# ----------------------------

os.makedirs(FIG_OUTDIR, exist_ok=True)

# Load clusters
if not os.path.exists(CSV):
    print("ERROR: clusters CSV not found:", CSV); sys.exit(1)
df = pd.read_csv(CSV)

# Normalize column names (accept common variants)
if "label" in df.columns and "cluster" not in df.columns:
    df = df.rename(columns={"label":"cluster", "umap0":"umap_x", "umap1":"umap_y"})

clusters = sorted(df['cluster'].unique())
n_clusters = len(clusters)
print("Found clusters:", clusters)

# Load embeddings/files mapping if available (for medoid)
emb = None; emb_files = None
if os.path.exists(EMB_NPY) and os.path.exists(EMB_FILES):
    emb = np.load(EMB_NPY)
    with open(EMB_FILES) as fh:
        emb_files = [ln.strip() for ln in fh if ln.strip()]
    emb_index = {f:i for i,f in enumerate(emb_files)}
    print("Loaded embeddings:", emb.shape)
else:
    print("Embeddings or filelist missing -- medoids will be skipped.")

# UMAP coords: prefer columns in CSV, else try to compute (not computing here)
if ("umap_x" in df.columns) and ("umap_y" in df.columns):
    umap_x = df['umap_x'].values
    umap_y = df['umap_y'].values
else:
    # fallback: look for umap0/umap1
    if "umap0" in df.columns and "umap1" in df.columns:
        umap_x = df['umap0'].values
        umap_y = df['umap1'].values
    else:
        umap_x = None

# Prepare timeline data (parse dates from filenames)
def parse_date(fname):
    try:
        parts = fname.split('_')
        return pd.to_datetime(parts[1], format="%Y%m%d")
    except:
        return pd.NaT
df['date'] = df['file'].apply(parse_date)
time_df = df.dropna(subset=['date'])
daily = time_df.groupby([time_df['date'].dt.date,'cluster']).size().unstack(fill_value=0)

# Start figure: layout via GridSpec
plt.rcParams.update({'font.size': 10})
fig = plt.figure(figsize=(14, 10))
gs = gridspec.GridSpec(4, max(4, n_clusters), height_ratios=[1.0, 0.05, 0.9, 0.9], hspace=0.6, wspace=0.4)

# Panel 1: UMAP scatter (left area spanning first 2 rows)
ax_umap = fig.add_subplot(gs[0, 0:2])
if umap_x is not None:
    sc = ax_umap.scatter(umap_x, umap_y, c=df['cluster'], cmap='tab10', s=18)
    ax_umap.set_title("UMAP projection (deep features)")
    ax_umap.set_xlabel("UMAP 0"); ax_umap.set_ylabel("UMAP 1")
    # legend
    handles = []
    for c in clusters:
        handles.append(plt.Line2D([0],[0], marker='o', color='w', markerfacecolor=plt.cm.tab10(clusters.index(c)%10), markersize=6, label=str(c)))
    ax_umap.legend(handles=handles, title="cluster", bbox_to_anchor=(1.05,1), loc='upper left')
else:
    ax_umap.text(0.5,0.5,"UMAP coords not found", ha='center', va='center'); ax_umap.axis('off')

# Panel 2: timeline (right of UMAP)
ax_time = fig.add_subplot(gs[0, 2:4])
if not daily.empty:
    daily.plot(ax=ax_time, legend=True)
    ax_time.set_title("Daily cluster counts")
    ax_time.set_xlabel("Date"); ax_time.set_ylabel("Images")
else:
    ax_time.text(0.5,0.5,"No timeline data", ha='center', va='center'); ax_time.axis('off')

# Now medoids row (row index 2)
for i,c in enumerate(clusters):
    col = i
    ax_med = fig.add_subplot(gs[2, col])
    # medoid image
    med_path = None
    if emb is not None:
        # compute medoid for cluster
        files_in = df[df['cluster']==c]['file'].tolist()
        idxs = [emb_index[f] for f in files_in if f in emb_index]
        if len(idxs)>0:
            centroid = emb[idxs].mean(axis=0)
            dists = np.linalg.norm(emb[idxs]-centroid, axis=1)
            med_idx = idxs[int(np.argmin(dists))]
            med_file = emb_files[med_idx]
            med_path = os.path.join(BASE, med_file)
    # fallback: check saved medoid image
    saved_med = os.path.join(FIG_OUTDIR, f"cluster_{c}_medoid.png")
    if med_path and os.path.exists(med_path):
        img = Image.open(med_path).convert("RGB").resize(MEDOID_SIZE)
        ax_med.imshow(img); ax_med.axis('off')
    elif os.path.exists(saved_med):
        img = Image.open(saved_med).convert("RGB").resize(MEDOID_SIZE)
        ax_med.imshow(img); ax_med.axis('off')
    else:
        ax_med.text(0.5,0.5,f"No medoid for {c}", ha='center', va='center'); ax_med.axis('off')
    ax_med.set_title(f"Cluster {c} medoid")

# Now averages row (row index 3)
for i,c in enumerate(clusters):
    col = i
    ax_avg = fig.add_subplot(gs[3, col])
    avg_path = os.path.join(FIG_OUTDIR, "averages", f"cluster_{c}_average.png")
    if os.path.exists(avg_path):
        img = Image.open(avg_path).convert("L").resize(MEDOID_SIZE)
        ax_avg.imshow(img, cmap='gray'); ax_avg.axis('off')
    else:
        ax_avg.text(0.5,0.5,f"No avg for {c}", ha='center', va='center'); ax_avg.axis('off')
    ax_avg.set_title(f"Cluster {c} average")

# Add small sample grids as inset under each medoid (if sample grids exist)
for i,c in enumerate(clusters):
    sample_png = os.path.join(FIG_OUTDIR, f"cluster_{c}_samples.png")
    if os.path.exists(sample_png):
        # place inset below medoid by creating a small axes
        ax_ins = fig.add_axes([0.05 + i*(0.9/max(4,n_clusters)), 0.08, 0.18, 0.12])  # approximate placement
        img = Image.open(sample_png).resize((int(0.18*fig.dpi*6), int(0.12*fig.dpi*6)))
        ax_ins.imshow(img); ax_ins.axis('off')

# Final layout tweaks and save
plt.suptitle("Akatsuki UVI — Deep-feature Clustering: UMAP, Timeline, Medoids & Averages", fontsize=14)
plt.savefig(OUT_FILE, dpi=300, bbox_inches='tight')
print("Saved combined figure to", OUT_FILE)
plt.close()
