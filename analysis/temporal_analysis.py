#!/usr/bin/env python3
"""
temporal_analysis.py

Performs temporal evolution analysis for cluster CSV (clusters_mobilenet.csv).

Outputs:
 - timeline plot + daily counts CSV
 - transition matrix (normalized) and heatmap
 - run-length / persistence statistics per cluster
 - Lomb-Scargle periodograms per-cluster (uneven sampling)
 - brief textual summary saved to temporal_summary.txt

Usage:
    python3 temporal_analysis.py
"""

import os, sys, math
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from scipy.signal import lombscargle
from itertools import product
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

# ---------- CONFIG ----------
CSV = "Akatsuki_filtered/clusters_mobilenet.csv"
OUTDIR = "Akatsuki_filtered/figures_mobilenet"
os.makedirs(OUTDIR, exist_ok=True)

# parameters
DAILY_RESAMPLE = "D"          # daily counts
MOVING_WINDOW_DAYS = 7        # moving average smoothing window (days)
MIN_OBS_FOR_PERIOD = 8        # min daily observations to attempt periodogram
# ----------------------------

def parse_datetime_from_fname(fname):
    # expects filenames like: uvi_YYYYMMDD_HHMMSS_... or similar
    parts = fname.split('_')
    if len(parts) >= 3:
        datepart = parts[1]
        timepart = parts[2]
        try:
            dt = pd.to_datetime(datepart + timepart, format="%Y%m%d%H%M%S")
            return dt
        except Exception:
            # try without time
            try:
                dt = pd.to_datetime(datepart, format="%Y%m%d")
                return dt
            except:
                return pd.NaT
    else:
        return pd.NaT

# Load CSV
if not os.path.exists(CSV):
    print("ERROR: clusters CSV not found:", CSV); sys.exit(1)

df = pd.read_csv(CSV)
# Normalize column names
if "label" in df.columns and "cluster" not in df.columns:
    df = df.rename(columns={"label":"cluster", "umap0":"umap_x", "umap1":"umap_y"})

# parse datetime for each file
df['datetime'] = df['file'].apply(parse_datetime_from_fname)
df = df.dropna(subset=['datetime']).sort_values('datetime').reset_index(drop=True)
if df.empty:
    print("No valid datetimes parsed. Check filename format."); sys.exit(1)

# convert cluster col to int (if not)
df['cluster'] = df['cluster'].astype(int)

clusters = sorted(df['cluster'].unique())
print("Clusters found:", clusters)
n = len(df)
print("Total valid timestamped images:", n)

# ---------- TIMELINE: daily counts and moving average ----------
df_idx = df.set_index('datetime')
daily = df_idx.groupby([pd.Grouper(freq=DAILY_RESAMPLE), 'cluster']).size().unstack(fill_value=0)
daily = daily.sort_index()

daily.to_csv(os.path.join(OUTDIR, "cluster_counts_per_day.csv"))
print("Saved daily counts -> cluster_counts_per_day.csv")

# plot daily counts stacked + moving average per cluster
plt.figure(figsize=(12,5))
daily.plot(ax=plt.gca(), legend=True, linewidth=1)
plt.title("Daily counts per cluster")
plt.xlabel("Date"); plt.ylabel("Count")
plt.tight_layout(); plt.savefig(os.path.join(OUTDIR,"cluster_timeline.png"), dpi=200); plt.clf()
print("Saved daily timeline -> cluster_timeline.png")

# moving average (centered)
daily_ma = daily.rolling(window=MOVING_WINDOW_DAYS, min_periods=1, center=True).mean()
plt.figure(figsize=(12,5))
daily_ma.plot(ax=plt.gca(), linewidth=2)
plt.title(f"{MOVING_WINDOW_DAYS}-day moving average of cluster counts")
plt.xlabel("Date"); plt.ylabel("Smoothed counts")
plt.tight_layout(); plt.savefig(os.path.join(OUTDIR,"cluster_timeline_smoothed.png"), dpi=200); plt.clf()
print("Saved smoothed timeline -> cluster_timeline_smoothed.png")

# ---------- TRANSITION MATRIX ----------
# We construct a transition matrix by ordering ALL images by datetime and taking transitions between consecutive images.
ordered = df.sort_values('datetime')
labels = ordered['cluster'].tolist()
# compute transitions
unique_clusters = sorted(list(set(labels)))
idx_map = {c:i for i,c in enumerate(unique_clusters)}
K = len(unique_clusters)
trans = np.zeros((K,K), dtype=float)
for a,b in zip(labels[:-1], labels[1:]):
    trans[idx_map[a], idx_map[b]] += 1

# normalize rows to probabilities (handle zero rows)
trans_norm = np.zeros_like(trans)
for i in range(K):
    s = trans[i].sum()
    if s>0:
        trans_norm[i,:] = trans[i,:] / s

# save matrix
trans_df = pd.DataFrame(trans_norm, index=unique_clusters, columns=unique_clusters)
trans_df.to_csv(os.path.join(OUTDIR,"transition_matrix.csv"))
print("Saved transition matrix -> transition_matrix.csv")

# heatmap
plt.figure(figsize=(6,5))
sns.heatmap(trans_df, annot=True, fmt=".2f", cmap="viridis")
plt.title("Transition probability (rows -> columns)")
plt.xlabel("To cluster"); plt.ylabel("From cluster")
plt.tight_layout(); plt.savefig(os.path.join(OUTDIR,"transition_matrix.png"), dpi=200); plt.clf()
print("Saved transition heatmap -> transition_matrix.png")

# ---------- RUN-LENGTH / PERSISTENCE ANALYSIS ----------
# compute runs of consecutive same-cluster in time-ordered images
runs = []
current_label = labels[0]
start_dt = ordered['datetime'].iloc[0]
start_idx = 0
for i in range(1,len(labels)):
    if labels[i] != current_label:
        end_dt = ordered['datetime'].iloc[i-1]
        runs.append({"cluster": current_label, "start": start_dt, "end": end_dt, "length_images": i - start_idx,
                     "duration_hours": (end_dt - start_dt).total_seconds()/3600.0})
        # reset
        current_label = labels[i]
        start_dt = ordered['datetime'].iloc[i]
        start_idx = i
# final run
end_dt = ordered['datetime'].iloc[-1]
runs.append({"cluster": current_label, "start": start_dt, "end": end_dt, "length_images": len(labels)-start_idx,
             "duration_hours": (end_dt - start_dt).total_seconds()/3600.0})

runs_df = pd.DataFrame(runs)
runs_df.to_csv(os.path.join(OUTDIR,"run_lengths_raw.csv"), index=False)
# summary stats per cluster
summary = runs_df.groupby('cluster')['duration_hours'].agg(['count','mean','median','std','min','max']).reset_index()
summary.to_csv(os.path.join(OUTDIR,"run_length_stats.csv"), index=False)
print("Saved run length stats -> run_length_stats.csv")

# plot histogram of run durations per cluster
for c in unique_clusters:
    subset = runs_df[runs_df['cluster']==c]
    if subset.empty: continue
    plt.figure(figsize=(5,3))
    plt.hist(subset['duration_hours'], bins=20)
    plt.title(f"Run duration (hours) cluster {c} n={len(subset)}")
    plt.xlabel("duration (hours)"); plt.ylabel("count")
    plt.tight_layout(); plt.savefig(os.path.join(OUTDIR,f"run_duration_hist_cluster_{c}.png"), dpi=200); plt.clf()

# ---------- PERSISTENCE METRICS ----------
# Fraction of consecutive pairs that stay the same (autocorrelation at lag 1)
total_pairs = len(labels)-1
same_pairs = sum(1 for a,b in zip(labels[:-1], labels[1:]) if a==b)
persistence_fraction = same_pairs/total_pairs if total_pairs>0 else 0.0

# expected persistence under random shuffle (approx)
import random
iters = 2000
sim_pers = []
for _ in range(iters):
    shuffled = labels.copy()
    random.shuffle(shuffled)
    sp = sum(1 for a,b in zip(shuffled[:-1], shuffled[1:]) if a==b) / (len(shuffled)-1)
    sim_pers.append(sp)
sim_mean = np.mean(sim_pers)
sim_std = np.std(sim_pers)
z_score = (persistence_fraction - sim_mean) / (sim_std + 1e-12)

with open(os.path.join(OUTDIR,"temporal_summary.txt"), "w") as fh:
    fh.write(f"Total images: {n}\n")
    fh.write(f"Clusters: {unique_clusters}\n")
    fh.write(f"Persistence fraction (same in consecutive images): {persistence_fraction:.4f}\n")
    fh.write(f"Mean persistence (shuffled): {sim_mean:.4f} (std {sim_std:.4f}), z={z_score:.2f}\n")
print("Saved temporal summary -> temporal_summary.txt")

# ---------- LOMB-SCARGLE PERIODOGRAM per-cluster ----------
# For each cluster we create a time series of counts per day and run a Lomb-Scargle on the series
import numpy as np
for c in unique_clusters:
    counts = daily.get(c)
    if counts is None:
        continue
    # prepare time in days as float
    dates = np.array([pd.to_datetime(d).toordinal() for d in counts.index.astype(str)], dtype=float)
    y = counts.values.astype(float)
    if y.sum()<MIN_OBS_FOR_PERIOD:
        continue
    # remove mean
    y_detr = y - np.mean(y)
    # create frequency grid for Lomb-Scargle
    # frequencies in cycles per day: from 1/120 to 1/1 (periods 120..1 days)
    freqs = np.linspace(1/120.0, 1.0, 1000)
    angular_freqs = 2 * np.pi * freqs
    # for lombscargle, times must be in float (days); convert ordinal to days relative
    t = dates - dates.min()
    # scipy.signal.lombscargle expects t,x with angular frequencies
    pgram = lombscargle(t, y_detr, angular_freqs)
    # convert to power
    power = np.sqrt(4*(pgram/len(t)))
    # plot
    plt.figure(figsize=(6,3))
    plt.plot(1/freqs, power)   # period (days) vs power
    plt.xlim(1, 120)
    plt.xlabel("Period (days)")
    plt.ylabel("Lomb-Scargle power")
    plt.title(f"Lomb-Scargle periodogram cluster {c}")
    plt.tight_layout()
    outp = os.path.join(OUTDIR, f"lombscargle_cluster_{c}.png")
    plt.savefig(outp, dpi=200); plt.clf()
    print("Saved", outp)

# ---------- Transition significance test (compare to shuffled labels) ----------
# compute sum of diagonal (self-transitions) as measure of persistence
diag = np.trace(trans)
# shuffle label order many times and compute expected diag
iters = 1000
diag_sim = []
for _ in range(iters):
    shuffled = labels.copy()
    random.shuffle(shuffled)
    sim = 0
    for a,b in zip(shuffled[:-1], shuffled[1:]):
        if a==b: sim += 1
    diag_sim.append(sim/(len(shuffled)-1))
diag_sim = np.array(diag_sim)
obs_diag_frac = same_pairs/total_pairs if total_pairs>0 else 0.0
p_value = (diag_sim >= obs_diag_frac).mean()

with open(os.path.join(OUTDIR,"transition_significance.txt"), "w") as fh:
    fh.write(f"Observed persistence fraction: {obs_diag_frac:.4f}\n")
    fh.write(f"Shuffle mean: {diag_sim.mean():.4f}, std: {diag_sim.std():.4f}\n")
    fh.write(f"P-value (proportion of shuffled >= observed): {p_value:.4f}\n")
print("Saved transition significance -> transition_significance.txt")

print("\n=== SUMMARY (console) ===")
print(f"Total images: {n}")
print(f"Clusters: {unique_clusters}")
print(f"Persistence fraction (consecutive same): {persistence_fraction:.4f}")
print(f"Persistence z-score vs shuffle: {z_score:.2f}")
print("Transition matrix saved and run-length / periodogram outputs saved to folder:", OUTDIR)
