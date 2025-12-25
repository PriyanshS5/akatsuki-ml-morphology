#!/usr/bin/env python3
"""
Robust filtering script for Akatsuki PNGs.
Writes Akatsuki_filtered/ and filtered_metadata.csv (plus phash_map.json).
"""

import os, glob, shutil, json, argparse
import numpy as np
from PIL import Image
import cv2
from tqdm import tqdm
import imagehash
import pandas as pd

def shannon_entropy(img):
    histogram, _ = np.histogram(img, bins=256, range=(0, 255), density=True)
    histogram = histogram[histogram > 0]
    return -np.sum(histogram * np.log2(histogram))

def compute_metrics(img_arr):
    mn, mx = int(img_arr.min()), int(img_arr.max())
    michelson = (mx - mn) / (mx + mn + 1e-9)
    entropy = shannon_entropy(img_arr)
    edges = cv2.Canny(img_arr, 50, 150)
    edge_density = edges.sum() / (255.0 * edges.size)
    return michelson, entropy, edge_density

def phash_of_image(pil_img):
    return imagehash.phash(pil_img)

def run_filter(in_dir="Akatsuki_png", out_dir="Akatsuki_filtered",
               contrast_min=0.12, entropy_min=4.0, edge_min=0.002,
               max_similarity=8, max_keep=None):
    os.makedirs(out_dir, exist_ok=True)
    csv_out = os.path.join(out_dir, "filtered_metadata.csv")
    phash_json = os.path.join(out_dir, "phash_map.json")

    files = sorted(glob.glob(os.path.join(in_dir, "*.png")))
    print("Found", len(files), "PNG files in", in_dir)

    rows = []
    for f in tqdm(files, desc="Computing metrics"):
        try:
            pil = Image.open(f).convert("L")
            arr = np.array(pil)
            mic, ent, ed = compute_metrics(arr)
            rows.append({
                "file": os.path.basename(f),
                "path": f,
                "michelson": float(mic),
                "entropy": float(ent),
                "edge_density": float(ed)
            })
        except Exception as e:
            print("Error reading", f, ":", e)

    df = pd.DataFrame(rows)
    print("Metrics computed for", len(df), "images")

    if df.empty:
        print("No images to process. Exiting.")
        return

    mask = (df["michelson"] >= contrast_min) & (df["entropy"] >= entropy_min) & (df["edge_density"] >= edge_min)
    df_filtered = df[mask].copy()
    print(f"After threshold filtering: kept {len(df_filtered)} images (of {len(df)})")

    if df_filtered.empty:
        print("No images passed threshold filtering. Exiting.")
        return

    # compute phash with safe try/except; store string repr
    phash_map = {}
    good_rows = []
    for _, row in tqdm(df_filtered.iterrows(), total=len(df_filtered), desc="Computing pHashes"):
        try:
            pil = Image.open(row["path"]).convert("L").resize((64,64), Image.LANCZOS)
            h = phash_of_image(pil)
            row["phash"] = str(h)     # string format
            row["phash_obj"] = h      # keep object for comparisons
            good_rows.append(row)
            phash_map[row["file"]] = str(h)
        except Exception as e:
            print("pHash error for", row["file"], ":", e)

    if not good_rows:
        print("No images with valid pHash. Exiting.")
        return

    # make DataFrame
    df_good = pd.DataFrame(good_rows).reset_index(drop=True)

    # score and sort
    df_good["score"] = df_good["michelson"]*1.0 + df_good["entropy"]*0.15 + df_good["edge_density"]*1.0
    df_good = df_good.sort_values("score", ascending=False).reset_index(drop=True)

    # dedupe using hamming distance on phash objects
    kept = []
    kept_hashes = []
    for i, row in tqdm(df_good.iterrows(), total=len(df_good), desc="De-duplicating"):
        h = row["phash_obj"]
        is_dup = False
        for kh in kept_hashes:
            try:
                if (h - kh) <= max_similarity:
                    is_dup = True
                    break
            except Exception:
                # in case comparison fails, fallback to string compare
                if str(h) == str(kh):
                    is_dup = True
                    break
        if not is_dup:
            kept.append(row)
            kept_hashes.append(h)

    df_kept = pd.DataFrame(kept).reset_index(drop=True)
    print(f"After de-duplication: {len(df_kept)} images remain")

    if max_keep is not None and len(df_kept) > max_keep:
        df_kept = df_kept.head(max_keep)

    # Copy and save metadata (store phash string)
    out_rows = []
    for _, r in df_kept.iterrows():
        src = r["path"]
        dst = os.path.join(out_dir, r["file"])
        try:
            shutil.copy2(src, dst)
        except Exception as e:
            print("Copy error for", src, "->", dst, ":", e)
        out_rows.append({
            "file": r["file"],
            "michelson": r["michelson"],
            "entropy": r["entropy"],
            "edge_density": r["edge_density"],
            "score": r["score"],
            "phash": r.get("phash", "")
        })

    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(csv_out, index=False)
    with open(phash_json, "w") as fh:
        json.dump(phash_map, fh, indent=2)

    print(f"Saved {len(out_df)} filtered images to {out_dir}")
    print("Metadata written to", csv_out)
    print("Phash map written to", phash_json)
    print("SUMMARY:")
    print("Input images:", len(files))
    print("After thresholds:", len(df_filtered))
    print("After de-duplication:", len(df_kept))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_dir", default="Akatsuki_png")
    parser.add_argument("--out_dir", default="Akatsuki_filtered")
    parser.add_argument("--contrast_min", type=float, default=0.12)
    parser.add_argument("--entropy_min", type=float, default=4.0)
    parser.add_argument("--edge_min", type=float, default=0.002)
    parser.add_argument("--max_similarity", type=int, default=8)
    parser.add_argument("--max_keep", type=int, default=None)
    args = parser.parse_args()
    run_filter(in_dir=args.in_dir, out_dir=args.out_dir,
               contrast_min=args.contrast_min, entropy_min=args.entropy_min,
               edge_min=args.edge_min, max_similarity=args.max_similarity,
               max_keep=args.max_keep)
