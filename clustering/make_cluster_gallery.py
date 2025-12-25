import os
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

CSV = "Akatsuki_filtered/clusters_mobilenet.csv"
IMG_DIR = "Akatsuki_filtered"
df = pd.read_csv(CSV)

clusters = sorted(df.cluster.unique())

for c in clusters:
    subset = df[df.cluster == c].head(10)
    imgs = [Image.open(os.path.join(IMG_DIR, f)) for f in subset.file]

    fig, axes = plt.subplots(2,5, figsize=(12,5))
    fig.suptitle(f"Cluster {c} Samples", fontsize=16)

    for ax, im in zip(axes.ravel(), imgs):
        ax.imshow(im, cmap='gray')
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(f"Akatsuki_filtered/cluster_{c}_samples.png", dpi=300)
    plt.close()
