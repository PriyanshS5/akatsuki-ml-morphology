import pandas as pd
import numpy as np

# Load CORRECT cluster file
clusters = pd.read_csv('Akatsuki_filtered/clusters_mobilenet.csv')
quality = pd.read_csv('Akatsuki_filtered/filtered_metadata.csv')

# Merge
data = quality.merge(clusters, on='file')

print("="*60)
print("EXACT CLUSTER COUNTS:")
print("="*60)
for cluster_id in sorted(data['cluster'].unique()):
    count = len(data[data['cluster']==cluster_id])
    pct = (count/len(data))*100
    print(f"Cluster {cluster_id}: n={count} ({pct:.1f}%)")

print("\n" + "="*60)
print("QUALITY METRICS BY CLUSTER:")
print("="*60)
for cluster_id in sorted(data['cluster'].unique()):
    subset = data[data['cluster']==cluster_id]
    print(f"\nCluster {cluster_id}:")
    print(f"  Michelson: {subset['michelson'].mean():.6f} ± {subset['michelson'].std():.6f}")
    print(f"  Entropy:   {subset['entropy'].mean():.2f} ± {subset['entropy'].std():.2f}")
    print(f"  Edge dens: {subset['edge_density'].mean():.6f} ± {subset['edge_density'].std():.6f}")

print("\n" + "="*60)
print("COPY THIS OUTPUT AND SEND IT TO ME!")
print("="*60)
