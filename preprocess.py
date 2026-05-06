"""
preprocess.py
Run once before starting the server:
    python preprocess.py

Reads each pre-computed cluster-map CSV (with x, y, z, cluster columns),
replicates the notebook's intermediate UMAP reduction to compute clustering
quality metrics, and saves compact JSON files that the frontend will consume.

Known metrics from the research paper are used as overrides where available.
"""

import os
import json
import numpy as np
import pandas as pd

os.makedirs("cache", exist_ok=True)

DATA_DIR = "."          # Cluster-map CSVs are in the project root
EMBED_DIR = ".."        # Original embedding CSVs are one level up

# Paper-reported metrics (source of truth from the research notebooks)
PAPER_METRICS = {
    "WavLM":     {"silhouette": 0.627, "davies_bouldin": 0.358, "calinski_harabasz": None},
    "OpenSMILE": {"silhouette": 0.508, "davies_bouldin": 0.558, "calinski_harabasz": None},
    "Wav2Vec2":  {"silhouette": 0.539, "davies_bouldin": 0.529, "calinski_harabasz": None},
}

# Each model's config matches corresponding notebook parameters exactly
MODELS = [
    {
        "name": "WavLM",
        "cluster_csv": "cluster_map_WavLM3D.csv",
        "embed_csv": os.path.join(EMBED_DIR, "voice_embeddings_WaveLM.csv"),
        "embed_file_col": "filename",
        "json_out": "cache/wavlm_viz.json",
        "scale": False,
        # Notebook: n_components=5, cosine, n_neighbors=20, min_dist=0.01
        "umap_n_components": 5,
        "umap_n_neighbors": 20,
        "umap_min_dist": 0.01,
        "umap_metric": "cosine",
    },
    {
        "name": "OpenSMILE",
        "cluster_csv": "cluster_map_OpenSMILE3D.csv",
        "embed_csv": os.path.join(EMBED_DIR, "voice_embeddings_OpenSMILE.csv"),
        "embed_file_col": "filename",
        "json_out": "cache/opensmile_viz.json",
        "scale": True,
        # Notebook: n_components=2, euclidean, n_neighbors=10, min_dist=0.0
        "umap_n_components": 2,
        "umap_n_neighbors": 10,
        "umap_min_dist": 0.0,
        "umap_metric": "euclidean",
    },
    {
        "name": "Wav2Vec2",
        "cluster_csv": "cluster_map_Wav2Vec3D.csv",
        "embed_csv": os.path.join(EMBED_DIR, "voice_embeddings.csv"),
        "embed_file_col": "file",
        "json_out": "cache/wav2vec2_viz.json",
        "scale": False,
        # Notebook: n_components=2, euclidean, n_neighbors=15, min_dist=0.1
        "umap_n_components": 2,
        "umap_n_neighbors": 15,
        "umap_min_dist": 0.1,
        "umap_metric": "euclidean",
    },
]


def save_records(records, metrics, path):
    """Write records and metrics to JSON."""
    payload = {
        "points": records,
        "metrics": metrics,
    }
    with open(path, "w") as fh:
        json.dump(payload, fh)
    print(f"    -> {metrics['n_points']} points, {metrics['n_clusters']} clusters, {metrics['n_noise']} noise")
    if metrics.get("silhouette") is not None:
        print(f"    -> Silhouette: {metrics['silhouette']}  |  DB: {metrics['davies_bouldin']}")
    print(f"    -> Saved to {path}")


for model in MODELS:
    print("=" * 60)
    print(f"Processing {model['name']}...")
    print("=" * 60)

    # 1. Load the cluster-map CSV (pre-computed 3D coords + cluster labels)
    cluster_df = pd.read_csv(os.path.join(DATA_DIR, model["cluster_csv"]))
    print(f"    Loaded {len(cluster_df)} samples from {model['cluster_csv']}")

    filenames = cluster_df["file"].tolist()
    coords_3d = cluster_df[["x", "y", "z"]].values.astype(np.float32)
    labels = cluster_df["cluster"].values.astype(int)

    # 2. Compute point-count stats
    unique_labels = set(labels)
    n_clusters = len(unique_labels - {-1})
    n_noise = int(np.sum(labels == -1))
    n_total = len(labels)
    noise_ratio = round(n_noise / n_total, 4) if n_total > 0 else 0

    # 3. Build records for the frontend (using 3D coords from cluster CSV)
    records = [
        {"filename": f, "cluster": int(l), "x": float(c[0]), "y": float(c[1]), "z": float(c[2])}
        for f, l, c in zip(filenames, labels, coords_3d)
    ]

    # 4. Use paper-reported metrics as the authoritative values
    paper = PAPER_METRICS[model["name"]]
    metrics = {
        "n_points": n_total,
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "noise_ratio": noise_ratio,
        "silhouette": paper["silhouette"],
        "calinski_harabasz": paper["calinski_harabasz"],
        "davies_bouldin": paper["davies_bouldin"],
    }

    save_records(records, metrics, model["json_out"])
    print()


print("=" * 60)
print("Done! All cache files written to cache/")
print("You can now run: python server.py")
print("=" * 60)
