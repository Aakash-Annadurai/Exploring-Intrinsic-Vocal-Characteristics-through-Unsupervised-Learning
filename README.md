# Exploring Intrinsic Vocal Characteristics through Unsupervised Learning

> **Live Demo:** [https://voice-cluster-explorer.onrender.com](https://voice-cluster-explorer.onrender.com)
> *(First load may take ~30 seconds — free tier wakes from sleep)*

An interactive **3D visualization** of voice embedding clusters discovered through unsupervised machine learning. This project explores how different speech feature extractors — WavLM, OpenSMILE, and Wav2Vec2 — partition spontaneous speech samples into natural acoustic groups using UMAP dimensionality reduction and HDBSCAN clustering.

![Voice Cluster Explorer Screenshot](https://img.shields.io/badge/status-live-brightgreen?style=flat-square) ![Python](https://img.shields.io/badge/python-3.11-blue?style=flat-square) ![Flask](https://img.shields.io/badge/flask-3.0-lightgrey?style=flat-square)

---

## 🎯 Project Overview

This research investigates whether unsupervised clustering of voice embeddings can reveal intrinsic vocal characteristics — without using any speaker labels. Three distinct feature extraction paradigms are compared:

| Model | Type | Embedding Dim | Clustering Approach |
|---|---|---|---|
| **WavLM** | Transformer (microsoft/wavlm-base-plus) | 768-d | UMAP (cosine, 5D) → HDBSCAN |
| **OpenSMILE** | Hand-crafted (eGeMAPSv02) | 88-d | UMAP (euclidean, 2D) → HDBSCAN |
| **Wav2Vec2** | Transformer (facebook/wav2vec2-base-960h) | 768-d | UMAP (euclidean, 2D) → HDBSCAN |

### Key Results

| Model | Silhouette ↑ | Davies-Bouldin ↓ | Clusters Found |
|---|---|---|---|
| **WavLM** | **0.627** | **0.358** | 7 |
| Wav2Vec2 | 0.539 | 0.529 | 4 |
| OpenSMILE | 0.508 | 0.558 | 5 |

WavLM achieves the best clustering quality, suggesting that self-supervised transformer representations capture richer intrinsic vocal characteristics than hand-crafted acoustic features.

---

## 🚀 Live App Features

- **Interactive 3D Scatter Plot** — Explore clusters by rotating, zooming, and panning the UMAP projection
- **Model Comparison** — Switch between WavLM, OpenSMILE, and Wav2Vec2 with a single click
- **Cluster Quality Metrics** — Silhouette score, Davies-Bouldin index, noise ratio, and cluster count
- **Point Inspection** — Click any point to see its filename, cluster assignment, and 3D coordinates
- **Audio Playback** *(local only)* — Stream the original audio sample for any point when running locally
- **Dark / Light Theme** — Persistent theme preference with smooth transitions

---

## 🛠️ Running Locally

### Prerequisites

```bash
pip install -r requirements.txt
```

### Option A: With Full Audio Dataset (recommended)

1. Download the Spontaneous Speech Corpus (English) and place MP3 files in `Dataset/audios/`
2. The TSV metadata files (`ss-corpus-en.tsv`, `ss-reported-audios-en.tsv`) should be in `Dataset/`
3. Run the server:

```bash
python server.py
```

4. Open [http://localhost:5000](http://localhost:5000)

Audio playback will be enabled — click any point in the visualization to hear the sample.

### Option B: Visualization Only (no audio needed)

The pre-built cache files are included in this repo. Simply run:

```bash
python server.py
```

The 3D visualization and all metrics will work. Audio playback will show a "local only" note.

### Rebuilding the Cache (optional)

If you want to regenerate the `cache/*.json` files from the CSVs:

```bash
python preprocess.py
```

---

## 📁 Project Structure

```
Application/
├── server.py                    # Flask app — serves HTML and JSON cluster data
├── preprocess.py                # Reads cluster CSVs → generates cache/*.json
├── requirements.txt             # Python dependencies
├── Procfile                     # For Render/Heroku deployment
├── render.yaml                  # Render one-click deploy config
│
├── static/
│   ├── index.html               # App shell
│   ├── style.css                # Dark-mode design system
│   └── app.js                   # Plotly 3D visualization + interaction logic
│
├── cache/                       # Pre-built visualization JSON (committed)
│   ├── wavlm_viz.json
│   ├── opensmile_viz.json
│   └── wav2vec2_viz.json
│
├── cluster_map_WavLM3D.csv      # 3D UMAP coordinates + cluster labels (WavLM)
├── cluster_map_OpenSMILE3D.csv  # 3D UMAP coordinates + cluster labels (OpenSMILE)
├── cluster_map_Wav2Vec3D.csv    # 3D UMAP coordinates + cluster labels (Wav2Vec2)
│
└── Dataset/                     # NOT in repo — too large (132 MB)
    └── audios/                  # 1,368 MP3 files from Spontaneous Speech Corpus
```

---

## 🧠 ML Pipeline

```
Audio Files (MP3)
       │
       ▼
Feature Extraction
  ├── WavLM → 768-d embeddings per file
  ├── OpenSMILE (eGeMAPSv02) → 88-d embeddings
  └── Wav2Vec2 → 768-d embeddings
       │
       ▼
Dimensionality Reduction (UMAP)
  ├── WavLM: cosine metric, 5 components, n_neighbors=20
  ├── OpenSMILE: euclidean, 2 components, n_neighbors=10
  └── Wav2Vec2: euclidean, 2 components, n_neighbors=15
       │
       ▼
Clustering (HDBSCAN)
  → Cluster labels (-1 = noise)
       │
       ▼
3D Visualization (second UMAP pass → 3D coords)
  → cluster_map_*.csv (x, y, z, cluster, file)
       │
       ▼
Flask API → Plotly.js Interactive 3D Plot
```

---

## 📊 Dataset

**Spontaneous Speech Corpus (English)**  
Subset of the [Spontaneous Speech Corpus](https://github.com/ciemss/spontaneous-speech) — 1,368 audio samples of naturalistic English speech.

> ⚠️ The raw audio files are not included in this repository due to size (132 MB). Only the pre-computed cluster-map CSVs and visualization cache are committed.

---

## 🌐 Deployment

This app is deployed on **[Render](https://render.com)** (free tier).

### Deploy Your Own

1. Fork this repository
2. Go to [render.com](https://render.com) → **New Web Service** → Connect your fork
3. Set:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn server:app`
4. Deploy!

Or use the `render.yaml` for one-click deploy.

> **Note:** Audio playback is disabled in the deployed version since the audio dataset is not included. The full visualization with all metrics works completely.

---

## 📓 Research Notebooks

The Jupyter notebooks used to generate the embeddings and run experiments are available locally but excluded from this repo:

- `Process-WaveLM.ipynb` — WavLM feature extraction and clustering
- `Process-OpenSMILE.ipynb` — OpenSMILE eGeMAPS extraction and clustering  
- `Process-Wave2Rec.ipynb` — Wav2Vec2 extraction and clustering
- `WavLM Final Good Clustering.ipynb` — Final WavLM clustering analysis

---

## 📄 License

This project is for academic research purposes. Dataset usage is subject to the Spontaneous Speech Corpus license.

---

*Built as part of VIT University research on unsupervised vocal characteristic discovery.*
