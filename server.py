"""
server.py
Start locally with:
    python server.py
Then open http://localhost:5000

In production (Render / Railway):
    gunicorn server:app
"""

import json
import os
from flask import Flask, send_file, jsonify, send_from_directory, abort

app = Flask(__name__, static_folder="static")

CACHE_DIR = "cache"
AUDIO_DIR = os.path.join("Dataset", "audios")  # Audio files live in Dataset/audios/
AUDIO_AVAILABLE = os.path.isdir(AUDIO_DIR)

MODEL_FILES = {
    "wavlm":     "wavlm_viz.json",
    "opensmile": "opensmile_viz.json",
    "wav2vec2":  "wav2vec2_viz.json",
}


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/clusters/<model>")
def get_clusters(model):
    """Return pre-computed 3D UMAP coordinates and cluster labels for a model."""
    if model not in MODEL_FILES:
        abort(404, description=f"Unknown model: {model}")
    path = os.path.join(CACHE_DIR, MODEL_FILES[model])
    if not os.path.exists(path):
        abort(503, description="Cache not built. Run preprocess.py first.")
    with open(path) as fh:
        data = json.load(fh)
    return jsonify(data)


@app.route("/api/audio-available")
def audio_available():
    """Let the frontend know whether audio files are present."""
    return jsonify({"available": AUDIO_AVAILABLE})


@app.route("/audio/<path:filename>")
def serve_audio(filename):
    """Stream an audio file from the audio directory."""
    if not AUDIO_AVAILABLE:
        abort(404, description="Audio files are not available in this deployment.")
    safe_path = os.path.join(AUDIO_DIR, filename)
    if not os.path.isfile(safe_path):
        abort(404, description=f"Audio file not found: {filename}")
    return send_file(safe_path, mimetype="audio/mpeg")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
