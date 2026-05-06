// ── Configuration ─────────────────────────────────────────────────────────
const MODEL_LABELS = {
  wavlm:     "WavLM (microsoft/wavlm-base-plus)",
  opensmile: "OpenSMILE (eGeMAPSv02)",
  wav2vec2:  "Wav2Vec2 (facebook/wav2vec2-base-960h)",
};

// Curated dark-mode palette — vibrant but harmonious for scatter plots
const BASE_COLORS = [
  "#6366f1", // indigo
  "#06b6d4", // cyan
  "#f59e0b", // amber
  "#10b981", // emerald
  "#f43f5e", // rose
  "#8b5cf6", // violet
  "#ec4899", // pink
  "#14b8a6", // teal
  "#f97316", // orange
  "#a855f7", // purple
  "#22d3ee", // sky
  "#84cc16", // lime
  "#e879f9", // fuchsia
  "#38bdf8", // light blue
  "#facc15", // yellow
  "#fb923c", // light orange
];

function getColor(clusterIndex) {
  if (clusterIndex === -1) {
    return isDarkTheme() ? "#52525b" : "#a1a1aa"; // noise adapts to theme
  }
  return BASE_COLORS[clusterIndex % BASE_COLORS.length];
}


// ── Theme ──────────────────────────────────────────────────────────────────
function isDarkTheme() {
  return document.documentElement.getAttribute("data-theme") !== "light";
}

function getThemeColors() {
  const dark = isDarkTheme();
  return {
    gridcolor:       dark ? "rgba(255,255,255,0.04)"  : "rgba(0,0,0,0.06)",
    zerolinecolor:   dark ? "rgba(255,255,255,0.06)"  : "rgba(0,0,0,0.08)",
    bgcolor:         dark ? "#0f1117"                 : "#f5f5f7",
    axisLabelColor:  dark ? "#71717a"                 : "#64648c",
    tickColor:       dark ? "#52525b"                 : "#9494b0",
    fontColor:       dark ? "#e4e4e7"                 : "#1a1a2e",
    hoverBg:         dark ? "#1c1e2e"                 : "#ffffff",
    hoverBorder:     dark ? "rgba(99,102,241,0.3)"    : "rgba(79,70,229,0.2)",
    hoverFontColor:  dark ? "#e4e4e7"                 : "#1a1a2e",
  };
}

function initTheme() {
  const saved = localStorage.getItem("vce-theme");
  if (saved) {
    document.documentElement.setAttribute("data-theme", saved);
  }
  // If no saved preference, default is dark (no data-theme attribute = :root)
}

function toggleTheme() {
  const isCurrentlyDark = isDarkTheme();
  const newTheme = isCurrentlyDark ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", newTheme);
  localStorage.setItem("vce-theme", newTheme);

  // Re-render Plotly chart with new theme colors
  if (currentData.length > 0) {
    renderPlot(currentData, currentModel);
  }
  // Re-color metrics if they exist
  if (currentMetrics) {
    updateMetrics(currentMetrics);
  }
}


// ── State ─────────────────────────────────────────────────────────────────
let currentModel    = "wavlm";
let currentData     = [];      // points array
let currentMetrics  = null;    // metrics object
let audioAvailable  = false;   // set by /api/audio-available at startup


// ── DOM refs ──────────────────────────────────────────────────────────────
const plotEl        = document.getElementById("plot");
const loadingEl     = document.getElementById("loading");
const infoPH        = document.getElementById("info-placeholder");
const infoContent   = document.getElementById("info-content");
const infoFilename  = document.getElementById("info-filename");
const infoCluster   = document.getElementById("info-cluster");
const infoModel     = document.getElementById("info-model");
const infoPosition  = document.getElementById("info-position");
const audioPlayer   = document.getElementById("audio-player");
const legendEl      = document.getElementById("legend");
const statPoints    = document.getElementById("stat-points");
const statClusters  = document.getElementById("stat-clusters");
const statNoise     = document.getElementById("stat-noise");


// ── Load & Render ─────────────────────────────────────────────────────────
async function loadModel(model) {
  loadingEl.classList.remove("hidden");
  Plotly.purge(plotEl);

  try {
    const res = await fetch(`/api/clusters/${model}`);
    if (!res.ok) throw new Error(await res.text());
    const payload = await res.json();

    // Support both old format (plain array) and new format ({points, metrics})
    if (Array.isArray(payload)) {
      currentData = payload;
      currentMetrics = null;
    } else {
      currentData = payload.points;
      currentMetrics = payload.metrics || null;
    }

    currentModel = model;
    updateStats(currentData);
    updateMetrics(currentMetrics);
    renderPlot(currentData, model);
  } catch (err) {
    loadingEl.innerHTML = `
      <div style="color: var(--rose); text-align: center;">
        <p style="font-size: 14px; margin-bottom: 8px;">Failed to load data</p>
        <p style="font-size: 12px; opacity: 0.7;">${err.message}</p>
      </div>`;
  }
}


function updateStats(data) {
  const clusters = new Set(data.map(d => d.cluster));
  const noiseCount = data.filter(d => d.cluster === -1).length;
  const clusterCount = clusters.size - (clusters.has(-1) ? 1 : 0);
  
  statPoints.textContent = data.length.toLocaleString();
  statClusters.textContent = clusterCount;
  statNoise.textContent = noiseCount.toLocaleString();
}


// ── Metrics ────────────────────────────────────────────────────────────────
function updateMetrics(metrics) {
  const valSilhouette    = document.getElementById("val-silhouette");
  const valClustersCount = document.getElementById("val-clusters-count");
  const valDB            = document.getElementById("val-db");
  const valNoiseRatio    = document.getElementById("val-noise-ratio");
  const barSilhouette    = document.getElementById("bar-silhouette");
  const barNoise         = document.getElementById("bar-noise");

  if (!metrics) {
    valSilhouette.textContent = "\u2014";
    valClustersCount.textContent = "\u2014";
    valDB.textContent = "\u2014";
    valNoiseRatio.textContent = "\u2014";
    valSilhouette.className = "metric-value";
    valClustersCount.className = "metric-value";
    valDB.className = "metric-value";
    valNoiseRatio.className = "metric-value";
    barSilhouette.style.width = "0%";
    barNoise.style.width = "0%";
    return;
  }

  // Silhouette: range -1 to 1, higher is better
  if (metrics.silhouette !== null) {
    valSilhouette.textContent = metrics.silhouette.toFixed(4);
    const silPct = ((metrics.silhouette + 1) / 2) * 100; // map -1..1 to 0..100
    barSilhouette.style.width = silPct.toFixed(1) + "%";
    valSilhouette.className = "metric-value " + (
      metrics.silhouette >= 0.5 ? "good" :
      metrics.silhouette >= 0.25 ? "moderate" : "poor"
    );
  } else {
    valSilhouette.textContent = "N/A";
    valSilhouette.className = "metric-value";
    barSilhouette.style.width = "0%";
  }

  // Clusters count: informational, always shown
  valClustersCount.textContent = metrics.n_clusters;
  valClustersCount.className = "metric-value";

  // Davies-Bouldin: lower is better, 0 is perfect
  if (metrics.davies_bouldin !== null) {
    valDB.textContent = metrics.davies_bouldin.toFixed(4);
    valDB.className = "metric-value " + (
      metrics.davies_bouldin <= 0.5 ? "good" :
      metrics.davies_bouldin <= 1.0 ? "moderate" : "poor"
    );
  } else {
    valDB.textContent = "N/A";
    valDB.className = "metric-value";
  }

  // Noise ratio: 0-1, lower is better
  const noisePct = (metrics.noise_ratio * 100);
  valNoiseRatio.textContent = noisePct.toFixed(1) + "%";
  barNoise.style.width = noisePct.toFixed(1) + "%";
  valNoiseRatio.className = "metric-value " + (
    noisePct <= 5 ? "good" :
    noisePct <= 20 ? "moderate" : "poor"
  );
}


function buildTraces(data) {
  // Group points by cluster ID
  const groups = {};
  data.forEach((pt, idx) => {
    const key = pt.cluster;
    if (!groups[key]) groups[key] = { x: [], y: [], z: [], text: [], indices: [] };
    groups[key].x.push(pt.x);
    groups[key].y.push(pt.y);
    groups[key].z.push(pt.z);
    groups[key].text.push(pt.filename);
    groups[key].indices.push(idx);
  });

  const clusterIds = Object.keys(groups)
    .map(Number)
    .sort((a, b) => a - b);

  return clusterIds.map(cid => {
    const g = groups[cid];
    const color = getColor(cid);
    const name  = cid === -1 ? "Noise" : `Cluster ${cid}`;

    return {
      type: "scatter3d",
      mode: "markers",
      name,
      x: g.x,
      y: g.y,
      z: g.z,
      text: g.text,
      customdata: g.indices,
      marker: {
        size: cid === -1 ? 2.5 : 4,
        color,
        opacity: cid === -1 ? 0.2 : 0.9,
        line: { width: 0 },
      },
      hovertemplate:
        "<b>%{text}</b><br>" +
        "Cluster: " + name + "<br>" +
        "(%{x:.2f}, %{y:.2f}, %{z:.2f})" +
        "<extra></extra>",
    };
  });
}


function buildLegend(traces, data) {
  legendEl.innerHTML = "";
  
  // Count points per cluster
  const counts = {};
  data.forEach(d => {
    counts[d.cluster] = (counts[d.cluster] || 0) + 1;
  });
  
  traces.forEach(tr => {
    const item = document.createElement("div");
    item.className = "legend-item";

    const dot = document.createElement("div");
    dot.className = "legend-dot";
    dot.style.background = tr.marker.color;

    const lbl = document.createElement("span");
    lbl.textContent = tr.name;

    const count = document.createElement("span");
    count.className = "legend-count";
    const cid = tr.name === "Noise" ? -1 : parseInt(tr.name.replace("Cluster ", ""));
    count.textContent = counts[cid] || 0;

    item.appendChild(dot);
    item.appendChild(lbl);
    item.appendChild(count);
    legendEl.appendChild(item);
  });
}


function renderPlot(data, model) {
  const traces  = buildTraces(data);
  const tc = getThemeColors();

  const axisTemplate = {
    showgrid: true,
    gridcolor: tc.gridcolor,
    zerolinecolor: tc.zerolinecolor,
    showbackground: true,
    backgroundcolor: tc.bgcolor,
    tickfont: { family: "'JetBrains Mono', monospace", size: 10, color: tc.tickColor },
  };

  const layout  = {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor:  "rgba(0,0,0,0)",
    margin:        { l: 0, r: 0, t: 0, b: 0 },
    scene: {
      xaxis: { ...axisTemplate, title: { text: "UMAP-1", font: { family: "'JetBrains Mono', monospace", size: 11, color: tc.axisLabelColor } } },
      yaxis: { ...axisTemplate, title: { text: "UMAP-2", font: { family: "'JetBrains Mono', monospace", size: 11, color: tc.axisLabelColor } } },
      zaxis: { ...axisTemplate, title: { text: "UMAP-3", font: { family: "'JetBrains Mono', monospace", size: 11, color: tc.axisLabelColor } } },
      bgcolor: tc.bgcolor,
      camera: {
        eye: { x: 1.6, y: 1.6, z: 1.2 },
      },
    },
    showlegend: false,
    font: { family: "'Inter', sans-serif", size: 12, color: tc.fontColor },
    hoverlabel: {
      bgcolor: tc.hoverBg,
      bordercolor: tc.hoverBorder,
      font: { family: "'JetBrains Mono', monospace", size: 11, color: tc.hoverFontColor },
    },
  };

  const config = {
    displayModeBar: true,
    modeBarButtonsToRemove: ["toImage", "sendDataToCloud"],
    displaylogo: false,
    responsive: true,
  };

  Plotly.newPlot(plotEl, traces, layout, config).then(() => {
    loadingEl.classList.add("hidden");
    buildLegend(traces, data);

    // Click handler
    plotEl.on("plotly_click", evt => {
      if (!evt.points.length) return;
      const pt = evt.points[0];
      const idx = pt.customdata;
      showInfo(data[idx], model);
    });
  });
}


// ── Info Panel ────────────────────────────────────────────────────────────
function showInfo(point, model) {
  infoPH.classList.add("hidden");
  infoContent.classList.remove("hidden");

  infoFilename.textContent = point.filename;

  const isNoise = point.cluster === -1;
  infoCluster.textContent = isNoise ? "Noise (outlier)" : `Cluster ${point.cluster}`;
  infoCluster.className   = "value cluster-badge" + (isNoise ? " noise" : "");
  infoCluster.style.setProperty("--badge-color", getColor(point.cluster));

  infoModel.textContent = MODEL_LABELS[model] || model;

  infoPosition.textContent = `(${point.x.toFixed(3)}, ${point.y.toFixed(3)}, ${point.z.toFixed(3)})`;

  // Audio: only available when running locally with the full dataset
  const audioSection = document.getElementById("audio-section");
  if (audioAvailable) {
    audioSection.style.display = "";
    const src = `/audio/${encodeURIComponent(point.filename)}`;
    audioPlayer.src = src;
    audioPlayer.load();
  } else {
    audioSection.style.display = "block";
    audioPlayer.style.display = "none";
    let note = audioSection.querySelector(".audio-unavailable-note");
    if (!note) {
      note = document.createElement("p");
      note.className = "audio-unavailable-note";
      note.style.cssText = "font-size:11px;color:var(--muted);margin:6px 0 0;line-height:1.5;";
      note.innerHTML = '🎵 Audio playback is only available when running locally.<br><a href="https://github.com/Aakash-Annadurai/Exploring-Intrinsic-Vocal-Characteristics-through-Unsupervised-Learning" target="_blank" style="color:var(--accent)">See README</a> to set up the full dataset.';
      audioSection.appendChild(note);
    }
  }
}


// ── Tab Switching ─────────────────────────────────────────────────────────
document.querySelectorAll(".tab").forEach(btn => {
  btn.addEventListener("click", () => {
    if (btn.dataset.model === currentModel) return;
    
    document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");

    // Reset info panel
    infoPH.classList.remove("hidden");
    infoContent.classList.add("hidden");
    audioPlayer.pause();
    audioPlayer.src = "";

    loadModel(btn.dataset.model);
  });
});


// ── Theme Toggle ──────────────────────────────────────────────────────────
document.getElementById("theme-toggle").addEventListener("click", toggleTheme);


// ── Init ──────────────────────────────────────────────────────────────────
initTheme();

// Check audio availability before loading model
fetch("/api/audio-available")
  .then(r => r.json())
  .then(d => { audioAvailable = d.available; })
  .catch(() => { audioAvailable = false; })
  .finally(() => loadModel("wavlm"));

