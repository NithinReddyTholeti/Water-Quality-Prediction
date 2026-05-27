import streamlit as st
import pickle
import numpy as np
from collections import Counter

# ----------------------------
# Page Config
# ----------------------------
st.set_page_config(
    page_title="ML Model Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------
# Custom Styles
# ----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

:root {
    --bg:        #0d0f14;
    --surface:   #13161e;
    --card:      #1a1e2a;
    --border:    #252a38;
    --accent:    #4f8ef7;
    --accent2:   #a78bfa;
    --green:     #34d399;
    --amber:     #fbbf24;
    --red:       #f87171;
    --text:      #e2e8f0;
    --muted:     #64748b;
    --mono:      'Space Mono', monospace;
    --sans:      'DM Sans', sans-serif;
}

html, body, [class*="css"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: var(--sans) !important;
}

/* ---- Sidebar ---- */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* ---- Hide Streamlit chrome ---- */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem !important; }

/* ---- Hero banner ---- */
.hero {
    background: linear-gradient(135deg, #1a1e2a 0%, #0d0f14 60%, #141824 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 260px; height: 260px;
    background: radial-gradient(circle, rgba(79,142,247,.18) 0%, transparent 70%);
    border-radius: 50%;
}
.hero::after {
    content: '';
    position: absolute;
    bottom: -40px; left: 30%;
    width: 180px; height: 180px;
    background: radial-gradient(circle, rgba(167,139,250,.12) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-tag {
    font-family: var(--mono);
    font-size: 0.7rem;
    letter-spacing: .2em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: .6rem;
}
.hero h1 {
    font-family: var(--sans) !important;
    font-size: 2.4rem !important;
    font-weight: 600 !important;
    color: var(--text) !important;
    margin: 0 0 .5rem !important;
    line-height: 1.15 !important;
}
.hero p {
    color: var(--muted);
    font-size: 1rem;
    margin: 0;
}

/* ---- Metric cards ---- */
.metrics-row { display: grid; grid-template-columns: repeat(4,1fr); gap: 1rem; margin-bottom: 2rem; }
.metric-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    position: relative;
    overflow: hidden;
    transition: border-color .2s;
}
.metric-card:hover { border-color: var(--accent); }
.metric-card .bar {
    position: absolute;
    bottom: 0; left: 0;
    height: 3px;
    border-radius: 0 0 12px 12px;
}
.metric-card .label {
    font-family: var(--mono);
    font-size: .65rem;
    letter-spacing: .15em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: .5rem;
}
.metric-card .value {
    font-size: 1.9rem;
    font-weight: 600;
    line-height: 1;
}

/* ---- Section header ---- */
.section-header {
    display: flex;
    align-items: center;
    gap: .75rem;
    margin: 0 0 1.2rem;
    padding-bottom: .75rem;
    border-bottom: 1px solid var(--border);
}
.section-icon {
    width: 32px; height: 32px;
    background: rgba(79,142,247,.15);
    border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1rem;
}
.section-header h3 {
    font-size: 1rem !important;
    font-weight: 600 !important;
    color: var(--text) !important;
    margin: 0 !important;
}

/* ---- Input panel ---- */
.input-panel {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.8rem 2rem;
    margin-bottom: 1.5rem;
}

/* ---- Streamlit widget overrides ---- */
[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] > div > div {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: var(--mono) !important;
    font-size: .85rem !important;
}
[data-testid="stNumberInput"] input:focus { border-color: var(--accent) !important; }

label[data-testid="stWidgetLabel"] p {
    font-family: var(--mono) !important;
    font-size: .72rem !important;
    letter-spacing: .12em !important;
    text-transform: uppercase !important;
    color: var(--muted) !important;
}

/* ---- Predict button ---- */
[data-testid="stButton"] > button {
    background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    padding: .75rem 2rem !important;
    font-family: var(--sans) !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    width: 100% !important;
    letter-spacing: .03em !important;
    transition: opacity .2s, transform .1s !important;
    cursor: pointer !important;
}
[data-testid="stButton"] > button:hover { opacity: .88 !important; transform: translateY(-1px) !important; }
[data-testid="stButton"] > button:active { transform: translateY(0) !important; }

/* ---- Result card ---- */
.result-card {
    background: linear-gradient(135deg, rgba(52,211,153,.1), rgba(79,142,247,.08));
    border: 1px solid rgba(52,211,153,.35);
    border-radius: 14px;
    padding: 2rem 2.5rem;
    text-align: center;
    margin-top: 1rem;
}
.result-card .result-label {
    font-family: var(--mono);
    font-size: .7rem;
    letter-spacing: .2em;
    text-transform: uppercase;
    color: var(--green);
    margin-bottom: .6rem;
}
.result-card .result-value {
    font-size: 3rem;
    font-weight: 700;
    color: var(--text);
    line-height: 1;
}

/* ---- Model badge ---- */
.model-badge {
    display: inline-flex;
    align-items: center;
    gap: .4rem;
    background: rgba(79,142,247,.12);
    border: 1px solid rgba(79,142,247,.3);
    border-radius: 20px;
    padding: .3rem .9rem;
    font-family: var(--mono);
    font-size: .75rem;
    color: var(--accent);
    margin-top: .5rem;
}

/* ---- Info box ---- */
.info-box {
    background: rgba(167,139,250,.08);
    border-left: 3px solid var(--accent2);
    border-radius: 0 8px 8px 0;
    padding: .8rem 1.2rem;
    margin-bottom: 1.5rem;
    font-size: .85rem;
    color: var(--muted);
}
</style>
""", unsafe_allow_html=True)

# ----------------------------
# Custom Model
# ----------------------------
class ProbabilisticKNN:
    def __init__(self, k=15):
        self.k = k

    def fit(self, X, y):
        self.X_train = np.array(X)
        self.y_train = np.array(y)

    def predict(self, X):
        X = np.array(X)
        return np.array([self._predict(x) for x in X])

    def _predict(self, x):
        distances = np.linalg.norm(self.X_train - x, axis=1)
        k_indices = np.argsort(distances)[:self.k]
        return Counter(self.y_train[k_indices]).most_common(1)[0][0]

# ----------------------------
# Load pickle
# ----------------------------
@st.cache_resource
def load_data():
    return pickle.load(open("all_models1.pkl", "rb"))

data   = load_data()
models  = data["models"]
metrics = data["metrics"]
scaler  = data["scaler"]
features = data["features"]

# ----------------------------
# Sidebar — model selector
# ----------------------------
with st.sidebar:
    st.markdown("""
    <div style='padding:.5rem 0 1.5rem'>
        <div style='font-family:var(--mono);font-size:.65rem;letter-spacing:.2em;
                    text-transform:uppercase;color:var(--muted);margin-bottom:.4rem'>
            ML Model Studio
        </div>
        <div style='font-size:1.4rem;font-weight:700;color:var(--text)'>⚡ Control Panel</div>
    </div>
    """, unsafe_allow_html=True)

    model_name = st.selectbox("Active Model", list(models.keys()))

    st.markdown("<hr style='border-color:var(--border);margin:1.2rem 0'>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style='font-family:var(--mono);font-size:.65rem;letter-spacing:.15em;
                text-transform:uppercase;color:var(--muted);margin-bottom:.8rem'>
        Dataset Info
    </div>
    <div style='background:var(--card);border:1px solid var(--border);border-radius:10px;padding:1rem'>
        <div style='display:flex;justify-content:space-between;margin-bottom:.6rem'>
            <span style='color:var(--muted);font-size:.82rem'>Features</span>
            <span style='font-family:var(--mono);color:var(--accent);font-size:.9rem'>{len(features)}</span>
        </div>
        <div style='display:flex;justify-content:space-between;margin-bottom:.6rem'>
            <span style='color:var(--muted);font-size:.82rem'>Models</span>
            <span style='font-family:var(--mono);color:var(--accent2);font-size:.9rem'>{len(models)}</span>
        </div>
        <div style='display:flex;justify-content:space-between'>
            <span style='color:var(--muted);font-size:.82rem'>Scaler</span>
            <span style='font-family:var(--mono);color:var(--green);font-size:.9rem'>
                {"Yes" if scaler else "None"}
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ----------------------------
# Main content
# ----------------------------
model = models[model_name]
m     = metrics[model_name]

# Hero
st.markdown(f"""
<div class="hero">
    <div class="hero-tag">🧠 Machine Learning Dashboard</div>
    <h1>Model Comparison<br>&amp; Prediction Studio</h1>
    <p>Evaluate performance metrics and run live predictions across your trained models.</p>
    <div class="model-badge">● Active: {model_name}</div>
</div>
""", unsafe_allow_html=True)

# ---- Metrics ----
def score_color(v):
    if v >= 0.9: return "var(--green)"
    if v >= 0.75: return "var(--amber)"
    return "var(--red)"

def bar_color(v):
    if v >= 0.9: return "var(--green)"
    if v >= 0.75: return "var(--amber)"
    return "var(--red)"

metric_defs = [
    ("Precision",  m["precision"],  "🎯"),
    ("Recall",     m["recall"],     "📡"),
    ("F1 Score",   m["f1"],         "⚖️"),
    ("ROC-AUC",    m["roc_auc"],    "📈"),
]

cols = st.columns(4)
for col, (label, val, icon) in zip(cols, metric_defs):
    pct = int(val * 100)
    c   = score_color(val)
    bc  = bar_color(val)
    col.markdown(f"""
    <div class="metric-card">
        <div class="bar" style="width:{pct}%; background:{bc};"></div>
        <div class="label">{icon} {label}</div>
        <div class="value" style="color:{c}">{val:.4f}</div>
        <div style="font-size:.75rem;color:var(--muted);margin-top:.4rem;font-family:var(--mono)">
            {pct}th percentile
        </div>
    </div>
    """, unsafe_allow_html=True)

# ---- Input panel ----
st.markdown("""
<div class="section-header">
    <div class="section-icon">⚙️</div>
    <h3>Feature Inputs</h3>
</div>
""", unsafe_allow_html=True)

if scaler:
    st.markdown("""
    <div class="info-box">
        ✦ A scaler is active — your raw inputs will be normalised automatically before inference.
    </div>
    """, unsafe_allow_html=True)

with st.container():
    st.markdown('<div class="input-panel">', unsafe_allow_html=True)

    inputs = []
    # Render features in a responsive grid
    cols_per_row = 3
    rows = [features[i:i+cols_per_row] for i in range(0, len(features), cols_per_row)]
    for row in rows:
        cols = st.columns(len(row))
        for col, feat in zip(cols, row):
            val = col.number_input(feat, format="%.5f", key=feat)
            inputs.append(val)

    st.markdown('</div>', unsafe_allow_html=True)

# ---- Predict ----
st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)

predict_col, _ = st.columns([1, 2])
with predict_col:
    predict_clicked = st.button("Run Prediction →")

if predict_clicked:
    input_array = np.array([inputs])
    if scaler is not None:
        input_array = scaler.transform(input_array)

    prediction = model.predict(input_array)[0]

    st.markdown(f"""
    <div class="result-card">
        <div class="result-label">✦ Prediction Result</div>
        <div class="result-value">{prediction}</div>
        <div style="color:var(--muted);font-size:.85rem;margin-top:.8rem">
            via <span style="color:var(--accent);font-family:var(--mono)">{model_name}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)