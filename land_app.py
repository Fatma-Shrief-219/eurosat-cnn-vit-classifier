import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
import os

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LandSat — EuroSAT Classifier",
    page_icon="🛰️",
    layout="centered"
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #080c14; color: #e2eaf5; }

    .title-block { text-align:center; padding: 2rem 0 2rem; }
    .title-block h1 { font-size:2.2rem; font-weight:800; color:#60a5fa; letter-spacing:-1px; }
    .title-block p  { color:#4a6a8f; font-size:0.85rem; letter-spacing:2px; text-transform:uppercase; }

    .result-box { border-radius:14px; padding:20px 24px; margin:1.5rem 0; border:1px solid; }
    .result-0  { background:rgba(250,204,21,0.08);  border-color:rgba(250,204,21,0.35); }
    .result-1  { background:rgba(34,197,94,0.08);   border-color:rgba(34,197,94,0.35); }
    .result-2  { background:rgba(74,222,128,0.08);  border-color:rgba(74,222,128,0.35); }
    .result-3  { background:rgba(148,163,184,0.08); border-color:rgba(148,163,184,0.35); }
    .result-4  { background:rgba(251,146,60,0.08);  border-color:rgba(251,146,60,0.35); }
    .result-5  { background:rgba(52,211,153,0.08);  border-color:rgba(52,211,153,0.35); }
    .result-6  { background:rgba(250,204,21,0.08);  border-color:rgba(250,204,21,0.35); }
    .result-7  { background:rgba(96,165,250,0.08);  border-color:rgba(96,165,250,0.35); }
    .result-8  { background:rgba(56,189,248,0.08);  border-color:rgba(56,189,248,0.35); }
    .result-9  { background:rgba(129,140,248,0.08); border-color:rgba(129,140,248,0.35); }

    .result-title { font-size:1.6rem; font-weight:800; font-family:monospace; }
    .result-title-0  { color:#facc15; }
    .result-title-1  { color:#22c55e; }
    .result-title-2  { color:#4ade80; }
    .result-title-3  { color:#94a3b8; }
    .result-title-4  { color:#fb923c; }
    .result-title-5  { color:#34d399; }
    .result-title-6  { color:#facc15; }
    .result-title-7  { color:#60a5fa; }
    .result-title-8  { color:#38bdf8; }
    .result-title-9  { color:#818cf8; }
    .result-sub { color:#4a6a8f; font-size:0.85rem; margin-top:4px; }

    .conf-bar-label { font-size:0.75rem; color:#4a6a8f; margin-bottom:2px; }
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
IMG_SIZE   = (64, 64)
MODEL_PATH = "saved_keras_cnn_eurosat.keras"

# EuroSAT 10 classes (alphabetical — matches ImageFolder / HuggingFace order)
CLASS_NAMES = [
    "Annual Crop",
    "Forest",
    "Herbaceous Vegetation",
    "Highway",
    "Industrial Buildings",
    "Pasture",
    "Permanent Crop",
    "Residential Buildings",
    "River",
    "SeaLake",
]

CLASS_EMOJI = {
    0: "🌾",  # Annual Crop
    1: "🌲",  # Forest
    2: "🌿",  # Herbaceous Vegetation
    3: "🛣️",  # Highway
    4: "🏭",  # Industrial Buildings
    5: "🐄",  # Pasture
    6: "🫒",  # Permanent Crop
    7: "🏘️",  # Residential Buildings
    8: "🏞️",  # River
    9: "🌊",  # SeaLake
}

CLASS_SUB = {
    0: "Annual farmland with seasonal crops such as wheat, corn, or sunflowers.",
    1: "Dense forest cover — broadleaf, coniferous, or mixed woodland.",
    2: "Grassland or low herbaceous vegetation without tree cover.",
    3: "Road or motorway visible from satellite imagery.",
    4: "Industrial or commercial building complexes.",
    5: "Permanent pasture used for livestock grazing.",
    6: "Orchards, vineyards, or other permanent crop plantations.",
    7: "Residential neighbourhood with houses and streets.",
    8: "Natural or artificial river channel.",
    9: "Sea, lake, or large water body.",
}

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return tf.keras.models.load_model(MODEL_PATH)
    return None

# ── Preprocess ────────────────────────────────────────────────────────────────
def preprocess(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="title-block">
    <h1>🛰️ LandSat EuroSAT Classifier</h1>
    <p>10-Class Satellite Land Classification · CNN + Vision Transformers</p>
</div>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
model = load_model()
if model is None:
    st.error(
        f"⚠️ Model file **`{MODEL_PATH}`** not found.  \n"
        "Train the model using the notebook and save it with:  \n"
        "```python\nmodel.save('saved_keras_cnn_eurosat.keras')\n```"
    )
    st.stop()

# ── Upload ────────────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload a satellite image (64×64 EuroSAT-style)",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded:
    img = Image.open(uploaded)
    st.image(img, use_container_width=True)

    if st.button("🔍 Classify Land", use_container_width=True, type="primary"):
        with st.spinner("Analyzing satellite image..."):
            processed = preprocess(img)
            probs = model.predict(processed, verbose=0)[0]  # shape (10,)

        pred_idx = int(np.argmax(probs))
        label    = CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx])

        # ── Result card ──
        st.markdown(f"""
        <div class="result-box result-{pred_idx}">
            <div class="result-title result-title-{pred_idx}">
                {CLASS_EMOJI[pred_idx]} {label.upper()}
            </div>
            <div class="result-sub">{CLASS_SUB[pred_idx]}</div>
        </div>
        """, unsafe_allow_html=True)

        # ── Top-3 confidence ──
        st.subheader("Confidence Scores")
        top3_idx = np.argsort(probs)[::-1][:3]
        for idx in top3_idx:
            emoji = CLASS_EMOJI[idx]
            name  = CLASS_NAMES[idx]
            conf  = float(probs[idx])
            st.markdown(f"<div class='conf-bar-label'>{emoji} {name}</div>", unsafe_allow_html=True)
            st.progress(conf, text=f"{conf*100:.1f}%")

        # ── Full distribution ──
        with st.expander("📊 Full class distribution"):
            sorted_idx = np.argsort(probs)[::-1]
            for idx in sorted_idx:
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.markdown(f"{CLASS_EMOJI[idx]} **{CLASS_NAMES[idx]}**")
                with col2:
                    st.markdown(f"`{probs[idx]*100:.1f}%`")

else:
    st.info("👆 Upload a satellite image to classify the land type into one of 10 EuroSAT classes")

    # ── Class reference ──
    with st.expander("📋 EuroSAT Class Reference"):
        for i, name in enumerate(CLASS_NAMES):
            st.markdown(f"{CLASS_EMOJI[i]} **{name}** — {CLASS_SUB[i]}")
