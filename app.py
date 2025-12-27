import streamlit as st
import pandas as pd
import joblib
import json
from pathlib import Path

st.set_page_config("RCC & Hypertension Predictor", layout="wide")

@st.cache_resource
def load_artifacts(disease):
    if disease == "RCC":
        base = Path("models_rcc")
        suffix = "_rcc.pkl"
    else:
        base = Path("models_hypr")
        suffix = "_hypr.pkl"

    with open(base / "hub_probes.json") as f:
        hub_probes = json.load(f)

    models = {}
    for pkl in base.glob(f"*{suffix}"):
        models[pkl.stem.replace(suffix.replace(".pkl",""), "")] = joblib.load(pkl)

    return models, hub_probes

st.title("🧬 RCC & Hypertension Gene Expression Predictor")

# Sidebar
with st.sidebar:
    disease = st.selectbox("Select Disease", ["RCC", "Hypertension"])
    uploaded = st.file_uploader("Upload Gene Expression CSV", type="csv")

models, HUB_PROBES = load_artifacts(disease)

model_name = st.selectbox("Select Model", list(models.keys()))
model = models[model_name]

if uploaded:
    df = pd.read_csv(uploaded)
    df.columns = df.columns.map(str)

    # Drop non-gene columns
    drop_cols = ["SampleID", "Sample_Description", "Label"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Align hub probes
    for gene in HUB_PROBES:
        if gene not in df.columns:
            df[gene] = 0.0

    X = df[HUB_PROBES]

    # Predict
    if hasattr(model.named_steps["model"], "predict_proba"):
        probs = model.predict_proba(X)[:, 1]
    else:
        probs = model.decision_function(X)

    preds = (probs >= 0.5).astype(int)

    results = pd.DataFrame({
        "Prediction": preds,
        "Probability": probs
    })

    st.subheader("Prediction Results")
    st.dataframe(results, use_container_width=True)

    st.download_button(
        "⬇️ Download Results",
        data=results.to_csv(index=False),
        file_name=f"{disease.lower()}_predictions.csv"
    )
