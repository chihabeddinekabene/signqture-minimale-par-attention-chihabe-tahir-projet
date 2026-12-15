"""
Interactive Streamlit Prototype: GBM Minimal-Signature Subtype Classifier & CRISPR Target Explorer
"""
import os
import json
import hashlib
import torch
import numpy as np
import pandas as pd
import streamlit as st
from src.train_attention import AttentionGeneClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
RES_DIR = os.path.join(BASE_DIR, "results")
MODEL_PATH = os.path.join(BASE_DIR, "models", "gbm_30gene_attention.pt")

st.set_page_config(page_title="GBM-cRegMap Attention Classifier (Research Prototype)", layout="wide")
st.title("🧠 GBM Minimal-Signature Attention Classifier (Research Prototype)")
st.markdown(
    "Exploratory **cell-line research prototype** classifying **DepMap GBM cell lines** into the **7 Bernhard et al. (2025) subtypes** "
    "(`CL-A`, `CL-B`, `CL-C`, `MES`, `NL`, `PN`, `PN-L`) using a **30-gene attention panel** "
    "trained on **DepMap 24Q4** + **GBM-cRegMap**."
)


def _artifact_hash() -> str:
    h = hashlib.sha256()
    for p in [MODEL_PATH, os.path.join(RES_DIR, "metrics.json"), os.path.join(RES_DIR, "top50_attention_signature.csv")]:
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:12]


@st.cache_resource
def load_artifacts(cache_key: str):
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model = AttentionGeneClassifier(len(ckpt["genes"]), len(ckpt["classes"]))
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    with open(os.path.join(RES_DIR, "metrics.json")) as f:
        metrics = json.load(f)
    sig_df = pd.read_csv(os.path.join(RES_DIR, "top50_attention_signature.csv"))
    vuln_df = pd.read_csv(os.path.join(RES_DIR, "subtype_crispr_vulnerabilities.csv"))
    meta_df = pd.read_csv(os.path.join(PROC_DIR, "gbm_metadata.csv"))
    expr_df = pd.read_csv(os.path.join(PROC_DIR, "gbm_expression_all_depmap.csv"), index_col=0)
    return ckpt, model, metrics, sig_df, vuln_df, meta_df, expr_df


ckpt, model, metrics, sig_df, vuln_df, meta_df, expr_df = load_artifacts(_artifact_hash())
genes_30 = ckpt["genes"]
classes = ckpt["classes"]
mean = np.array(ckpt["scaler_mean"])
scale = np.array(ckpt["scaler_scale"])

# Sidebar: Select DepMap Cell Line
st.sidebar.header("🔬 DepMap Cell Line Profile")
available_ids = expr_df.index.tolist()
id_to_name = dict(zip(meta_df["ModelID"], meta_df["StrippedCellLineName"]))
options = [f"{id_to_name.get(mid, mid)} ({mid})" for mid in available_ids]
selected = st.sidebar.selectbox("Select a DepMap GBM Cell Line:", options)
selected_id = selected.split("(")[-1].rstrip(")")

row_meta = meta_df[meta_df["ModelID"] == selected_id].iloc[0]
true_subtype = row_meta["Subtype"] if pd.notna(row_meta["Subtype"]) else "Unlabeled (DepMap-only)"

x_raw = expr_df.loc[selected_id, genes_30].values.astype(np.float32)
x_scaled = (x_raw - mean) / scale
with torch.no_grad():
    logits = model(torch.tensor(x_scaled, dtype=torch.float32).unsqueeze(0))
    probs = torch.softmax(logits, dim=1).numpy()[0]

pred_idx = int(np.argmax(probs))
pred_subtype = classes[pred_idx]

col1, col2, col3 = st.columns(3)
col1.metric("Predicted Subtype", pred_subtype, f"Softmax: {probs[pred_idx]*100:.1f}% (uncalibrated)")
col2.metric("Ground Truth (GBM-cRegMap)", str(true_subtype))
col3.metric("30-Gene Nested LOOCV Acc / F1", f"{metrics['panel_30gene_loocv_acc']:.3f} / {metrics['panel_30gene_loocv_f1']:.3f}")
st.warning(
    "⚠️ **Exploratory Cell-Line Research Prototype (No-Go for Clinical Diagnosis):** Softmax probabilities are **not clinically calibrated or validated** "
    f"(N={metrics['n_labeled_lines']} cell lines; 100% fold-safe Nested LOOCV Acc = {metrics['panel_30gene_loocv_acc']:.3f}, "
    f"Macro-F1 = {metrics['panel_30gene_loocv_f1']:.3f} vs. Majority baseline {metrics['majority_baseline_acc']:.3f}/{metrics['majority_baseline_f1']:.3f} "
    f"and LogisticRegression {metrics['logreg_baseline_acc']:.3f}/{metrics['logreg_baseline_f1']:.3f})."
)

st.subheader("📊 Subtype Probability Distribution")
prob_df = pd.DataFrame({"Subtype": classes, "Probability": probs}).set_index("Subtype")
st.bar_chart(prob_df)

c_left, c_right = st.columns(2)
with c_left:
    st.subheader("🧬 Top-30 Attention Biomarker Panel")
    panel_view = sig_df.head(30).copy()
    panel_view["SampleExpr_Log2TPM"] = [round(float(expr_df.loc[selected_id, g]), 3) for g in panel_view["Gene"]]
    st.dataframe(panel_view, use_container_width=True, height=350)

with c_right:
    st.subheader(f"🎯 Candidate CRISPR Dependencies for {pred_subtype}")
    sub_vuln = vuln_df[vuln_df["Subtype"] == pred_subtype]
    if sub_vuln.empty:
        st.info("No CRISPR dependency data available for this subtype.")
    else:
        st.dataframe(sub_vuln, use_container_width=True)
        st.caption(
            "Candidate dependencies only (mean Chronos score < -0.5); may reflect pan-essential genes "
            "and require further validation—not confirmed clinical treatments."
        )
