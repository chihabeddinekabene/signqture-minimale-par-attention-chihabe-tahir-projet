"""
Attention-Gated Deep Learning Classifier for Minimal GBM Gene Signature Discovery.
Trains on DepMap 24Q4 expression + GBM-cRegMap subtype labels, evaluates via Leave-One-Out CV,
extracts a 30-gene minimal NGS panel, compares with known markers, and maps CRISPR vulnerabilities.
"""
import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import accuracy_score, f1_score, classification_report

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RES_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

KNOWN_MARKERS = ["OLIG2", "CD44", "PAX8", "NKX2-5", "SOX2", "EGFR", "PDGFRA", "TP53", "NF1", "IDH1"]


class AttentionGeneClassifier(nn.Module):
    def __init__(self, n_genes: int, n_classes: int, hidden_dim: int = 64):
        super().__init__()
        self.gene_logits = nn.Parameter(torch.zeros(n_genes))
        self.net = nn.Sequential(
            nn.Linear(n_genes, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, n_classes),
        )

    def get_attention_weights(self) -> torch.Tensor:
        return torch.sigmoid(self.gene_logits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.get_attention_weights()
        return self.net(x * alpha)


def train_model(X_train, y_train, n_classes, epochs=120, lr=1e-3, l1_lambda=1e-3):
    model = AttentionGeneClassifier(X_train.shape[1], n_classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.long)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(X_t)
        loss = criterion(logits, y_t) + l1_lambda * model.get_attention_weights().sum()
        loss.backward()
        optimizer.step()
    return model


def evaluate_nested_loocv(X, y, n_classes, top_var_genes, k_top=30, epochs_full=100, epochs_compact=120, l1_lambda=5e-4):
    """Leakage-free Nested LOOCV: selects Top-K genes inside each training fold only."""
    loo = LeaveOneOut()
    preds_full = np.zeros_like(y)
    preds_compact = np.zeros_like(y)
    for train_idx, test_idx in loo.split(X):
        scaler_f = StandardScaler()
        X_tr_f = scaler_f.fit_transform(X[train_idx])
        X_te_f = scaler_f.transform(X[test_idx])

        # 1. Train full 2000-gene attention model on training fold
        model_f = train_model(X_tr_f, y[train_idx], n_classes, epochs=epochs_full, l1_lambda=l1_lambda)
        model_f.eval()
        with torch.no_grad():
            preds_full[test_idx[0]] = model_f(torch.tensor(X_te_f, dtype=torch.float32)).argmax(dim=1).item()
            att_w = model_f.get_attention_weights().numpy()

        # 2. Select Top-K genes strictly from this fold's training model
        top_idx = np.argsort(att_w)[::-1][:k_top]
        X_tr_k = X_tr_f[:, top_idx]
        X_te_k = X_te_f[:, top_idx]

        # 3. Train compact K-gene model on training fold & evaluate on held-out sample
        model_k = train_model(X_tr_k, y[train_idx], n_classes, epochs=epochs_compact, l1_lambda=0.0)
        model_k.eval()
        with torch.no_grad():
            preds_compact[test_idx[0]] = model_k(torch.tensor(X_te_k, dtype=torch.float32)).argmax(dim=1).item()

    return preds_full, preds_compact


def main():
    print("1. Loading processed GBM datasets...")
    meta = pd.read_csv(os.path.join(PROC_DIR, "gbm_metadata.csv"))
    expr_labeled = pd.read_csv(os.path.join(PROC_DIR, "gbm_expression_labeled.csv"), index_col=0)
    crispr_all = pd.read_csv(os.path.join(PROC_DIR, "gbm_crispr_all_depmap.csv"), index_col=0)

    meta_labeled = meta.dropna(subset=["Subtype"]).set_index("ModelID").loc[expr_labeled.index]
    le = LabelEncoder()
    y = le.fit_transform(meta_labeled["Subtype"].values)
    n_classes = len(le.classes_)

    # Pre-filter to top 2,000 most variable genes across labeled GBM lines for stability
    gene_vars = expr_labeled.var(axis=0).sort_values(ascending=False)
    top_var_genes = gene_vars.head(2000).index.tolist()
    X_full = expr_labeled[top_var_genes].values

    print(f"   Dataset: {X_full.shape[0]} cell lines, {X_full.shape[1]} variable genes, {n_classes} subtypes: {list(le.classes_)}")

    print("\n2. Running Leakage-Free Nested LOOCV (2,000-gene & per-fold 30-gene panel)...")
    preds_full, preds_30 = evaluate_nested_loocv(
        X_full, y, n_classes, top_var_genes, k_top=30, epochs_full=100, epochs_compact=120, l1_lambda=5e-4
    )
    acc_full = accuracy_score(y, preds_full)
    f1_full = f1_score(y, preds_full, average="macro", zero_division=0)
    acc_30 = accuracy_score(y, preds_30)
    f1_30 = f1_score(y, preds_30, average="macro", zero_division=0)
    print(f"   Full Model Nested LOOCV Accuracy: {acc_full:.3f} | Macro-F1: {f1_full:.3f}")
    print(f"   30-Gene Panel Nested LOOCV Accuracy: {acc_30:.3f} | Macro-F1: {f1_30:.3f}")

    print("\n3. Training Final Full Model & Extracting Top-30 Attention Gene Signature (for deployment)...")
    scaler_full = StandardScaler()
    X_full_scaled = scaler_full.fit_transform(X_full)
    final_full_model = train_model(X_full_scaled, y, n_classes, epochs=150, l1_lambda=5e-4)
    final_full_model.eval()
    with torch.no_grad():
        att_weights = final_full_model.get_attention_weights().numpy()

    sig_df = pd.DataFrame({"Gene": top_var_genes, "AttentionWeight": att_weights}).sort_values(
        "AttentionWeight", ascending=False
    )
    top30_genes = sig_df.head(30)["Gene"].tolist()
    sig_df.head(50).to_csv(os.path.join(RES_DIR, "top50_attention_signature.csv"), index=False)
    print("   Top 15 Signature Genes:", ", ".join(top30_genes[:15]))

    # Train final 30-gene model for deployment in Streamlit app
    X_30 = expr_labeled[top30_genes].values
    scaler_30 = StandardScaler()
    X_30_scaled = scaler_30.fit_transform(X_30)
    final_30_model = train_model(X_30_scaled, y, n_classes, epochs=150, l1_lambda=0.0)

    torch.save({
        "model_state": final_30_model.state_dict(),
        "genes": top30_genes,
        "classes": le.classes_.tolist(),
        "scaler_mean": scaler_30.mean_.tolist(),
        "scaler_scale": scaler_30.scale_.tolist(),
    }, os.path.join(MODEL_DIR, "gbm_30gene_attention.pt"))

    print("\n5. Comparing with Known Bernhard et al. (2025) Markers...")
    overlap = [g for g in KNOWN_MARKERS if g in top30_genes]
    print(f"   Known markers in Top-30: {overlap} ({len(overlap)}/{len(KNOWN_MARKERS)})")

    print("\n6. Computing Subtype-Specific CRISPR Therapeutic Vulnerabilities...")
    crispr_labeled_ids = crispr_all.index.intersection(meta_labeled.index)
    crispr_sub = crispr_all.loc[crispr_labeled_ids].copy()
    crispr_sub["Subtype"] = meta_labeled.loc[crispr_labeled_ids, "Subtype"]
    mean_crispr = crispr_sub.groupby("Subtype").mean()
    # Find top 5 most essential genes (lowest Chronos score) per subtype
    vuln_rows = []
    for st in mean_crispr.index:
        top_deps = mean_crispr.loc[st].nsmallest(5)
        for gene, score in top_deps.items():
            vuln_rows.append({"Subtype": st, "Gene": gene, "MeanChronosScore": round(float(score), 4)})
    vuln_df = pd.DataFrame(vuln_rows)
    vuln_df.to_csv(os.path.join(RES_DIR, "subtype_crispr_vulnerabilities.csv"), index=False)

    metrics = {
        "n_labeled_lines": int(len(y)),
        "n_classes": int(n_classes),
        "classes": le.classes_.tolist(),
        "full_2000gene_loocv_acc": round(float(acc_full), 4),
        "full_2000gene_loocv_f1": round(float(f1_full), 4),
        "panel_30gene_loocv_acc": round(float(acc_30), 4),
        "panel_30gene_loocv_f1": round(float(f1_30), 4),
        "top30_genes": top30_genes,
        "known_markers_overlap": overlap,
    }
    with open(os.path.join(RES_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("\nTraining & evaluation complete! Results saved to results/ and models/.")


if __name__ == "__main__":
    main()
