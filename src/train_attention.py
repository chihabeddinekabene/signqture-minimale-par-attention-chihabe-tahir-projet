"""
Attention-Gated Deep Learning Classifier for Minimal GBM Gene Signature Discovery.
100% Fold-Safe Nested LOOCV:
  - Top-2,000 variable gene filtering is performed strictly inside each training fold.
  - Top-30 attention gene selection is performed strictly inside each training fold.
  - Compares against Majority-Class and LogisticRegression baselines.
  - Reports per-subtype precision, recall, F1, and confusion matrix.
"""
import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import LeaveOneOut
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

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


def evaluate_nested_loocv(X_all, y, n_classes, n_var=2000, k_top=30, epochs_full=100, epochs_compact=120, l1_lambda=5e-4):
    """100% Leakage-Free Nested LOOCV: variance filtering + Top-K selection inside each fold."""
    loo = LeaveOneOut()
    preds_full = np.zeros_like(y)
    preds_compact = np.zeros_like(y)
    preds_logreg = np.zeros_like(y)

    # Fixed global majority-class baseline (always predicting the largest class: PN, 14/42)
    vals_all, counts_all = np.unique(y, return_counts=True)
    majority_class = vals_all[np.argmax(counts_all)]
    preds_majority = np.full_like(y, majority_class)

    for train_idx, test_idx in loo.split(X_all):
        X_tr_raw, X_te_raw = X_all[train_idx], X_all[test_idx]
        y_tr = y[train_idx]

        # 1. Variance filtering strictly on training fold
        var_idx = np.argsort(np.var(X_tr_raw, axis=0))[::-1][:n_var]
        scaler_f = StandardScaler()
        X_tr_f = scaler_f.fit_transform(X_tr_raw[:, var_idx])
        X_te_f = scaler_f.transform(X_te_raw[:, var_idx])

        # Standard LogisticRegression baseline
        clf_lr = LogisticRegression(max_iter=1000, random_state=SEED)
        clf_lr.fit(X_tr_f, y_tr)
        preds_logreg[test_idx[0]] = clf_lr.predict(X_te_f)[0]

        # 2. Train 2,000-gene attention model on training fold
        model_f = train_model(X_tr_f, y_tr, n_classes, epochs=epochs_full, l1_lambda=l1_lambda)
        model_f.eval()
        with torch.no_grad():
            preds_full[test_idx[0]] = model_f(torch.tensor(X_te_f, dtype=torch.float32)).argmax(dim=1).item()
            att_w = model_f.get_attention_weights().numpy()

        # 3. Select Top-K genes strictly from this fold's training model
        top_idx = np.argsort(att_w)[::-1][:k_top]
        X_tr_k = X_tr_f[:, top_idx]
        X_te_k = X_te_f[:, top_idx]

        # 4. Train compact K-gene model on training fold & evaluate on held-out sample
        model_k = train_model(X_tr_k, y_tr, n_classes, epochs=epochs_compact, l1_lambda=0.0)
        model_k.eval()
        with torch.no_grad():
            preds_compact[test_idx[0]] = model_k(torch.tensor(X_te_k, dtype=torch.float32)).argmax(dim=1).item()

    return preds_full, preds_compact, preds_logreg, preds_majority


def main():
    print("1. Loading processed GBM datasets...")
    meta = pd.read_csv(os.path.join(PROC_DIR, "gbm_metadata.csv"))
    expr_labeled = pd.read_csv(os.path.join(PROC_DIR, "gbm_expression_labeled.csv"), index_col=0)
    crispr_all = pd.read_csv(os.path.join(PROC_DIR, "gbm_crispr_all_depmap.csv"), index_col=0)

    meta_labeled = meta.dropna(subset=["Subtype"]).set_index("ModelID").loc[expr_labeled.index]
    le = LabelEncoder()
    y = le.fit_transform(meta_labeled["Subtype"].values)
    n_classes = len(le.classes_)
    all_genes = expr_labeled.columns.tolist()
    X_all = expr_labeled.values

    print(f"   Dataset: {X_all.shape[0]} cell lines, {X_all.shape[1]} genes, {n_classes} subtypes: {list(le.classes_)}")

    print("\n2. Running 100% Fold-Safe Nested LOOCV (variance filter + Top-30 inside each fold)...")
    preds_full, preds_30, preds_lr, preds_maj = evaluate_nested_loocv(
        X_all, y, n_classes, n_var=2000, k_top=30, epochs_full=100, epochs_compact=120, l1_lambda=5e-4
    )

    acc_full = accuracy_score(y, preds_full)
    f1_full = f1_score(y, preds_full, average="macro", zero_division=0)
    acc_30 = accuracy_score(y, preds_30)
    f1_30 = f1_score(y, preds_30, average="macro", zero_division=0)
    acc_lr = accuracy_score(y, preds_lr)
    f1_lr = f1_score(y, preds_lr, average="macro", zero_division=0)
    acc_maj = accuracy_score(y, preds_maj)
    f1_maj = f1_score(y, preds_maj, average="macro", zero_division=0)

    print(f"   Majority Baseline   -> Acc: {acc_maj:.4f} | Macro-F1: {f1_maj:.4f}")
    print(f"   LogisticRegression  -> Acc: {acc_lr:.4f} | Macro-F1: {f1_lr:.4f}")
    print(f"   Full Attention (2k) -> Acc: {acc_full:.4f} | Macro-F1: {f1_full:.4f}")
    print(f"   30-Gene Panel       -> Acc: {acc_30:.4f} | Macro-F1: {f1_30:.4f}")

    # Per-subtype report & confusion matrix for 30-gene panel
    cls_report = classification_report(y, preds_30, target_names=le.classes_, output_dict=True, zero_division=0)
    cm = confusion_matrix(y, preds_30)
    cm_df = pd.DataFrame(cm, index=le.classes_, columns=le.classes_)
    cm_df.to_csv(os.path.join(RES_DIR, "confusion_matrix_30gene.csv"))

    print("\n3. Training Final Deployment Model (all 42 lines) & Extracting Top-30 Signature...")
    var_idx_final = np.argsort(np.var(X_all, axis=0))[::-1][:2000]
    top_var_genes = [all_genes[i] for i in var_idx_final]
    scaler_full = StandardScaler()
    X_full_scaled = scaler_full.fit_transform(X_all[:, var_idx_final])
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

    overlap = [g for g in KNOWN_MARKERS if g in top30_genes]
    print(f"   Known markers in Top-30: {overlap} ({len(overlap)}/{len(KNOWN_MARKERS)})")

    print("\n4. Computing Candidate Subtype-Specific CRISPR Dependencies...")
    crispr_labeled_ids = crispr_all.index.intersection(meta_labeled.index)
    crispr_sub = crispr_all.loc[crispr_labeled_ids].copy()
    crispr_sub["Subtype"] = meta_labeled.loc[crispr_labeled_ids, "Subtype"]
    mean_crispr = crispr_sub.groupby("Subtype").mean()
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
        "majority_baseline_acc": round(float(acc_maj), 4),
        "majority_baseline_f1": round(float(f1_maj), 4),
        "logreg_baseline_acc": round(float(acc_lr), 4),
        "logreg_baseline_f1": round(float(f1_lr), 4),
        "full_2000gene_loocv_acc": round(float(acc_full), 4),
        "full_2000gene_loocv_f1": round(float(f1_full), 4),
        "panel_30gene_loocv_acc": round(float(acc_30), 4),
        "panel_30gene_loocv_f1": round(float(f1_30), 4),
        "per_subtype_report": cls_report,
        "top30_genes": top30_genes,
        "known_markers_overlap": overlap,
    }
    with open(os.path.join(RES_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("\nTraining & evaluation complete! All artifacts synchronized.")


if __name__ == "__main__":
    main()
