"""
Data Integration Script for GBM Project
Cross-references GBM-cRegMap (Bernhard et al., 2025) subtype labels with DepMap 24Q4
(Model.csv, OmicsExpressionProteinCodingGenesTPMLogp1.csv, CRISPRGeneEffect.csv).
"""
import os
import rdata
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DEPMAP_DIR = os.path.join(DATA_DIR, "depmap")
CREGMAP_RDA = os.path.join(DATA_DIR, "gbm-cregmap-main", "GBMcRegMap", "data", "ccleRMO.rda")
OUT_DIR = os.path.join(DATA_DIR, "processed")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    print("1. Loading GBM-cRegMap ccleRMO.rda...")
    rda_data = rdata.read_rda(CREGMAP_RDA)
    ccle_rmo = rda_data["ccleRMO"]

    cell_names = list(ccle_rmo.classificationInfluence1_table.coords["dim_0"].values)
    subtypes = list(ccle_rmo.classificationInfluence1)
    confidences = list(ccle_rmo.classificationInfluence1_table.values)

    cregmap_df = pd.DataFrame({
        "StrippedCellLineName": cell_names,
        "Subtype": subtypes,
        "SubtypeConfidence": confidences,
    })
    print(f"   Loaded {len(cregmap_df)} labeled cell lines from GBM-cRegMap.")
    print("   Subtype distribution:\n", cregmap_df["Subtype"].value_counts().to_string())

    print("\n2. Loading DepMap 24Q4 Model.csv...")
    model_df = pd.read_csv(os.path.join(DEPMAP_DIR, "Model.csv"))
    gbm_models = model_df[
        model_df["OncotreePrimaryDisease"].astype(str).str.contains("Glioblastoma", case=False, na=False)
        | model_df["OncotreeSubtype"].astype(str).str.contains("Glioblastoma", case=False, na=False)
        | model_df["StrippedCellLineName"].isin(cregmap_df["StrippedCellLineName"])
    ].copy()

    # Merge cRegMap labels onto DepMap models
    merged_meta = gbm_models.merge(cregmap_df, on="StrippedCellLineName", how="left")
    merged_meta.to_csv(os.path.join(OUT_DIR, "gbm_metadata.csv"), index=False)
    labeled_ids = set(merged_meta.dropna(subset=["Subtype"])["ModelID"])
    all_gbm_ids = set(merged_meta["ModelID"])
    print(f"   Matched {len(labeled_ids)} labeled GBM models and {len(all_gbm_ids)} total GBM models in DepMap.")

    print("\n3. Filtering DepMap OmicsExpressionProteinCodingGenesTPMLogp1.csv...")
    expr_df = pd.read_csv(os.path.join(DEPMAP_DIR, "OmicsExpressionProteinCodingGenesTPMLogp1.csv"), index_col=0)
    expr_gbm = expr_df.loc[expr_df.index.intersection(all_gbm_ids)].copy()
    # Clean gene column names from "GENE (ENTREZ)" to "GENE"
    expr_gbm.columns = [c.split(" (")[0] for c in expr_gbm.columns]
    expr_gbm.to_csv(os.path.join(OUT_DIR, "gbm_expression_all_depmap.csv"))

    expr_labeled = expr_gbm.loc[expr_gbm.index.intersection(labeled_ids)].copy()
    expr_labeled.to_csv(os.path.join(OUT_DIR, "gbm_expression_labeled.csv"))
    print(f"   Saved expression: {expr_labeled.shape[0]} labeled, {expr_gbm.shape[0]} total GBM lines, {expr_gbm.shape[1]} genes.")

    print("\n4. Filtering DepMap CRISPRGeneEffect.csv...")
    crispr_df = pd.read_csv(os.path.join(DEPMAP_DIR, "CRISPRGeneEffect.csv"), index_col=0)
    crispr_gbm = crispr_df.loc[crispr_df.index.intersection(all_gbm_ids)].copy()
    crispr_gbm.columns = [c.split(" (")[0] for c in crispr_gbm.columns]
    crispr_gbm.to_csv(os.path.join(OUT_DIR, "gbm_crispr_all_depmap.csv"))
    print(f"   Saved CRISPR GeneEffect: {crispr_gbm.shape[0]} GBM lines, {crispr_gbm.shape[1]} genes.")
    print("\nData preparation complete!")


if __name__ == "__main__":
    main()
