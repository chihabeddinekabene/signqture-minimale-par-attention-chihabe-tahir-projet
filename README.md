# GBM Minimal-Signature Attention Classifier (PoC)

Proof of Concept for classifying **Glioblastoma (GBM)** into the **7 cellular subtypes** (`CL-A`, `CL-B`, `CL-C`, `MES`, `NL`, `PN`, `PN-L`) from Bernhard et al. (2025) (*"A coregulatory influence map of glioblastoma heterogeneity and plasticity"*, `gbm.cregmap.com`) using **DepMap 24Q4** RNA-seq expression and CRISPR dependency data.

## Project Structure
- `src/prepare_data.py`: Integrates `ccleRMO.rda` (GBM-cRegMap) with DepMap 24Q4 (`Model.csv`, `OmicsExpressionProteinCodingGenesTPMLogp1.csv`, `CRISPRGeneEffect.csv`).
- `src/train_attention.py`: Trains an Attention-Gated PyTorch classifier, evaluates via Leave-One-Out CV, extracts a 30-gene minimal NGS panel, and maps subtype-specific CRISPR vulnerabilities.
- `app.py`: Interactive Streamlit dashboard for clinicians/researchers.
- `TECHNICAL_NOTE.md`: Complete 5–6 page technical report.

## Setup & Reproduction
```bash
pip install -r requirements.txt
python src/prepare_data.py
python src/train_attention.py
streamlit run app.py
```
