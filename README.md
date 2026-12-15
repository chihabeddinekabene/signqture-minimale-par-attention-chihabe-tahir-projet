# GBM Minimal-Signature Attention Classifier (PoC)

Proof of Concept for classifying **Glioblastoma (GBM)** into the **7 cellular subtypes** (`CL-A`, `CL-B`, `CL-C`, `MES`, `NL`, `PN`, `PN-L`) from Bernhard et al. (2025) (*"A coregulatory influence map of glioblastoma heterogeneity and plasticity"*, `gbm.cregmap.com`) using **DepMap 24Q4** RNA-seq expression and CRISPR dependency data.

## Project Structure
- `src/prepare_data.py`: Integrates `ccleRMO.rda` (GBM-cRegMap) with DepMap 24Q4 (`Model.csv`, `OmicsExpressionProteinCodingGenesTPMLogp1.csv`, `CRISPRGeneEffect.csv`).
- `src/train_attention.py`: Trains an Attention-Gated PyTorch classifier, evaluates via Leave-One-Out CV, extracts a 30-gene minimal NGS panel, and maps subtype-specific CRISPR vulnerabilities.
- `app.py`: Interactive Streamlit dashboard for clinicians/researchers.
- `TECHNICAL_NOTE.md`: Complete 5–6 page technical report.

## Setup & Reproduction
The repository already includes the processed tables in `data/processed/`, so you can train the model or launch the dashboard immediately:
```bash
pip install -r requirements.txt
python src/train_attention.py
streamlit run app.py
```

### Reproducing `data/processed/` from Raw Inputs (Optional)
If you want to re-run `python src/prepare_data.py` from scratch, download the raw datasets first:
1. **DepMap 24Q4 Public** (Figshare+ `doi:10.25452/figshare.plus.27993248`): download `Model.csv`, `OmicsExpressionProteinCodingGenesTPMLogp1.csv`, and `CRISPRGeneEffect.csv` into `data/depmap/`.
2. **GBM-cRegMap** (`https://github.com/i3bionet/gbm-cregmap`): clone or extract into `data/gbm-cregmap-main/`.
3. Run `python src/prepare_data.py`.
