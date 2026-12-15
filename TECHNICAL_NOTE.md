# Technical Note — Signature Minimale par Attention pour la Classification des Sous-Types du Glioblastome (GBM)

**Auteur :** Chef de Produit IA — Prototype de Recherche (PoC)  
**Date :** Décembre 2026  

---

## 1. Le Besoin Clinique & Cas d'Usage

Le glioblastome (GBM) est la tumeur cérébrale primaire la plus agressive chez l'adulte, caractérisée par une hétérogénéité intra-tumorale et une plasticité cellulaire majeures. L'étude de référence de **Bernhard et al. (2025)** (*« A coregulatory influence map of glioblastoma heterogeneity and plasticity »*, `gbm.cregmap.com`) a cartographié cette complexité en identifiant **7 sous-types cellulaires** (`CL-A`, `CL-B`, `CL-C`, `MES`, `NL`, `PN`, `PN-L` dans `ccleRMO.rda`) et des réseaux de régulateurs clés (`PAX8`, `NKX2-5`, `OLIG2`, `CD44`).

**Cas d'usage & utilisateur cible :**  
Le séquençage du transcriptome complet (~20 000 gènes) étant coûteux en routine, ce prototype vise à aider les **chercheurs en neuro-oncologie** à explorer si un **panel NGS ciblé de 30 gènes** peut classifier les 7 sous-types sur des lignées cellulaires DepMap et prioriser des **dépendances CRISPR candidates** par sous-type.

---

## 2. Stratégie Data & Architecture IA

### 2.1. Sources, Appariement et Prétraitement
Nous avons utilisé exclusivement les données réelles suivantes :
- **GBM-cRegMap (`ccleRMO.rda`, `i3bionet/gbm-cregmap`) :** 42 lignées cellulaires GBM labellisées (`PN`: 14, `CL-C`: 13, `MES`: 5, `CL-A`: 4, `CL-B`: 3, `PN-L`: 2, `NL`: 1).
- **DepMap 24Q4 Public (`doi:10.25452/figshare.plus.27993248`) :**
  - `Model.csv` : 73 modèles GBM identifiés, dont les **42 lignées labellisées** appariées à 100 % via `StrippedCellLineName` / `ModelID`.
  - `OmicsExpressionProteinCodingGenesTPMLogp1.csv` : 60 lignées GBM × **19 193 gènes** ($\log_2(\text{TPM}+1)$). Les lignées sans expression (13/73) ont été exclues.
  - `CRISPRGeneEffect.csv` : 56 lignées GBM × 17 916 gènes (scores Chronos).

### 2.2. Pipeline & Architecture (`AttentionGeneClassifier`)
Le pipeline réduit l'espace de **19 193 gènes → 2 000 gènes les plus variables** (filtrés *à l'intérieur* de chaque pli d'entraînement) **→ 30 gènes** via une porte d'attention $\alpha_g = \sigma(w_g) \in [0, 1]$ régularisée par $L_1$ ($\lambda \sum_g |\alpha_g|$) :

```mermaid
flowchart LR
    RAW["DepMap 24Q4 + ccleRMO.rda<br/>(42 lignées, 19 193 gènes)"] --> FOLD["Par pli LOOCV (41 train / 1 test)<br/>Top 2 000 gènes variables + StandardScaler"]
    FOLD --> ATT["AttentionGeneClassifier<br/>α_g = σ(w_g) + L1 → MLP (64 → 7)"]
    ATT --> TOP30["Sélection Top-30 Gènes<br/>(dans le pli train uniquement)"]
    TOP30 --> EVAL["Ré-entraînement Panel 30 Gènes<br/>& Évaluation sur l'échantillon exclu"]
    EVAL --> CRISPR["Croisement CRISPRGeneEffect<br/>(dépendances candidates par sous-type)"]
```

---

## 3. Audit, Biais et Limites (Résultats Exploratoires)

### 3.1. Validation Imbriquée Sans Fuite (Nested LOOCV) & Baselines
Pour éviter toute fuite de données (*data leakage*), le filtrage des 2 000 gènes variables, la normalisation et la sélection des 30 gènes ont été exécutés **strictement à l'intérieur de chacun des 42 plis LOOCV** :

| Modèle / Baseline (Nested LOOCV, $N=42$) | Accuracy | Macro-F1 |
| :--- | :---: | :---: |
| **Baseline Classe Majoritaire Globale** (prédiction fixe `PN`, 14/42) | **0.3333** | **0.0714** |
| **Régression Logistique** (2 000 gènes par pli) | **0.4048** | **0.1990** |
| **Attention Complet** (2 000 gènes par pli) | **0.3333** | **0.1684** |
| **Panel Minimal Attention (30 gènes par pli)** | **0.3333** | **0.1340** |

**Analyse critique :** L'accuracy du panel de 30 gènes (`0.3333`) est **identique à celle de la baseline classe majoritaire (`PN`, 14/42)**, et nettement inférieure à la régression logistique standard sur 2 000 gènes (`0.4048` Accuracy / `0.1990` Macro-F1). Le panel compact améliore le Macro-F1 par rapport à la classe majoritaire (`0.1340` vs `0.0714`) en capturant partiellement `CL-C`, mais perd en performance par rapport au modèle à 2 000 gènes (`0.1684`) et à la régression logistique. Ces résultats sont donc **strictement exploratoires**.

### 3.2. Performance par Sous-Type & Matrice de Confusion (Panel 30 Gènes)
| Sous-type | Support | Précision | Rappel | F1-score |
| :--- | :---: | :---: | :---: | :---: |
| `PN` | 14 | 0.529 | 0.643 | 0.581 |
| `CL-C` | 13 | 0.333 | 0.385 | 0.357 |
| `MES` | 5 | 0.000 | 0.000 | 0.000 |
| `CL-A` | 4 | 0.000 | 0.000 | 0.000 |
| `CL-B` | 3 | 0.000 | 0.000 | 0.000 |
| `PN-L` | 2 | 0.000 | 0.000 | 0.000 |
| `NL` | 1 | 0.000 | 0.000 | 0.000 |

Le modèle ne prédit correctement que les deux classes majoritaires (`PN`: 9/14, `CL-C`: 5/13) et échoue sur les 5 sous-types minoritaires (`F1 = 0.000`).

### 3.3. Comparaison avec les Marqueurs de Bernhard et al. (2025)
Les 15 premiers gènes du modèle final (entraîné sur les 42 lignées) sont : `CD36`, `PASD1`, `EBF4`, `ARMH4`, `MT1F`, `SUSD2`, `COL5A1`, `C1QTNF5`, `BDH1`, `PLPP2`, `SLC39A4`, `TIAM1`, `MACROH2A2`, `FILIP1L`, `HBEGF`.  
Aucun des 10 marqueurs canoniques (`OLIG2`, `CD44`, `PAX8`, `NKX2-5`, `SOX2`, `EGFR`, `PDGFRA`, `TP53`, `NF1`, `IDH1`) ne figure dans le Top-30 (`0/10`). Les poids d'attention $\alpha_g$ classent des gènes candidats corrélés à la variance d'expression dans ce petit échantillon, et **ne constituent pas une preuve de causalité biologique**.

### 3.4. Limites Biologiques & Dépendances CRISPR
- **Passage *in vitro* → patient :** Absence de microenvironnement tumoral (TME), taille d'échantillon très faible ($N=42$), et probabilités softmax **non calibrées**.
- **CRISPR :** Les gènes à faible score Chronos (`results/subtype_crispr_vulnerabilities.csv`) sont des **dépendances candidates** pour la recherche préclinique (pouvant refléter des gènes pan-essentiels) et non des traitements validés.

---

## 4. Conclusion Clinique (Go / No-Go)

**Décision : NO-GO pour tout usage diagnostique clinique ; GO uniquement comme prototype exploratoire R&D.**  
**Prochaines étapes :** (1) Intégrer les scores d'influence co-régulatrice (RMO), (2) valider sur cohortes patients (TCGA-GBM / *single-cell*), (3) calibrer les probabilités avant toute évaluation clinique.

---

## 5. Références
- Bernhard et al. (2025), *A coregulatory influence map of glioblastoma heterogeneity and plasticity*, `https://gbm.cregmap.com` / `https://github.com/i3bionet/gbm-cregmap`.
- DepMap 24Q4 Public, Broad Institute, Figshare+ `doi:10.25452/figshare.plus.27993248`.
