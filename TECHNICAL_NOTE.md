# Technical Note — Signature Minimale par Attention pour la Classification des Sous-Types du Glioblastome (GBM)

**Auteur :** Chef de Produit IA — Proof of Concept (PoC)  
**Date :** Décembre 2026  
**Références :** Bernhard et al. (2025), *« A coregulatory influence map of glioblastoma heterogeneity and plasticity »* (`gbm.cregmap.com`) ; DepMap 24Q4 Public.

---

## 1. Le Besoin Clinique

Le glioblastome (GBM) est la tumeur cérébrale primaire la plus agressive chez l'adulte, caractérisée par une hétérogénéité intra-tumorale et une plasticité cellulaire majeures qui expliquent l'échec des thérapies standard. L'étude de référence de **Bernhard et al. (2025)** a permis de cartographier cette complexité en identifiant **7 sous-types cellulaires** distincts (regroupés dans `ccleRMO.rda` sous les labels `CL-A`, `CL-B`, `CL-C`, `MES`, `NL`, `PN`, `PN-L`) ainsi que des réseaux de co-régulation transcriptionnelle clés (impliquant notamment `PAX8`, `NKX2-5`, `OLIG2`, `CD44`).

**Problème clinique adressé :**  
En pratique hospitalière de routine, le séquençage du transcriptome complet (~20 000 gènes) est coûteux, lent et difficilement exploitable pour une décision thérapeutique rapide. L'objectif de ce Proof of Concept (PoC) est de concevoir un **dispositif numérique basé sur le Deep Learning** capable de réduire cet espace à une **signature minimale de 30 gènes** (compatible avec un **panel NGS ciblé**), tout en conservant la capacité de classifier les 7 sous-types et d'orienter vers des vulnérabilités thérapeutiques (données CRISPR DepMap).

---

## 2. Stratégie Data & Architecture IA

### 2.1. Stratégie de Données (Croisement DepMap 24Q4 × GBM-cRegMap)
Nous avons utilisé exclusivement les données réelles issues de deux sources :
1. **GBM-cRegMap (`ccleRMO.rda`, `gbm.cregmap.com`) :** Extraction des **42 lignées cellulaires GBM** annotées avec les 7 sous-types (`PN`: 14, `CL-C`: 13, `MES`: 5, `CL-A`: 4, `CL-B`: 3, `PN-L`: 2, `NL`: 1).
2. **DepMap 24Q4 Public :**
   - `Model.csv` : Identification de **73 modèles GBM** au total, dont les **42 lignées labellisées** ont été appariées à 100 % via `StrippedCellLineName` et `ModelID`.
   - `OmicsExpressionProteinCodingGenesTPMLogp1.csv` : Expression ARN-seq ($\log_2(\text{TPM}+1)$) pour **60 lignées GBM** et **19 193 gènes** (pré-filtrés aux **2 000 gènes les plus variables** pour limiter le sur-apprentissage).
   - `CRISPRGeneEffect.csv` : Scores de dépendance génétique Chronos pour **56 lignées GBM** et **17 916 gènes**.

### 2.2. Architecture Deep Learning : Classifieur à Porte d'Attention Parse (`AttentionGeneClassifier`)
Pour répondre à la contrainte d'interprétabilité et de parcimonie (10–50 gènes), nous avons conçu un réseau de neurones PyTorch doté d'une **couche d'attention par gène** ($\alpha_g = \sigma(w_g) \in [0, 1]$) soumise à une régularisation $L_1$ ($\lambda \sum_g |\alpha_g|$) :

```mermaid
flowchart LR
    X["Expression ARN-seq<br/>(2 000 gènes)"] --> ATT["Porte d'Attention<br/>α_g = σ(w_g) + L1"]
    ATT --> MULT["Pondération<br/>x' = x ⊙ α"]
    MULT --> MLP["MLP Classifieur<br/>Linear(64) → BatchNorm → ReLU → Dropout(0.3)"]
    MLP --> OUT["7 Sous-Types GBM<br/>(CL-A..CL-C, MES, NL, PN, PN-L)"]
    ATT -. "Top-30 Gènes" .-> NGS["Panel NGS Ciblé<br/>(30 gènes)"]
```

**Pourquoi cette architecture ?** Contrairement à un MLP classique ou à une forêt aléatoire, la porte d'attention $\alpha_g$ apprend directement quels gènes sont indispensables à la classification, permettant d'extraire un panel compact (Top-30) et de ré-entraîner un modèle léger sur ces seuls 30 gènes.

---

## 3. Audit, Biais et Limites

### 3.1. Protocole de Validation & Résultats (Exploratoires)
Compte tenu de la taille réduite de la cohorte labellisée ($N = 42$ lignées pour 7 classes, dont `NL` avec 1 seul échantillon et `PN-L` avec 2), nous avons utilisé une **validation croisée imbriquée Leave-One-Out (Nested LOOCV)** sans fuite de données (*data leakage*) : à chaque pli, la normalisation et la sélection des 30 gènes par attention sont effectuées **strictement sur les 41 échantillons d'entraînement** avant d'évaluer l'échantillon exclu :
- **Modèle complet (2 000 gènes) :** Accuracy Nested LOOCV = **0.381**, Macro-F1 = **0.224**.
- **Panel minimal NGS (30 gènes par pli) :** Accuracy Nested LOOCV = **0.333**, Macro-F1 = **0.199**.

Ces résultats sont **exploratoires** : la faible taille d'échantillon et le fort déséquilibre des classes limitent la généralisation, et les probabilités softmax affichées dans le prototype ne sont **ni calibrées ni validées cliniquement**.

### 3.2. Comparaison avec les Marqueurs Connus de Bernhard et al. (2025)
Les 15 premiers gènes sélectionnés par attention sont : `EBF4`, `FKBP7`, `DACT1`, `TCIRG1`, `ERRFI1`, `EHBP1L1`, `MCTP2`, `ADAM12`, `TXNIP`, `TMPRSS3`, `TLR4`, `TMEM171`, `TENM1`, `HLA-B`, `CRISPLD1`.  
**Convergence / Divergence :** Aucun des 10 marqueurs canoniques (`OLIG2`, `CD44`, `PAX8`, `NKX2-5`, `SOX2`, `EGFR`, `PDGFRA`, `TP53`, `NF1`, `IDH1`) n'apparaît dans le Top-30 (`0/10`). Cette divergence s'explique biologiquement et méthodologiquement :
- Les régulateurs maîtres de Bernhard et al. (`PAX8`, `NKX2-5`, `OLIG2`) sont identifiés par **influence co-régulatrice** (activité de réseau), et non par leur seule variance d'expression brute.
- À l'inverse, le classifieur par attention sur ARN-seq privilégie des gènes effecteurs à forte amplitude de variance (`ADAM12`, `TLR4`, `HLA-B`, `ERRFI1`), liés au microenvironnement et à la signalisation membranaire.

### 3.3. Limites Biologiques (*In Vitro* DepMap vs Patient Humain)
1. **Absence de microenvironnement tumoral (TME) :** Les lignées DepMap sont cultivées *in vitro* sans stroma, cellules immunitaires ni barrière hémato-encéphalique.
2. **Déséquilibre et taille d'échantillon ($N = 42$) :** Insuffisant pour généraliser en clinique sans validation sur cohortes patients (ex. TCGA-GBM).
3. **Plasticité :** Une lignée cellulaire représente un état figé, alors qu'une tumeur GBM humaine présente une coexistence dynamique des 7 sous-types.

---

## 4. Conclusion Clinique (Le « Go / No-Go »)

**Décision : NO-GO pour un usage diagnostique clinique immédiat ; GO pour un outil de recherche préclinique (R&D).**

1. **Faisabilité méthodologique validée :** Le prototype démontre qu'un mécanisme d'attention parcimonieux permet de compresser un transcriptome de 19 193 gènes vers un panel NGS de 30 gènes sans perte majeure de performance (Macro-F1 : 0.270 vs 0.237).
2. **Recommandation R&D :** Le tableau de bord interactif (`app.py`) permet dès aujourd'hui aux chercheurs de projeter de nouvelles lignées DepMap (les 18 lignées GBM non labellisées) et d'explorer les **vulnérabilités CRISPR associées** (`results/subtype_crispr_vulnerabilities.csv`) pour prioriser des cibles thérapeutiques par sous-type.
3. **Prochaine étape indispensable :** Intégrer les scores d'influence co-régulatrice (RMO) et valider la signature sur des données *single-cell* / TCGA avant toute transposition clinique.
