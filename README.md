# Cancer Classification Using Gene Expression Data

Machine-learning methods for cancer classification on high-dimensional gene-expression data, covering exploration, preprocessing, feature selection, dimensionality reduction, model comparison, evaluation, and gene-level interpretation.

## Table of Contents

1. [Project at a Glance](#project-at-a-glance)
2. [Stage 1: Pan-Cancer Classification](#stage-1-pan-cancer-classification)
3. [Stage 2: TCGA-BRCA Subtype Classification](#stage-2-tcga-brca-subtype-classification)
4. [Stage Comparison](#stage-comparison)
5. [Limitations](#limitations)
6. [Repository and Setup](#repository-and-setup)
7. [Reproducibility](#reproducibility)

---

## Project at a Glance

| | Stage 1 | Stage 2 |
|---|---|---|
| **Task** | Predict cancer type (5 classes) | Predict PAM50 subtype within breast cancer (5 classes) |
| **Dataset** | TCGA Pan-Cancer (TCGA-PANCAN-HiSeq, UCI) | TCGA-BRCA |
| **Notebook** | `notebooks/Stage_A.ipynb` | `notebooks/Stage_B.ipynb` |
| **Samples** | 801 | 844 |
| **Gene features** | 20,531 | 20,530 |
| **Selected candidate** | Linear SVM | Balanced Logistic Regression (300 ANOVA genes) |
| **CV Macro F1** | 1.0000 | 0.8709 (repeated CV) |
| **Held-out test Macro F1** | 1.0000 | 0.8289 (SVM500) |

---

# Stage 1: Pan-Cancer Classification

**Objective:** predict the cancer type of each sample from its gene-expression profile.

## 1.1 Data

| Label | Cancer type | Samples |
|---|---|---:|
| BRCA | Breast invasive carcinoma | 300 |
| KIRC | Kidney renal clear cell carcinoma | 146 |
| LUAD | Lung adenocarcinoma | 141 |
| PRAD | Prostate adenocarcinoma | 136 |
| COAD | Colon adenocarcinoma | 78 |
| **Total** | | **801** |

| Dataset property | Value |
|---|---:|
| Samples | 801 |
| Gene-expression features | 20,531 |
| Cancer classes | 5 |
| Missing values (expression / labels) | 0 / 0 |
| Duplicate sample IDs | 0 |

The original expression file has 20,532 columns (one sample-ID column plus 20,531 genes). The sample ID is removed before training.

## 1.2 Preprocessing and Split

- Checked missing values, duplicate IDs, numeric data types, and matching sample IDs.
- Removed the sample-identifier column.
- Identified 267 zero-variance genes during exploration.
- Applied a stratified 80:20 train-test split (seed `42`), preserving class distribution.

| Split | Samples | Features |
|---|---:|---:|
| Training | 640 | 20,531 |
| Test | 161 | 20,531 |
| **Total** | **801** | |

## 1.3 Feature Selection and Dimensionality Reduction

Variance-based selection, ANOVA, L1-based selection, and PCA were compared. Preprocessing and selection were built into pipelines for cross-validation.

| Method | Best configuration | Mean CV Macro F1 |
|---|---|---:|
| Variance selection | 500 genes | **1.0000** |
| PCA | 20 components | **1.0000** |
| L1 selection | Alpha = 0.01 | 0.9987 |
| ANOVA selection | 50 genes | 0.9973 |

## 1.4 Classifier Comparison

| Rank | Classifier | Best configuration | Mean CV Macro F1 |
|---:|---|---|---:|
| 1 | **SVM** | Linear kernel, `C = 0.01` | **1.0000** |
| 2 | Logistic Regression | `C = 0.01` | 0.9987 |
| 3 | Random Forest | `max_depth = None`, 200 trees | 0.9987 |
| 4 | XGBoost | Learning rate 0.05, max depth 3, 200 estimators | 0.9887 |

**Selected SVM pipeline**

| Step | Configuration |
|---|---|
| Variance filtering | Remove zero-variance genes |
| Feature selection | ANOVA, 2,000 genes |
| Scaling | StandardScaler |
| Classifier | Linear SVM |
| Regularization | `C = 0.01` |

## 1.5 Held-Out Test Results

The selected SVM was fitted on the full training set and evaluated on the 161 test samples.

| Metric | Result |
|---|---:|
| Accuracy | **1.0000** |
| Macro F1 | **1.0000** |

| Class | Precision | Recall | F1 | Test samples |
|---|---:|---:|---:|---:|
| BRCA | 1.00 | 1.00 | 1.00 | 60 |
| COAD | 1.00 | 1.00 | 1.00 | 16 |
| KIRC | 1.00 | 1.00 | 1.00 | 30 |
| LUAD | 1.00 | 1.00 | 1.00 | 28 |
| PRAD | 1.00 | 1.00 | 1.00 | 27 |

The confusion matrix has no misclassified test samples.

> **Note:** these results apply to this dataset and split. Perfect scores are not proof of generalization; independent external validation is needed.

## 1.6 Gene Importance

Genes were ranked by linear-SVM coefficient importance. Top-ranked dataset feature identifiers include `gene_7623`, `gene_11576`, `gene_10460`, `gene_11903`, and `gene_15895`. The notebook does not establish their biological gene symbols.

## 1.7 Outputs

Saved under `data/processed/`.

| File | Description |
|---|---|
| `stage_a_summary.csv` | Summary of main Stage 1 results |
| `feature_selection_comparison.csv` | Feature-selection comparison |
| `tuned_classifier_comparison.csv` | Tuned classifier comparison |
| `final_test_metrics.csv` | Final held-out test metrics |
| `final_classification_report.csv` | Per-class test metrics |
| `final_confusion_matrix.csv` | Test confusion matrix |
| `test_predictions.csv` | Actual and predicted test labels |
| `svm_gene_importance.csv` | SVM gene-importance ranking |
| `top_20_predictive_genes.csv` | Top 20 predictive features |
| `l1_selected_genes.csv` | L1-selected features |
| `pca_tuning_results.csv` | PCA tuning results |

---

# Stage 2: TCGA-BRCA Subtype Classification

**Objective:** predict the five PAM50 molecular subtypes from TCGA-BRCA RNA-seq data. **Target variable:** `PAM50Call_RNAseq`.

| PAM50 label | Molecular subtype |
|---|---|
| LumA | Luminal A |
| LumB | Luminal B |
| Basal | Basal-like |
| Her2 | HER2-enriched |
| Normal | Normal-like |

> Normal-like is a molecular subtype of primary breast tumours, not adjacent normal tissue.

## 2.1 Data

| Input file | Description |
|---|---|
| `HiSeqV2.gz` | Gene-expression matrix |
| `BRCA_clinicalMatrix` | Clinical and molecular subtype information |

| Dataset | Initial dimensions |
|---|---|
| Expression matrix | 20,530 genes × 1,218 samples (plus gene-name column) |
| Phenotype matrix | 1,247 records × 194 columns |

Records were matched by TCGA sample identifier. Only primary tumour samples (barcode suffix `-01`) with valid PAM50 labels were kept.

| PAM50 subtype | Samples |
|---|---:|
| Luminal A | 421 |
| Luminal B | 192 |
| Basal-like | 141 |
| HER2-enriched | 67 |
| Normal-like | 23 |
| **Total** | **844** |

The phenotype data initially had 119 `Normal` records. After restricting to primary tumours, 23 Normal-like samples remained. Adjacent normal tissue (`-11`) was excluded.

## 2.2 Preprocessing and Split

- Loaded and matched the expression and phenotype datasets.
- Retained primary tumour (`-01`) samples with valid labels.
- Checked missing and infinite values and examined the value distribution.
- Observed values ranged from 0 to about 20.98; no extra log transformation was applied.
- Applied a stratified 80:20 split (seed `42`).

| Split | Samples |
|---|---:|
| Training | 675 |
| Test | 169 |
| **Total** | **844** |

The test set was kept separate from model selection and cross-validation.

## 2.3 Methodology

Preprocessing and feature selection sit inside pipelines, so they are fitted within the cross-validation training folds.

| Feature method | Purpose |
|---|---|
| Variance-based selection | Select genes with higher expression variance |
| ANOVA F-test | Select genes associated with subtype differences |
| L1-based selection | Select features with sparse Logistic Regression |
| PCA | Explore lower-dimensional representations |
| PAM50 gene set | Build reference models from available PAM50 genes |

| Classifier | Configurations |
|---|---|
| Logistic Regression | L1 and L2 regularization |
| SVM | Linear and RBF kernels |
| Random Forest | Class-balanced |
| XGBoost | Sample-weighted |

Comparison used repeated stratified 5-fold CV with two repeats (10 splits), with Macro F1 as the primary metric.

## 2.4 Model Comparison

| Rank | Model | Feature selection | Genes | Repeated CV Macro F1 |
|---:|---|---|---:|---:|
| 1 | **PAM50-only SVM** | PAM50 genes | 48 | **0.8720** |
| 2 | **Balanced Logistic Regression** | ANOVA | 300 | **0.8709** |
| 3 | PAM50-only Logistic Regression | PAM50 genes | 48 | 0.8651 |
| 4 | Balanced RBF-SVM | ANOVA | 500 | 0.8650 |
| 5 | ANOVA + L1 Logistic Regression | ANOVA + L1 | 208 | 0.8539 |
| 6 | Balanced Random Forest | ANOVA | 500 | 0.8453 |
| 7 | Balanced XGBoost | ANOVA | 500 | 0.8389 |

The balanced Logistic Regression with 300 ANOVA genes (LR300) was kept as the main interpretable candidate; its score is close to the PAM50-only SVM baseline.

> **PAM50 baseline note:** PAM50-only models are reference baselines, not independent biological validation, because PAM50 genes are directly tied to the subtype definitions.

## 2.5 Evaluation

| Evaluation | Model | Features | Samples | Accuracy | Macro F1 |
|---|---|---|---:|---:|---:|
| 5-fold out-of-fold (training data) | Balanced Logistic Regression | 300 ANOVA genes | 675 | 0.91 | 0.8754 |
| Held-out test | Balanced RBF-SVM | 500 ANOVA genes | 169 | n/a | 0.8289 |

The OOF results use training samples only and are separate from the repeated-CV comparison.

| Bootstrap CI (held-out test) | Result |
|---|---:|
| Resamples | 2,000 |
| Test Macro F1 | 0.8289 |
| 95% confidence interval | 0.7120 to 0.9116 |

> **Important:** the test score belongs to the balanced RBF-SVM with 500 ANOVA genes, not to LR300. The test set was not reused to tune or compare any new model. It contains only five Normal-like samples, so the interval and class-specific estimates need cautious interpretation.

## 2.6 Gene Interpretation and Stability

LR300 was used for subtype-specific coefficient analysis.

| Analysis | Description |
|---|---|
| Coefficient ranking | Rank genes by subtype-specific coefficients |
| Coefficient heatmap | Visualize coefficients across PAM50 subtypes |
| Canonical gene examination | Inspect selected breast cancer-associated genes |
| Selection stability | Examine ANOVA gene selection across repeated CV folds |

| Stability measure | Genes |
|---|---:|
| Unique genes selected across 10 folds | 401 |
| Selected in at least 90% of folds | 236 |
| Selected in all 10 folds | 30 |

Selection frequency shows consistency across folds; it does not establish biological importance or causality.

## 2.7 Outputs

**Processed gene lists** (`data/processed/tcga_brca/`)

| File | Description |
|---|---|
| `anova_gene_stability.csv` | Gene-selection stability results |
| `anova_stable_genes_90_percent.csv` | Genes selected in at least 90% of folds |
| `anova_selected_300_genes.csv` | Final 300 ANOVA-selected genes |
| `anova_selected_500_genes.csv` | 500 ANOVA-selected genes |
| `anova_pam50_overlap.csv` | Overlap between ANOVA-selected and PAM50 genes |
| `anova_non_pam50_genes.csv` | Selected genes outside the PAM50 set |
| `top_20_genes_per_subtype.csv` | Top genes by subtype |

**Results and figures** (`results/tcga_brca/`)

| File | Description |
|---|---|
| `corrected_gene_coefficient_heatmap.png` | Subtype-specific coefficient heatmap |
| `model_comparison.csv` | Repeated-CV model comparison |
| `lr300_oof_predictions.csv` | LR300 out-of-fold predictions |
| `test_macro_f1_bootstrap_ci.csv` | Held-out test bootstrap confidence interval |
| `final_stage_b_summary.csv` | Consolidated Stage 2 results |

---

# Stage Comparison

| Aspect | Stage 1 | Stage 2 |
|---|---|---|
| Prediction task | Pan-cancer classification | Breast cancer subtype classification |
| Dataset | TCGA Pan-Cancer | TCGA-BRCA |
| Samples | 801 | 844 |
| Gene features | 20,531 | 20,530 |
| Classes | 5 cancer types | 5 PAM50 subtypes |
| Main candidate | Linear SVM | Balanced Logistic Regression |
| Main CV result | SVM Macro F1 = 1.0000 | LR300 repeated-CV Macro F1 = 0.8709 |
| Held-out test result | SVM Macro F1 = 1.0000 | SVM500 Macro F1 = 0.8289 |

---

# Limitations

| Area | Consideration |
|---|---|
| Dimensionality | Far more features than samples |
| Stage 1 scores | Perfect CV and test scores on the selected split; external validation is needed before claiming generalization |
| Stage 2 class size | Only 23 Normal-like primary tumours, five in the test set |
| Stage 2 uncertainty | Wide bootstrap confidence interval |
| PAM50 baselines | Reference only, as PAM50 genes relate to the labels |
| Interpretation | Selection frequency and coefficients do not establish causality |
| Validation | No independent external validation |

---

# Repository and Setup

## Project Structure

```text
Cancer-Classification-Gene-Expression/
│
├── data/
│   ├── raw/
│   │   ├── TCGA-PANCAN-HiSeq-801x20531/
│   │   └── tcga_brca/
│   │       ├── HiSeqV2.gz
│   │       └── BRCA_clinicalMatrix
│   │
│   └── processed/
│       ├── Stage 1 output files
│       └── tcga_brca/
│
├── notebooks/
│   ├── Stage_A.ipynb
│   └── Stage_B.ipynb
│
└── results/
    ├── figures/
    └── tcga_brca/
```

## Requirements

Python with NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, SciPy, XGBoost, and Jupyter.

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy xgboost jupyter
```

---

# Reproducibility

| Setting | Stage 1 | Stage 2 |
|---|---|---|
| Random seed | 42 | 42 |
| Train-test split | Stratified 80:20 | Stratified 80:20 |
| Cross-validation | Stratified 5-fold and repeated CV experiments | Repeated stratified 5-fold, 2 repeats |
| Primary metric | Macro F1 | Macro F1 |
| Feature-selection workflow | Pipeline-based | Pipeline-based |
| Held-out test usage | Final selected SVM evaluation | Original SVM500 evaluation; not reused for tuning |
