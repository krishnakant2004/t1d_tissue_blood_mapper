# Quick Reference: T1D Tissue-Blood Immune Mapping Project
## For B.Tech CSE Students

**Date:** February 2026  
**Main Document:** T1D_COMPLETE_STUDENT_GUIDE.md (66 KB, 2,084 lines)  
**Code Package:** t1d_tissue_blood_mapper.tar.gz (39 KB)

---

## 📋 Project Summary

**Goal:** Predict immune cell dysregulation in pancreatic lymph nodes (pLN) from peripheral blood (PBMC) samples in Type 1 Diabetes patients using machine learning.

**Clinical Impact:** Non-invasive disease monitoring through blood-based biomarkers.

---

## 🎯 Quick Start (3 Steps)

### 1. Installation (15 minutes)
```bash
# Extract package
tar -xzf t1d_tissue_blood_mapper.tar.gz
cd t1d_tissue_blood_mapper/

# Create environment
conda create -n t1d_mapper python=3.9
conda activate t1d_mapper

# Install dependencies
pip install -r requirements.txt

# Verify
python verify_installation.py
```

### 2. Test with Synthetic Data (30 minutes)
```bash
# Generate test data
python generate_synthetic_data.py

# Run pipeline
python main_pipeline.py --config config_synthetic.yaml
```

### 3. Run on Your Data (2-4 hours)
```bash
# Edit config.yaml with your data paths
nano config.yaml

# Run full pipeline
python main_pipeline.py --config config.yaml
```

---

## 📊 Expected Results

| **Metric** | **Target** | **Good Performance** |
|-----------|-----------|---------------------|
| Pearson r | > 0.5 | Strong correlation |
| R² | > 0.3 | Explains >30% variance |
| MAE | < 0.7 | Low prediction error |
| p-value | < 0.05 | Statistically significant |

---

## 🔬 5 Modeling Approaches (Choose Based on Your Data)

### 1. **Elastic Net Regression** (Baseline - START HERE)
- **Best for:** Small datasets (N=10-20 donors)
- **Time:** 1-2 days
- **Code:** `elastic_net_models.py`
- **Pros:** Simple, interpretable, works with small N
- **Cons:** Assumes linearity

### 2. **Module-Based Random Forest** (Recommended)
- **Best for:** Pathway-level interpretation
- **Time:** 3-5 days
- **Code:** `feature_engineering.py` + `elastic_net_models.py` (switch to RF)
- **Pros:** Uses Gene Modules (14, 6, 5), SHAP importance
- **Cons:** Needs module definitions

### 3. **scVI/scArches Transfer Learning** (Advanced)
- **Best for:** Batch correction, multi-tissue integration
- **Time:** 1 week
- **Code:** `scarches_training.py`
- **Pros:** Handles batch effects, state-of-the-art
- **Cons:** Requires GPU, complex

### 4. **B-GEX Bayesian Regression** (Gene-Level)
- **Best for:** Gene-level tissue prediction from blood
- **Time:** 3-5 days
- **Code:** External (https://github.com/xuwenjian85/B-GEX)
- **Pros:** Tissue-specific models, predictability rules
- **Cons:** Requires GTEx-like data

### 5. **MTM Multi-Task Learning** (Deep Learning)
- **Best for:** Predicting multiple tissues simultaneously
- **Time:** 1-2 weeks
- **Code:** External (https://github.com/yangence/MTM)
- **Pros:** Shared encoder, handles missing tissues
- **Cons:** Requires >50 donors, PyTorch

---

## 📚 Key Literature (Must Read)

### Core Papers
1. **Golden et al. (2025)** - pLN spatial transcriptomics, Modules 14/6/5
2. **Joglekar et al. (2025)** - miRNA risk score (AUC 0.78-0.81)
3. **Lotfollahi et al. (2021)** - scArches transfer learning  
   URL: https://www.nature.com/articles/s41587-021-01001-7
4. **Lopez et al. (2018)** - scVI deep generative model  
   URL: https://www.nature.com/articles/s41592-018-0229-2

### Methods Papers
5. **B-GEX (2020)** - Bayesian ridge regression  
   URL: https://academic.oup.com/bioinformatics/article/36/12/3788/5819142
6. **MTM (2023)** - Multi-task learning  
   URL: https://academic.oup.com/bioinformatics/article/39/6/btad363/7190366

### Review/Tutorial
7. **CCA spatial omics** - https://www.frontiersin.org/journals/molecular-biosciences/articles/10.3389/fmolb.2026.1758948/pdf
8. **sTPLS multi-modal** - https://academic.oup.com/bib/article/26/2/bbaf195/8120242

**Full literature list:** See Section 6 in main guide (20+ papers with URLs)

---

## 🛠️ Essential Python Tools

### Single-Cell Analysis
- **Scanpy** (https://scanpy.readthedocs.io/) - Preprocessing, clustering, visualization
- **scvi-tools** (https://docs.scvi-tools.org/) - scVI, scANVI, totalVI deep models
- **scArches** (https://docs.scarches.org/) - Transfer learning

### Cell-Type Annotation
- **CellTypist** (https://www.celltypist.org/) - Automated annotation

### Statistical Modeling
- **scikit-learn** - Elastic Net, Random Forest, cross-validation
- **statsmodels** - Advanced statistics

### Interpretability
- **SHAP** (https://shap.readthedocs.io/) - Feature importance

### Visualization
- **matplotlib**, **seaborn**, **plotly**

**Complete tool list:** See Section 7 in main guide (15+ packages)

---

## 📂 Output Files Explained

### After Pipeline Completes:
```
outputs/
├── preprocessed/               # QC-filtered data
├── integrated/                 # Batch-corrected data
│   └── scvi_model/             # Trained scVI model
├── features/
│   └── features.csv            # Donor × features matrix
├── models/
│   ├── CD4_T_cells_model.pkl   # Trained Elastic Net models
│   └── model_summary.csv       # Performance metrics ⭐
└── validation/
    ├── predictions.csv         # True vs predicted ⭐
    ├── bootstrap_ci.csv        # Confidence intervals ⭐
    └── plots/                  # 16 PDF visualizations ⭐
```

### Key Files to Check First:
1. **model_summary.csv** - Overall performance (R², Pearson r, p-values)
2. **predictions.csv** - Per-donor predictions
3. **plots/scatter_predictions_*.pdf** - Visual validation
4. **plots/shap_summary_*.pdf** - Feature importance

---

## 🎓 Learning Path (2-Week Plan)

### Week 1: Foundations
- **Day 1-2:** Read Section 3 (Biological Background) + Golden et al. paper
- **Day 3-4:** Install software, run synthetic data test
- **Day 5:** Study Elastic Net (Section 5.1), reproduce example
- **Day 6-7:** Prepare your real data (AnnData format)

### Week 2: Implementation
- **Day 8-9:** Run full pipeline on your data
- **Day 10:** Analyze results (Section 10), interpret plots
- **Day 11-12:** Try alternative models (Random Forest, CCA)
- **Day 13:** SHAP analysis, identify top biomarkers
- **Day 14:** Write methods section, prepare presentation

---

## ⚠️ Common Pitfalls & Solutions

### Problem 1: Low R² (<0.2)
**Cause:** Small sample size, poor features, noise  
**Fix:** Add gene modules, try Random Forest, filter outliers

### Problem 2: CUDA out of memory
**Cause:** Large dataset, GPU too small  
**Fix:** Reduce batch size (64 instead of 128) or use CPU

### Problem 3: Batch effects remain
**Cause:** Insufficient scVI training  
**Fix:** Increase epochs (200), check UMAP integration plot

### Problem 4: Non-significant p-values
**Cause:** Small N, high noise  
**Fix:** Use bootstrap CI instead, permutation test

**Full troubleshooting:** See Section 11 in main guide

---

## 🚀 Project Extension Ideas

1. **Compare Methods** - Benchmark 3+ algorithms, report best
2. **Add TCR/BCR Analysis** - Clonotype overlap features
3. **Multi-Omics** - Integrate CITE-seq (protein data)
4. **Web App** - Flask app for blood → tissue prediction
5. **Reproduce Golden et al.** - Validate Module 14 in your data
6. **Novel Disease** - Apply to Crohn's, lupus, etc.

---

## 📖 Complete Guide Structure

**T1D_COMPLETE_STUDENT_GUIDE.md** contains:

1. Executive Summary (2 pages)
2. Project Overview (3 pages)
3. Biological Background (4 pages)
4. Complete Workflow (5 pages)
5. **Modeling Strategies (20 pages)** ⭐
   - Elastic Net, CCA, PLS, B-GEX, MTM, scVI/scArches, Pathways, TCR
6. **Literature Review (15 pages)** ⭐
   - 20+ papers (2023-2025) with URLs
7. **Python Packages (10 pages)** ⭐
   - 15+ tools with installation, URLs
8. Implementation Guide (12 pages)
9. Validation & Metrics (10 pages)
10. Results Interpretation (8 pages)
11. Troubleshooting (6 pages)
12. Learning Resources (5 pages)
13. Appendices (5 pages)

**Total:** 105+ pages, 2,084 lines, 64 KB

---

## 📦 Package Contents

**16 Files in t1d_tissue_blood_mapper.tar.gz:**

### Documentation (5 files)
- README.md (12 KB)
- QUICKSTART.md (6.6 KB)
- PACKAGE_SUMMARY.md (13 KB)
- DEPLOYMENT_CHECKLIST.md
- PROJECT_STRUCTURE.txt

### Core Code (7 files)
- preprocessing.py (11 KB)
- scarches_training.py (15 KB)
- feature_engineering.py (17 KB)
- elastic_net_models.py (15 KB)
- validation.py (15 KB)
- main_pipeline.py (14 KB)
- example_usage.py (13 KB)

### Utilities (4 files)
- generate_synthetic_data.py (11 KB)
- verify_installation.py
- config.yaml (2.4 KB)
- requirements.txt (533 B)

---

## 🔗 Essential URLs

### Code Repositories
- B-GEX: https://github.com/xuwenjian85/B-GEX
- MTM: https://github.com/yangence/MTM
- scArches: https://github.com/theislab/scarches
- scvi-tools: https://github.com/scverse/scvi-tools

### Documentation
- Scanpy tutorials: https://scanpy-tutorials.readthedocs.io/
- scvi-tools docs: https://docs.scvi-tools.org/
- scArches docs: https://docs.scarches.org/
- Transfer learning guide: https://docs.scvi-tools.org/en/1.4.1/user_guide/background/transfer_learning.html

### Key Papers
- scArches: https://www.nature.com/articles/s41587-021-01001-7
- B-GEX: https://academic.oup.com/bioinformatics/article/36/12/3788/5819142
- MTM: https://academic.oup.com/bioinformatics/article/39/6/btad363/7190366

---

## 💡 Key Takeaways

1. **Start Simple:** Begin with Elastic Net on synthetic data
2. **Validate Thoroughly:** Use LOOCV, bootstrap CI, permutation tests
3. **Interpret Results:** SHAP plots, biological validation
4. **Compare Methods:** Try ≥2 approaches, report best
5. **Document Everything:** Keep methods section notes
6. **Read Papers:** Golden (modules), Lotfollahi (scArches), B-GEX
7. **Ask Questions:** Use scverse Discourse, Biostars

---

## 📞 Support

**Questions?**
- Main guide: T1D_COMPLETE_STUDENT_GUIDE.md
- Code documentation: README.md in package
- Community: https://discourse.scverse.org/

---

**Good luck! You have everything you need to complete this project successfully. 🎓✨**

---

*Generated: February 2026*  
*Companion to: T1D_COMPLETE_STUDENT_GUIDE.md*
