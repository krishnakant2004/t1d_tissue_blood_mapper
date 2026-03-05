# T1D Tissue-Blood Immune Cell Mapper

**Complete Python implementation combining scArches transfer learning with Elastic Net regression for pancreatic lymph node → peripheral blood immune cell mapping in Type 1 Diabetes**

---

## 🎯 Overview

This pipeline enables you to:
1. **Map immune dysregulation** from pancreatic lymph nodes (pLN) to peripheral blood (PBMC)
2. **Predict tissue inflammation** from blood samples using machine learning
3. **Identify blood biomarkers** that correlate with tissue-level immune changes
4. **Build cell-type-specific models** for CD8 T cells, Tregs, NK cells, etc.

### Key Features
- ✅ **scArches transfer learning** for batch correction and latent representation
- ✅ **Elastic Net regression** for interpretable feature selection
- ✅ **Cell-type-specific models** with cross-validation
- ✅ **Comprehensive validation** (bootstrap CI, permutation tests, SHAP values)
- ✅ **Gene module scores** based on Golden et al. 2025 (Nature Commun)
- ✅ **Production-ready code** with modular architecture

---

## 📋 Requirements

### Software
- Python 3.8+
- 16+ GB RAM recommended
- GPU optional (speeds up scVI training)

### Installation

```bash
# Clone or download this repository
cd t1d_tissue_blood_mapper

# Create conda environment
conda create -n t1d_mapper python=3.8
conda activate t1d_mapper

# Install dependencies
pip install -r requirements.txt
```

---

## 📂 Directory Structure

```
t1d_tissue_blood_mapper/
├── config.yaml                 # Configuration file
├── requirements.txt            # Python dependencies
├── preprocessing.py            # Data QC and normalization
├── scarches_training.py        # scArches transfer learning
├── feature_engineering.py      # Feature extraction
├── elastic_net_models.py       # Elastic Net regression
├── validation.py               # Model validation
├── main_pipeline.py            # Main pipeline script
├── README.md                   # This file
├── example_usage.py            # Example scripts
└── results/                    # Output directory (auto-created)
```

---

## 🚀 Quick Start

### 1. Prepare Your Data

Your data should be in **AnnData format** (`.h5ad` files) with:

**Required annotations:**
- `adata.obs['donor_id']` - Unique donor identifiers
- `adata.obs['cell_type']` - Cell type labels (e.g., "CD8 T", "CD4 T", "Treg")
- `adata.obs['tissue']` - Tissue labels (e.g., "PBMC", "pLN")

**Optional annotations:**
- `adata.obs['disease_status']` - For stratified cross-validation
- `adata.obs['clonotype']` - For TCR/BCR clonotype analysis

**Data structure:**
```python
adata.X          # Raw or normalized counts (cells × genes)
adata.obs        # Cell metadata
adata.var        # Gene metadata
```

### 2. Configure Pipeline

Edit `config.yaml`:

```yaml
data:
  pbmc_path: "data/pbmc_anndata.h5ad"       # ← Your PBMC data
  pln_path: "data/pln_anndata.h5ad"         # ← Your pLN data
  mln_path: "data/mln_anndata.h5ad"         # Optional
  output_dir: "results/"
```

### 3. Run Pipeline

**Option A: Full pipeline (recommended for first run)**
```bash
python main_pipeline.py --config config.yaml
```

**Option B: Step-by-step**
```bash
# Step 1: Preprocessing
python main_pipeline.py --step preprocess

# Step 2: scArches training
python main_pipeline.py --step scarches

# Step 3: Feature engineering
python main_pipeline.py --step features

# Step 4: Elastic Net modeling
python main_pipeline.py --step models --target-tissue pLN --source-tissue PBMC

# Step 5: Validation
python main_pipeline.py --step validate
```

**Option C: Python script**
```python
from main_pipeline import T1DTissueBloodPipeline

# Initialize
pipeline = T1DTissueBloodPipeline("config.yaml")

# Run full pipeline
pipeline.run_full_pipeline(
    target_tissue='pLN',
    source_tissue='PBMC',
    run_bootstrap=True,
    run_permutation=False  # Set True for permutation test (slow)
)
```

---

## 📊 Output Files

### Preprocessed Data
- `results/01_preprocessed_integrated.h5ad` - QC'd and normalized data
- `results/02_integrated_with_latent.h5ad` - Data with scVI latent representation

### Models
- `results/02_scvi_reference_model/` - Trained scVI model
- `results/04_elastic_net_models/` - Cell-type-specific Elastic Net models

### Features
- `results/03_feature_matrix.csv` - Complete feature matrix (donors × features)

### Results
- `results/model_summary.csv` - Performance metrics for all models
- `results/bootstrap_confidence_intervals.csv` - Bootstrap 95% CIs
- `results/permutation_test.csv` - Permutation test p-values

### Visualizations
- `results/02_integration_umap_*.pdf` - UMAP plots colored by tissue/cell type
- `results/predictions_scatter.pdf` - Predicted vs actual scatter plots
- `results/feature_importance_*.pdf` - Feature importance bar plots
- `results/cv_performance.pdf` - Cross-validation performance summary
- `results/shap_*.pdf` - SHAP feature importance plots

---

## 🔬 Scientific Background

### Methods

**1. scArches Transfer Learning**
- Trains conditional variational autoencoder (cVAE) on multi-tissue reference data
- Maps query samples to shared latent space while correcting for batch effects
- Enables comparison of immune cells across tissue compartments

**2. Feature Engineering**
- **Latent features**: scVI latent representation (30 dimensions)
- **Cell frequencies**: % of each cell type per donor
- **Gene modules**: Scores for T1D-relevant modules (Golden et al. 2025)
  - Module 14 (TXK, IKZF1): ↓ in naive T cells
  - Module 6 (CCL5, STAT4, NKG7): ↑ in effector T cells
  - Module 5 (IL7R, CD247, FYB1): activation markers
  - Treg stability (FOXP3, IL2RA, IKZF4)
- **Activation markers**: CD69, CD25, HLA-DR, Ki67 expression
- **Clonotype diversity**: Shannon entropy, clonal expansion (optional)

**3. Elastic Net Regression**
- Combines L1 (LASSO) and L2 (Ridge) regularization
- Automatic feature selection with interpretable coefficients
- Cell-type-specific models trained with cross-validation
- Leave-one-out CV for small sample sizes (<20 donors)

**4. Validation**
- Cross-validated R², Pearson correlation, MAE/RMSE
- Bootstrap confidence intervals (1000 iterations)
- Permutation tests for statistical significance
- SHAP values for feature importance interpretation

### Key References
1. **Golden et al. 2025** (Nature Communications): Immune perturbations in pancreas lymphatic tissues in T1D
2. **Joglekar et al. 2025** (Nature Medicine): miRNA-based risk score (AUC 0.78-0.81)
3. **Lotfollahi et al. 2021** (Nature Biotechnology): scArches mapping strategy
4. **Lopez et al. 2018** (Nature Methods): scVI model

---

## 📖 Detailed Usage

### Example 1: Basic Pipeline

```python
from main_pipeline import T1DTissueBloodPipeline

# Initialize pipeline
pipeline = T1DTissueBloodPipeline("config.yaml")

# Run all steps
pipeline.run_full_pipeline(
    target_tissue='pLN',
    source_tissue='PBMC'
)
```

### Example 2: Custom Feature Engineering

```python
from feature_engineering import FeatureEngineer
import scanpy as sc
import yaml

# Load data
adata = sc.read_h5ad("results/02_integrated_with_latent.h5ad")

# Load config
with open("config.yaml") as f:
    config = yaml.safe_load(f)

# Initialize engineer
engineer = FeatureEngineer(config)

# Build custom feature matrix
feature_matrix = engineer.build_feature_matrix(
    adata,
    include_latent=True,
    include_frequencies=True,
    include_modules=True,
    include_activation=True,
    include_clonotypes=True  # If you have TCR/BCR data
)

# Save
feature_matrix.to_csv("results/custom_features.csv")
```

### Example 3: Train Model for Specific Cell Type

```python
from elastic_net_models import TissueBloodElasticNetMapper
import pandas as pd
import yaml

# Load config and features
with open("config.yaml") as f:
    config = yaml.safe_load(f)
feature_matrix = pd.read_csv("results/03_feature_matrix.csv", index_col=0)

# Initialize mapper
mapper = TissueBloodElasticNetMapper(config)

# Prepare data for CD8 T cells
X, y, feature_names = mapper.prepare_X_y(
    feature_matrix,
    target_tissue='pLN',
    source_tissue='PBMC',
    cell_type='CD8 T'
)

# Train model
model, scaler, metrics = mapper.train_model(X, y, cv_strategy='loocv')

# Print results
print(f"R² = {metrics['r2']:.3f}")
print(f"Pearson r = {metrics['pearson_r']:.3f}")
print(f"MAE = {metrics['mae']:.3f}")

# Compute SHAP values
shap_values = mapper.compute_shap_values('CD8 T', X)
```

### Example 4: Predict on New PBMC Samples

```python
from main_pipeline import T1DTissueBloodPipeline

# Initialize pipeline
pipeline = T1DTissueBloodPipeline("config.yaml")

# Load trained models
pipeline.elastic_net_mapper.load_models("results/04_elastic_net_models")

# Predict tissue dysregulation from new PBMC
predictions = pipeline.predict_new_samples(
    new_pbmc_path="data/new_pbmc_samples.h5ad",
    cell_type='CD8 T',
    output_path="results/predictions_new_samples.csv"
)

print(f"Predicted dysregulation: {predictions}")
```

---

## ⚙️ Configuration Options

### Key Parameters in `config.yaml`

**scArches:**
```yaml
scarches:
  n_latent: 30              # Latent dimensions (increase for complex data)
  n_hidden: 128             # Hidden layer size
  n_layers: 2               # Number of hidden layers
  max_epochs_ref: 400       # Training epochs for reference
  max_epochs_query: 200     # Training epochs for query
```

**Elastic Net:**
```yaml
elastic_net:
  l1_ratio: [0.1, 0.5, 0.9]  # L1/L2 mix (0=Ridge, 1=LASSO)
  cv_folds: "loocv"          # Cross-validation strategy
  max_iter: 10000            # Max optimization iterations
```

**Gene Modules:**
```yaml
features:
  gene_modules:
    Module_14:  # Customize gene lists
      - "TXK"
      - "IKZF1"
      - "CD8A"
```

---

## 🧪 Validation & Quality Control

### Interpreting Results

**Good model performance:**
- R² > 0.3 (explains >30% variance)
- Pearson r > 0.5, p < 0.05
- MAE < 0.5 (for normalized data)
- Permutation test p < 0.05

**Feature selection:**
- Non-zero coefficients indicate important features
- SHAP values show contribution to prediction
- Top features should align with biological knowledge

### Common Issues

**Issue: Low R² scores**
- ✅ Check sample size (need ≥10 paired donors)
- ✅ Verify cell type annotations are consistent
- ✅ Ensure tissue labels match between datasets

**Issue: Poor batch correction**
- ✅ Increase `n_latent` in scArches config
- ✅ Check for batch confounders (sequencing platform, date)
- ✅ Use Harmony/BBKNN before scVI if strong batch effects

**Issue: Overfitting**
- ✅ Use LOOCV for small samples
- ✅ Increase regularization (lower l1_ratio)
- ✅ Reduce feature set

---

## 📚 Citation

If you use this pipeline, please cite:

**Method papers:**
1. Lotfollahi et al. (2021) "Mapping single-cell data to reference atlases by transfer learning" *Nature Biotechnology*
2. Lopez et al. (2018) "Deep generative modeling for single-cell transcriptomics" *Nature Methods*

**T1D immunology:**
3. Golden et al. (2025) "Immune perturbations in human pancreas lymphatic tissues prior to and after type 1 diabetes onset" *Nature Communications*

---

## 🤝 Support

For questions or issues:
1. Check the example scripts in `example_usage.py`
2. Review output logs in `results/`
3. Verify data format matches requirements

---

## 📝 License

MIT License - feel free to use and modify for your research.

---

## 🔄 Updates

**Version 1.0** (2026-02)
- Initial release
- scArches + Elastic Net pipeline
- Comprehensive validation suite
- T1D-specific gene modules

---

**Happy analyzing! 🧬🔬**
# t1d_tissue_blood_mapper
