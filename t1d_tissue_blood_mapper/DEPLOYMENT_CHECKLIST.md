# Deployment Checklist
## T1D Tissue-Blood Immune Cell Mapper

---

## ✅ Pre-Installation Checklist

### System Requirements
- [ ] Python 3.8 or higher installed
- [ ] 16+ GB RAM available
- [ ] 5+ GB disk space free
- [ ] (Optional) CUDA-capable GPU for faster training

### Software Dependencies
- [ ] conda or pip package manager
- [ ] Git (optional, for version control)

---

## ✅ Installation Steps

### 1. Download Package
```bash
# Option A: Extract from archive
tar -xzf t1d_tissue_blood_mapper.tar.gz
cd t1d_tissue_blood_mapper

# Option B: Clone from repository (if applicable)
# git clone <repository_url>
# cd t1d_tissue_blood_mapper
```

### 2. Create Environment
```bash
conda create -n t1d_mapper python=3.8 -y
conda activate t1d_mapper
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Verify Installation
```bash
python verify_installation.py
```

**Expected output:** All checks should pass with ✓

---

## ✅ Data Preparation Checklist

### Required Data Format
- [ ] Data in AnnData (`.h5ad`) format
- [ ] Separate files for each tissue (PBMC, pLN, etc.)
- [ ] Gene names as variable names (adata.var_names)
- [ ] Raw or normalized counts in adata.X

### Required Annotations (adata.obs)
- [ ] `donor_id`: Unique donor identifiers (string)
- [ ] `cell_type`: Cell type labels (string)
- [ ] `tissue`: Tissue source (string: "PBMC", "pLN", etc.)
- [ ] (Optional) `disease_status`: Disease labels ("T1D", "Healthy")
- [ ] (Optional) `clonotype`: TCR/BCR clonotype IDs

### Data Quality Checks
- [ ] At least 10 paired donors (same donor in multiple tissues)
- [ ] At least 100 cells per donor per tissue
- [ ] Cell type annotations consistent across tissues
- [ ] No duplicate donor IDs within same tissue
- [ ] Gene names match standard nomenclature (HGNC symbols)

### Example Data Structure
```python
import scanpy as sc
adata = sc.read_h5ad("your_data.h5ad")

# Check structure
print(adata)
print(adata.obs.columns)  # Should include required columns
print(adata.obs['donor_id'].nunique())  # Number of donors
print(adata.obs['cell_type'].unique())  # Cell types
```

---

## ✅ Configuration Checklist

### Edit config.yaml
- [ ] Update `data.pbmc_path` with your PBMC file path
- [ ] Update `data.pln_path` with your pLN file path
- [ ] (Optional) Add mLN, spleen paths if available
- [ ] Set `data.output_dir` for results
- [ ] Review QC parameters (min_genes, max_mt_percent, etc.)
- [ ] Check cell type list matches your data
- [ ] Verify gene module genes are in your dataset

### Configuration Validation
```bash
python -c "
import yaml
with open('config.yaml') as f:
    config = yaml.safe_load(f)
print('✓ Config file valid')
print(f\"PBMC path: {config['data']['pbmc_path']}\")
print(f\"pLN path: {config['data']['pln_path']}\")
"
```

---

## ✅ Testing Checklist

### Test with Synthetic Data
```bash
# Generate test data
python generate_synthetic_data.py

# Run pipeline on test data
python main_pipeline.py --config config_synthetic.yaml
```

**Expected results:**
- [ ] Preprocessing completes without errors
- [ ] scArches training converges (loss decreases)
- [ ] Feature matrix generated (CSV file)
- [ ] Models trained for 6 cell types
- [ ] Validation plots generated

### Verify Outputs
```bash
# Check results directory
ls -lh results_synthetic/

# Expected files:
# - 01_preprocessed_integrated.h5ad
# - 02_integrated_with_latent.h5ad
# - 03_feature_matrix.csv
# - model_summary.csv
# - *.pdf (visualizations)
```

---

## ✅ Production Run Checklist

### Pre-Run Checks
- [ ] Synthetic test completed successfully
- [ ] Real data prepared and validated
- [ ] Configuration file updated
- [ ] Output directory has sufficient space
- [ ] Backup important data

### Run Pipeline
```bash
# Full pipeline (recommended for first run)
python main_pipeline.py --config config.yaml

# Or step-by-step for debugging
python main_pipeline.py --step preprocess --config config.yaml
python main_pipeline.py --step scarches --config config.yaml
python main_pipeline.py --step features --config config.yaml
python main_pipeline.py --step models --config config.yaml
python main_pipeline.py --step validate --config config.yaml
```

### Monitor Progress
- [ ] Check terminal output for errors
- [ ] Monitor memory usage (htop, top)
- [ ] Check intermediate outputs after each step
- [ ] Verify UMAP plots show good integration

---

## ✅ Results Validation Checklist

### Model Performance
- [ ] R² > 0.3 for at least 3 cell types
- [ ] Pearson correlation p-values < 0.05
- [ ] Predictions follow diagonal in scatter plots
- [ ] Bootstrap CIs do not include zero
- [ ] Permutation test p-values < 0.05

### Biological Validation
- [ ] Top features align with T1D literature
- [ ] CD8 T cells show activation signatures
- [ ] Treg dysfunction markers present
- [ ] Module scores correlate as expected
- [ ] Tissue-specific signals detected

### Visual Inspection
- [ ] UMAP shows good tissue mixing
- [ ] Cell type clusters well-separated
- [ ] No obvious batch effects
- [ ] Feature importance plots reasonable
- [ ] Training curves converged

---

## ✅ Post-Analysis Checklist

### Documentation
- [ ] Save model performance metrics
- [ ] Document top biomarkers identified
- [ ] Note any data quality issues
- [ ] Record parameter settings used
- [ ] Save environment specifications

### Save Key Outputs
```bash
# Create backup of results
tar -czf results_$(date +%Y%m%d).tar.gz results/

# Save models
cp -r results/04_elastic_net_models/ saved_models/

# Export summary table
cp results/model_summary.csv final_model_performance.csv
```

### Reproducibility
- [ ] Save exact config.yaml used
- [ ] Document software versions
- [ ] Record random seeds if applicable
- [ ] Save preprocessing parameters
- [ ] Document any manual interventions

---

## ✅ Downstream Analysis Checklist

### Making Predictions
- [ ] Load trained models
- [ ] Prepare new PBMC samples
- [ ] Run prediction script
- [ ] Validate predictions make sense
- [ ] Stratify by risk levels

### Example: Predict New Samples
```python
from main_pipeline import T1DTissueBloodPipeline

pipeline = T1DTissueBloodPipeline("config.yaml")
pipeline.elastic_net_mapper.load_models("results/04_elastic_net_models")

predictions = pipeline.predict_new_samples(
    new_pbmc_path="new_cohort.h5ad",
    cell_type='CD8 T',
    output_path="predictions.csv"
)
```

---

## ✅ Troubleshooting Checklist

### Common Issues

**Issue: "ModuleNotFoundError"**
- [ ] Check: `pip list | grep <package_name>`
- [ ] Fix: `pip install <package_name>`

**Issue: "CUDA out of memory"**
- [ ] Reduce batch size in config
- [ ] Use CPU: `os.environ['CUDA_VISIBLE_DEVICES'] = ''`

**Issue: Low R² scores**
- [ ] Check sample size (need ≥10 paired donors)
- [ ] Verify cell type labels consistent
- [ ] Increase n_latent in config
- [ ] Check for batch effects

**Issue: KeyError for gene names**
- [ ] Verify gene names in config match data
- [ ] Check gene name format (HGNC symbols)
- [ ] Update gene modules in config

**Issue: Poor batch correction**
- [ ] Check UMAP plots for mixing
- [ ] Increase scArches training epochs
- [ ] Adjust n_latent parameter
- [ ] Consider Harmony preprocessing

---

## ✅ Final Checklist

### Before Deployment
- [x] Installation verified
- [x] Synthetic test passed
- [x] Real data prepared
- [x] Configuration validated
- [ ] Production run successful
- [ ] Results validated
- [ ] Documentation complete

### Deployment Complete
🎉 **You're ready to use the T1D Tissue-Blood Mapper!**

---

## 📞 Support

If issues persist:
1. Re-run synthetic test to isolate problem
2. Check log files in results/ directory
3. Review error messages carefully
4. Consult README.md and QUICKSTART.md
5. Verify data format matches requirements

---

**Last updated:** 2026-02-12
