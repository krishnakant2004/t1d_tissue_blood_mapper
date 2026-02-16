# Quick Start Guide
# T1D Tissue-Blood Immune Cell Mapper

## 🚀 Installation (5 minutes)

```bash
# 1. Create environment
conda create -n t1d_mapper python=3.8 -y
conda activate t1d_mapper

# 2. Install dependencies
cd t1d_tissue_blood_mapper
pip install -r requirements.txt

# 3. Verify installation
python -c "import scanpy, scvi, sklearn; print('✓ Installation successful!')"
```

## 🧪 Test with Synthetic Data (10 minutes)

```bash
# Generate synthetic test data
python generate_synthetic_data.py

# Run pipeline
python main_pipeline.py --config config_synthetic.yaml

# Check results
ls -lh results_synthetic/
```

**Expected output:**
- 6 Elastic Net models trained
- R² > 0.4 for most cell types
- Feature importance plots
- UMAP visualizations

## 📊 Run with Your Data (30-60 minutes)

### Step 1: Prepare Data

Your data must be in **AnnData format** (`.h5ad`):

```python
import scanpy as sc
import pandas as pd

# Load your data
adata = sc.read_10x_h5("your_data.h5")

# Add required annotations
adata.obs['donor_id'] = ...      # Unique donor IDs
adata.obs['cell_type'] = ...     # Cell type labels
adata.obs['tissue'] = ...        # 'PBMC' or 'pLN'

# Optional: disease status
adata.obs['disease_status'] = ...  # 'T1D' or 'Healthy'

# Save
adata.write("data/your_data.h5ad")
```

### Step 2: Configure

Edit `config.yaml`:

```yaml
data:
  pbmc_path: "data/your_pbmc.h5ad"    # ← Change this
  pln_path: "data/your_pln.h5ad"      # ← Change this
  output_dir: "results/"
```

### Step 3: Run

```bash
# Full pipeline
python main_pipeline.py

# Or step-by-step
python main_pipeline.py --step preprocess
python main_pipeline.py --step scarches
python main_pipeline.py --step features
python main_pipeline.py --step models
python main_pipeline.py --step validate
```

## 📈 Interpret Results

### Key Output Files

1. **Model Performance**
   - `results/model_summary.csv` - R², correlation, MAE for each cell type
   - Look for: R² > 0.3, Pearson r > 0.5, p < 0.05

2. **Predictions**
   - `results/predictions_scatter.pdf` - Predicted vs actual
   - Points should follow diagonal line

3. **Feature Importance**
   - `results/feature_importance_*.pdf` - Top features per cell type
   - `results/shap_*.pdf` - SHAP values for interpretation

4. **Validation**
   - `results/bootstrap_confidence_intervals.csv` - 95% CIs
   - `results/cv_performance.pdf` - Cross-validation summary

### Example Interpretation

**Good model (CD8 T cells):**
```
R² = 0.68
Pearson r = 0.82 (p=0.001)
MAE = 0.15

Top features:
  pLN_CD8_T_GZMB_score: 0.45    ← Cytotoxicity
  PBMC_CD8_T_Module_6: 0.38     ← Effector signature
  PBMC_CD8_T_CD69_pos_freq: 0.31 ← Activation
```

**Interpretation:** PBMC CD8 T cell activation and effector signatures predict pLN inflammation. High GZMB in blood correlates with tissue cytotoxicity.

## 🔧 Troubleshooting

### Issue: "No module named scvi"
```bash
pip install scvi-tools==1.0.0
```

### Issue: Low R² scores (<0.2)
- ✅ Check sample size: need ≥10 paired donors
- ✅ Verify cell type labels match between tissues
- ✅ Increase `n_latent` in config (try 50 instead of 30)

### Issue: Memory error
```bash
# Reduce batch size in config.yaml
scarches:
  batch_size: 64  # default is 128
```

### Issue: CUDA out of memory (GPU)
```python
# Use CPU instead
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
```

## 📖 Common Workflows

### Workflow 1: Biomarker Discovery
```bash
# Train models
python main_pipeline.py

# Identify top features
python -c "
import pickle
with open('results/04_model_results.pkl', 'rb') as f:
    results = pickle.load(f)
for ct, res in results.items():
    print(f'{ct}:', res['feature_importance'].head(3))
"
```

### Workflow 2: Risk Stratification
```python
from main_pipeline import T1DTissueBloodPipeline

# Load pipeline
pipeline = T1DTissueBloodPipeline("config.yaml")
pipeline.elastic_net_mapper.load_models("results/04_elastic_net_models")

# Predict on new samples
predictions = pipeline.predict_new_samples(
    new_pbmc_path="data/new_samples.h5ad",
    cell_type='CD8 T',
    output_path="predictions.csv"
)

# Stratify
high_risk = predictions > predictions.quantile(0.75)
print(f"High risk: {high_risk.sum()} donors")
```

### Workflow 3: Custom Gene Modules
```python
from feature_engineering import FeatureEngineer
import scanpy as sc

# Load data
adata = sc.read_h5ad("results/02_integrated_with_latent.h5ad")

# Define custom modules
custom_modules = {
    'My_Module': ['GENE1', 'GENE2', 'GENE3']
}

# Compute
engineer = FeatureEngineer(config)
adata = engineer.compute_gene_module_scores(adata, modules=custom_modules)

# Use in modeling
features = engineer.build_feature_matrix(adata)
```

## 📞 Getting Help

1. **Check logs**: All steps print detailed logs
2. **Review examples**: See `example_usage.py`
3. **Test with synthetic data**: Verify installation works
4. **Check data format**: Use `adata.obs.head()` to verify annotations

## 🎓 Learning Path

**Beginner:**
1. Run synthetic data test ✓
2. Prepare your data
3. Run full pipeline
4. Interpret model_summary.csv

**Intermediate:**
5. Customize gene modules
6. Try different cell types
7. Adjust regularization parameters
8. Analyze SHAP values

**Advanced:**
9. Modify feature engineering
10. Implement custom targets
11. Add new validation metrics
12. Extend to multiple tissues

## ⏱️ Expected Runtimes

**Synthetic test data (20 donors):**
- Preprocessing: 1 min
- scArches: 5 min (CPU) / 2 min (GPU)
- Features: 1 min
- Models: 2 min
- Validation: 3 min
- **Total: ~12 min**

**Real data (50 donors, 100K cells each):**
- Preprocessing: 5 min
- scArches: 30 min (CPU) / 10 min (GPU)
- Features: 5 min
- Models: 10 min
- Validation: 15 min
- **Total: ~65 min**

## ✅ Checklist Before Running

- [ ] Python 3.8+ installed
- [ ] All dependencies installed (`pip list | grep scvi`)
- [ ] Data in AnnData format
- [ ] Required annotations: `donor_id`, `cell_type`, `tissue`
- [ ] At least 10 paired donors (PBMC + pLN)
- [ ] Config file updated with your paths
- [ ] Enough disk space (~2GB for outputs)

## 🎉 Success Metrics

Your pipeline is working well if:
- ✅ Preprocessing completes without errors
- ✅ scArches UMAP shows good mixing of tissues
- ✅ At least 3 cell types have R² > 0.3
- ✅ Top features make biological sense
- ✅ Bootstrap CIs don't include zero
- ✅ Predictions correlate with known biology

---

**Ready to start? Run:**
```bash
python generate_synthetic_data.py  # Test first
python main_pipeline.py --config config_synthetic.yaml
```

**Questions?** Check README.md for detailed documentation.

**Good luck! 🔬🧬**
