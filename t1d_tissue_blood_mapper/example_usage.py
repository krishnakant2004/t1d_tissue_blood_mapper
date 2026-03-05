"""
Example usage scripts for T1D tissue-blood mapper
Demonstrates various use cases
"""

import numpy as np
import pandas as pd
import scanpy as sc
import yaml


# =============================================================================
# EXAMPLE 1: Complete Pipeline with Real Data
# =============================================================================

def example_1_full_pipeline():
    """Run complete pipeline on your data"""
    from main_pipeline import T1DTissueBloodPipeline
    
    print("="*60)
    print("EXAMPLE 1: Full Pipeline")
    print("="*60)
    
    # Initialize pipeline
    pipeline = T1DTissueBloodPipeline("config.yaml")
    
    # Run all steps
    pipeline.run_full_pipeline(
        target_tissue='pLN',      # Tissue to predict
        source_tissue='PBMC',     # Source tissue (blood)
        run_bootstrap=True,       # Compute confidence intervals
        run_permutation=False     # Skip permutation test (slow)
    )
    
    print("\n✓ Pipeline complete! Check results/ directory")


# =============================================================================
# EXAMPLE 2: Step-by-Step Execution
# =============================================================================

def example_2_stepwise():
    """Run pipeline step-by-step with custom options"""
    from main_pipeline import T1DTissueBloodPipeline
    
    print("="*60)
    print("EXAMPLE 2: Step-by-Step Execution")
    print("="*60)
    
    # Initialize
    pipeline = T1DTissueBloodPipeline("config.yaml")
    
    # Step 1: Preprocessing
    print("\n[1/5] Preprocessing...")
    pipeline.run_preprocessing()
    
    # Step 2: scArches
    print("\n[2/5] scArches training...")
    pipeline.run_scarches_training()
    
    # Step 3: Features
    print("\n[3/5] Feature engineering...")
    pipeline.run_feature_engineering()
    
    # Step 4: Models
    print("\n[4/5] Elastic Net modeling...")
    pipeline.run_elastic_net_modeling(
        target_tissue='pLN',
        source_tissue='PBMC'
    )
    
    # Step 5: Validation
    print("\n[5/5] Validation...")
    pipeline.run_validation(
        run_bootstrap=True,
        run_permutation=False
    )
    
    print("\n✓ All steps complete!")


# =============================================================================
# EXAMPLE 3: Train Model for Specific Cell Type
# =============================================================================

def example_3_specific_cell_type():
    """Train and evaluate model for specific cell type"""
    from elastic_net_models import TissueBloodElasticNetMapper
    
    print("="*60)
    print("EXAMPLE 3: Cell-Type-Specific Model")
    print("="*60)
    
    # Load config and features
    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    
    feature_matrix = pd.read_csv("results/03_feature_matrix.csv", index_col=0)
    
    # Initialize mapper
    mapper = TissueBloodElasticNetMapper(config)
    
    # Focus on CD8 T cells
    cell_type = 'CD8 T'
    print(f"\nTraining model for {cell_type}...")
    
    # Prepare data
    X, y, feature_names = mapper.prepare_X_y(
        feature_matrix,
        target_tissue='pLN',
        source_tissue='PBMC',
        cell_type=cell_type
    )
    
    print(f"  Features: {X.shape[1]}")
    print(f"  Samples: {X.shape[0]}")
    
    # Train
    model, scaler, metrics = mapper.train_model(
        X, y, 
        cv_strategy='loocv'  # Leave-one-out for small n
    )
    
    # Results
    print(f"\nPerformance:")
    print(f"  R² = {metrics['r2']:.3f}")
    print(f"  CV R² = {metrics['cv_r2_mean']:.3f} ± {metrics['cv_r2_std']:.3f}")
    print(f"  Pearson r = {metrics['pearson_r']:.3f} (p={metrics['pearson_p']:.2e})")
    print(f"  MAE = {metrics['mae']:.3f}")
    
    # Top features
    feature_importance = pd.Series(model.coef_, index=feature_names)
    top_features = feature_importance.abs().sort_values(ascending=False).head(10)
    
    print(f"\nTop 10 features:")
    for feat, coef in top_features.items():
        print(f"  {feat}: {feature_importance[feat]:.3f}")
    
    # Compute SHAP
    print("\nComputing SHAP values...")
    mapper.models[cell_type] = model
    mapper.scalers[cell_type] = scaler
    shap_values = mapper.compute_shap_values(cell_type, X, max_display=15)
    
    print(f"\n✓ Model trained and evaluated!")


# =============================================================================
# EXAMPLE 4: Predict on New Samples
# =============================================================================

def example_4_predict_new():
    """Make predictions on new PBMC samples"""
    from main_pipeline import T1DTissueBloodPipeline
    
    print("="*60)
    print("EXAMPLE 4: Predict New Samples")
    print("="*60)
    
    # Initialize pipeline
    pipeline = T1DTissueBloodPipeline("config.yaml")
    
    # Load trained models
    print("\nLoading trained models...")
    pipeline.elastic_net_mapper.load_models("results/04_elastic_net_models")
    
    # Predict for CD8 T cells
    print("\nPredicting CD8 T cell dysregulation from new PBMC samples...")
    
    predictions = pipeline.predict_new_samples(
        new_pbmc_path="data/new_pbmc_samples.h5ad",
        cell_type='CD8 T',
        output_path="results/predictions_new.csv"
    )
    
    # Stratify by predicted risk
    high_risk = predictions > predictions.mean() + predictions.std()
    print(f"\nRisk stratification:")
    print(f"  High risk: {high_risk.sum()} donors")
    print(f"  Low risk: {(~high_risk).sum()} donors")
    
    print("\n✓ Predictions saved to results/predictions_new.csv")


# =============================================================================
# EXAMPLE 5: Custom Gene Modules
# =============================================================================

def example_5_custom_modules():
    """Use custom gene modules for feature engineering"""
    from feature_engineering import FeatureEngineer
    
    print("="*60)
    print("EXAMPLE 5: Custom Gene Modules")
    print("="*60)
    
    # Load data
    adata = sc.read_h5ad("results/02_integrated_with_latent.h5ad")
    
    # Define custom modules
    custom_modules = {
        'IFN_response': ['STAT1', 'STAT2', 'IRF1', 'IRF7', 'ISG15', 'MX1'],
        'Cytotoxicity': ['GZMB', 'GZMA', 'PRF1', 'GNLY', 'NKG7'],
        'Exhaustion': ['PDCD1', 'HAVCR2', 'LAG3', 'TIGIT', 'CTLA4'],
        'Proliferation': ['MKI67', 'PCNA', 'TOP2A', 'CCNB1', 'CDK1']
    }
    
    print("\nComputing custom module scores...")
    
    # Load config
    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    
    # Initialize engineer
    engineer = FeatureEngineer(config)
    
    # Compute module scores
    adata = engineer.compute_gene_module_scores(adata, modules=custom_modules)
    
    # Aggregate per donor
    module_df = engineer.aggregate_module_scores(adata)
    
    print(f"\nCustom module scores computed:")
    print(f"  Shape: {module_df.shape}")
    print(f"  Modules: {list(custom_modules.keys())}")
    
    # Save
    module_df.to_csv("results/custom_module_scores.csv")
    print("\n✓ Saved to results/custom_module_scores.csv")


# =============================================================================
# EXAMPLE 6: Compare Multiple Tissues
# =============================================================================

def example_6_multi_tissue():
    """Compare models predicting different target tissues"""
    from elastic_net_models import train_elastic_net_models
    
    print("="*60)
    print("EXAMPLE 6: Multi-Tissue Comparison")
    print("="*60)
    
    # Load features
    feature_matrix = pd.read_csv("results/03_feature_matrix.csv", index_col=0)
    
    target_tissues = ['pLN', 'mLN', 'Spleen']
    results_dict = {}
    
    for target in target_tissues:
        print(f"\n{'='*40}")
        print(f"Target Tissue: {target}")
        print(f"{'='*40}")
        
        # Check if tissue has data
        tissue_cols = [c for c in feature_matrix.columns if c.startswith(f'{target}_')]
        if len(tissue_cols) == 0:
            print(f"  No data for {target}, skipping...")
            continue
        
        # Train models
        mapper, results = train_elastic_net_models(
            feature_matrix,
            target_tissue=target,
            source_tissue='PBMC'
        )
        
        results_dict[target] = results
    
    # Compare performance
    print("\n" + "="*60)
    print("PERFORMANCE COMPARISON")
    print("="*60)
    
    comparison_data = []
    for target, results in results_dict.items():
        for cell_type, result in results.items():
            metrics = result['metrics']
            comparison_data.append({
                'Target Tissue': target,
                'Cell Type': cell_type,
                'R²': metrics['r2'],
                'Pearson r': metrics['pearson_r'],
                'MAE': metrics['mae']
            })
    
    comparison_df = pd.DataFrame(comparison_data)
    print("\n" + comparison_df.to_string(index=False))
    
    comparison_df.to_csv("results/multi_tissue_comparison.csv", index=False)
    print("\n✓ Comparison saved to results/multi_tissue_comparison.csv")


# =============================================================================
# EXAMPLE 7: Analyze Feature Importance Across Cell Types
# =============================================================================

def example_7_feature_analysis():
    """Analyze shared and unique important features across cell types"""
    import pickle
    
    print("="*60)
    print("EXAMPLE 7: Cross-Cell-Type Feature Analysis")
    print("="*60)
    
    # Load results
    with open("results/04_model_results.pkl", "rb") as f:
        results = pickle.load(f)
    
    # Extract top features per cell type
    top_n = 10
    top_features_dict = {}
    
    for cell_type, result in results.items():
        importance = result['feature_importance'].head(top_n)
        top_features_dict[cell_type] = set(importance.index)
    
    # Find shared features
    all_cell_types = list(top_features_dict.keys())
    shared_features = top_features_dict[all_cell_types[0]]
    for ct in all_cell_types[1:]:
        shared_features = shared_features.intersection(top_features_dict[ct])
    
    print(f"\nShared important features (top {top_n}) across all cell types:")
    if len(shared_features) > 0:
        for feat in shared_features:
            print(f"  • {feat}")
    else:
        print("  (None)")
    
    # Cell-type-specific features
    print(f"\nCell-type-specific features:")
    for cell_type in all_cell_types:
        unique = top_features_dict[cell_type]
        for other_ct in all_cell_types:
            if other_ct != cell_type:
                unique = unique - top_features_dict[other_ct]
        
        if len(unique) > 0:
            print(f"\n  {cell_type}:")
            for feat in unique:
                importance_val = results[cell_type]['feature_importance'][feat]
                print(f"    • {feat} (coef={importance_val:.3f})")
    
    print("\n✓ Feature analysis complete!")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    import sys
    
    examples = {
        '1': ('Full pipeline', example_1_full_pipeline),
        '2': ('Step-by-step', example_2_stepwise),
        '3': ('Specific cell type', example_3_specific_cell_type),
        '4': ('Predict new samples', example_4_predict_new),
        '5': ('Custom gene modules', example_5_custom_modules),
        '6': ('Multi-tissue comparison', example_6_multi_tissue),
        '7': ('Feature analysis', example_7_feature_analysis),
    }
    
    if len(sys.argv) > 1:
        choice = sys.argv[1]
        if choice in examples:
            print(f"\nRunning Example {choice}: {examples[choice][0]}\n")
            examples[choice][1]()
        else:
            print(f"Invalid example: {choice}")
            print("Available examples:", ', '.join(examples.keys()))
    else:
        print("\nAvailable examples:")
        for key, (desc, _) in examples.items():
            print(f"  {key}: {desc}")
        print("\nUsage: python example_usage.py <example_number>")
        print("Example: python example_usage.py 1")
