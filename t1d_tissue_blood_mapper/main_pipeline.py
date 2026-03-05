"""
Main pipeline for T1D tissue-blood immune cell mapping
Integrates all modules: preprocessing, scArches, feature engineering, 
Elastic Net modeling, and validation
"""

from typing import Optional, List, Dict, Tuple, Union, Any
import os
import yaml
import pickle
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from preprocessing import T1DDataPreprocessor
from scarches_training import scArchesTrainer
from feature_engineering import FeatureEngineer
from elastic_net_models import TissueBloodElasticNetMapper
from validation import ModelValidator


class T1DTissueBloodPipeline:
    """
    Complete pipeline for tissue-to-blood immune cell mapping
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize pipeline
        
        Args:
            config_path: Path to configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Create output directory
        Path(self.config['data']['output_dir']).mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.preprocessor = T1DDataPreprocessor(self.config)
        self.scarches_trainer = scArchesTrainer(self.config)
        self.feature_engineer = FeatureEngineer(self.config)
        self.elastic_net_mapper = TissueBloodElasticNetMapper(self.config)
        self.validator = ModelValidator(self.config)
        
        # Storage
        self.adata_integrated = None
        self.tissue_dict = None
        self.feature_matrix = None
        self.results = None
        
    def run_preprocessing(self):
        """Step 1: Data preprocessing"""
        print("\n" + "="*70)
        print(" "*20 + "STEP 1: PREPROCESSING")
        print("="*70)
        
        # Build tissue paths
        tissue_paths = {}
        if self.config['data']['pbmc_path']:
            tissue_paths['PBMC'] = self.config['data']['pbmc_path']
        if self.config['data']['pln_path']:
            tissue_paths['pLN'] = self.config['data']['pln_path']
        if self.config['data'].get('mln_path'):
            tissue_paths['mLN'] = self.config['data']['mln_path']
        if self.config['data'].get('spleen_path'):
            tissue_paths['Spleen'] = self.config['data']['spleen_path']
        
        # Preprocess
        self.adata_integrated, self.tissue_dict = self.preprocessor.preprocess_pipeline(
            tissue_paths,
            donor_column='donor_id',
            batch_key='tissue',
            labels_key='cell_type'
        )
        
        # Save
        self.adata_integrated.write("results/01_preprocessed_integrated.h5ad")
        print("\n✓ Preprocessing complete")
        print(f"  Saved: results/01_preprocessed_integrated.h5ad")
        
    def run_scarches_training(self):
        """Step 2: scArches transfer learning"""
        print("\n" + "="*70)
        print(" "*15 + "STEP 2: scARCHES TRANSFER LEARNING")
        print("="*70)
        
        # Train reference model
        model_ref = self.scarches_trainer.train_reference(
            self.adata_integrated,
            save_path="results/02_scvi_reference_model"
        )
        
        # Get latent representation
        latent_ref = self.scarches_trainer.get_latent_representation(
            model_ref, self.adata_integrated
        )
        self.adata_integrated.obsm['X_scVI'] = latent_ref
        
        # Compute UMAP
        self.adata_integrated = self.scarches_trainer.compute_umap(
            self.adata_integrated, model_ref
        )
        
        # Visualize
        self.scarches_trainer.visualize_integration(
            self.adata_integrated,
            color_by=['tissue', 'cell_type', 'donor_id'],
            save_prefix="02_integration"
        )
        
        # Save
        self.adata_integrated.write("results/02_integrated_with_latent.h5ad")
        print("\n✓ scArches training complete")
        print(f"  Saved: results/02_integrated_with_latent.h5ad")
        print(f"  Model: results/02_scvi_reference_model/")
        
    def run_feature_engineering(self):
        """Step 3: Feature engineering"""
        print("\n" + "="*70)
        print(" "*18 + "STEP 3: FEATURE ENGINEERING")
        print("="*70)
        
        # Build feature matrix
        self.feature_matrix = self.feature_engineer.build_feature_matrix(
            self.adata_integrated,
            include_latent=True,
            include_frequencies=True,
            include_modules=True,
            include_activation=True,
            include_clonotypes=False  # Set to True if you have TCR/BCR data
        )
        
        # Save
        self.feature_matrix.to_csv("results/03_feature_matrix.csv")
        print("\n✓ Feature engineering complete")
        print(f"  Saved: results/03_feature_matrix.csv")
        print(f"  Shape: {self.feature_matrix.shape}")
        
    def run_elastic_net_modeling(self, target_tissue: str = 'pLN', source_tissue: str = 'PBMC'):
        """Step 4: Elastic Net regression modeling"""
        print("\n" + "="*70)
        print(" "*15 + "STEP 4: ELASTIC NET MODELING")
        print("="*70)
        
        # Load disease labels if available
        disease_labels = None
        if 'disease_status' in self.adata_integrated.obs.columns:
            # Get unique disease status per donor
            disease_labels = self.adata_integrated.obs.groupby('donor_id')['disease_status'].first()
            disease_labels = disease_labels.reindex(self.feature_matrix.index)
        
        # Train models
        self.results = self.elastic_net_mapper.train_cell_type_models(
            self.feature_matrix,
            target_tissue=target_tissue,
            source_tissue=source_tissue,
            disease_labels=disease_labels
        )
        
        # Save models
        self.elastic_net_mapper.save_models("results/04_elastic_net_models")
        
        # Save results
        with open("results/04_model_results.pkl", "wb") as f:
            pickle.dump(self.results, f)
        
        print("\n✓ Elastic Net modeling complete")
        print(f"  Saved: results/04_elastic_net_models/")
        print(f"  Models trained: {len(self.results)}")
        
    def run_validation(self, run_bootstrap: bool = True, run_permutation: bool = False):
        """Step 5: Model validation"""
        print("\n" + "="*70)
        print(" "*20 + "STEP 5: MODEL VALIDATION")
        print("="*70)
        
        if self.results is None:
            print("Loading saved results...")
            with open("results/04_model_results.pkl", "rb") as f:
                self.results = pickle.load(f)
        
        # Validate
        self.validator.validate_all(
            self.results,
            run_bootstrap=run_bootstrap,
            run_permutation=run_permutation,
            n_bootstrap=self.config['validation']['n_bootstrap'],
            n_permutations=100
        )
        
        print("\n✓ Validation complete")
        print(f"  Results saved in results/")
        
    def run_full_pipeline(
        self,
        target_tissue: str = 'pLN',
        source_tissue: str = 'PBMC',
        run_bootstrap: bool = True,
        run_permutation: bool = False
    ):
        """
        Run complete pipeline from preprocessing to validation
        
        Args:
            target_tissue: Target tissue to predict
            source_tissue: Source tissue (blood)
            run_bootstrap: Whether to run bootstrap CI
            run_permutation: Whether to run permutation test (slow)
        """
        print("\n" + "="*70)
        print("="*70)
        print(" "*10 + "T1D TISSUE-BLOOD IMMUNE CELL MAPPER")
        print(" "*15 + "Complete Analysis Pipeline")
        print("="*70)
        print("="*70)
        
        # Run all steps
        self.run_preprocessing()
        self.run_scarches_training()
        self.run_feature_engineering()
        self.run_elastic_net_modeling(target_tissue, source_tissue)
        self.run_validation(run_bootstrap, run_permutation)
        
        print("\n" + "="*70)
        print("="*70)
        print(" "*22 + "PIPELINE COMPLETE!")
        print(" "*15 + "Check results/ directory for outputs")
        print("="*70)
        print("="*70 + "\n")
        
    def predict_new_samples(
        self,
        new_pbmc_path: str,
        cell_type: str,
        output_path: Optional[str] = None
    ):
        """
        Make predictions on new PBMC samples
        
        Args:
            new_pbmc_path: Path to new PBMC data (AnnData)
            cell_type: Cell type to predict for
            output_path: Optional path to save predictions
            
        Returns:
            Predictions array
        """
        print("\n" + "="*70)
        print(" "*18 + "PREDICTING NEW SAMPLES")
        print("="*70)
        
        import scanpy as sc
        
        # Load new data
        print(f"\nLoading new PBMC data from {new_pbmc_path}...")
        adata_new = sc.read_h5ad(new_pbmc_path)
        
        # Preprocess
        print("Preprocessing...")
        adata_new = self.preprocessor.normalize_and_log(adata_new)
        
        # Map to latent space
        print("Mapping to latent space...")
        model_ref = self.scarches_trainer.model_ref
        if model_ref is None:
            # Load saved model
            import scvi
            adata_ref = sc.read_h5ad("results/02_integrated_with_latent.h5ad")
            model_ref = scvi.model.SCVI.load("results/02_scvi_reference_model", adata_ref)
            self.scarches_trainer.model_ref = model_ref
        
        # Query mapping
        model_query = self.scarches_trainer.map_query(
            adata_new,
            save_path=None,
            freeze_expression=True
        )
        
        latent_new = self.scarches_trainer.get_latent_representation(model_query, adata_new)
        adata_new.obsm['X_scVI'] = latent_new
        
        # Engineer features
        print("Engineering features...")
        features_new = self.feature_engineer.build_feature_matrix(
            adata_new,
            include_latent=True,
            include_frequencies=True,
            include_modules=True,
            include_activation=True
        )
        
        # Select PBMC features
        pbmc_cols = [c for c in features_new.columns if c.startswith('PBMC_')]
        X_new = features_new[pbmc_cols]
        
        # Predict
        print(f"Predicting {cell_type} dysregulation...")
        predictions = self.elastic_net_mapper.predict(X_new, cell_type)
        
        print(f"\nPredictions: {len(predictions)} donors")
        print(f"  Mean: {predictions.mean():.3f}")
        print(f"  Std: {predictions.std():.3f}")
        print(f"  Range: [{predictions.min():.3f}, {predictions.max():.3f}]")
        
        # Save
        if output_path:
            pred_df = pd.DataFrame({
                'donor_id': features_new.index,
                'predicted_dysregulation': predictions
            })
            pred_df.to_csv(output_path, index=False)
            print(f"\n✓ Predictions saved to {output_path}")
        
        return predictions


def main():
    """Main function to run pipeline"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='T1D Tissue-Blood Immune Cell Mapper'
    )
    parser.add_argument(
        '--config', 
        type=str, 
        default='config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--target-tissue',
        type=str,
        default='pLN',
        help='Target tissue to predict (default: pLN)'
    )
    parser.add_argument(
        '--source-tissue',
        type=str,
        default='PBMC',
        help='Source tissue (default: PBMC)'
    )
    parser.add_argument(
        '--skip-bootstrap',
        action='store_true',
        help='Skip bootstrap confidence intervals (faster)'
    )
    parser.add_argument(
        '--run-permutation',
        action='store_true',
        help='Run permutation test (slow)'
    )
    parser.add_argument(
        '--step',
        type=str,
        choices=['all', 'preprocess', 'scarches', 'features', 'models', 'validate'],
        default='all',
        help='Which step to run (default: all)'
    )
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = T1DTissueBloodPipeline(args.config)
    
    # Run requested step(s)
    if args.step == 'all':
        pipeline.run_full_pipeline(
            target_tissue=args.target_tissue,
            source_tissue=args.source_tissue,
            run_bootstrap=not args.skip_bootstrap,
            run_permutation=args.run_permutation
        )
    elif args.step == 'preprocess':
        pipeline.run_preprocessing()
    elif args.step == 'scarches':
        pipeline.adata_integrated = sc.read_h5ad("results/01_preprocessed_integrated.h5ad")
        pipeline.run_scarches_training()
    elif args.step == 'features':
        pipeline.adata_integrated = sc.read_h5ad("results/02_integrated_with_latent.h5ad")
        pipeline.run_feature_engineering()
    elif args.step == 'models':
        import pandas as pd
        pipeline.feature_matrix = pd.read_csv("results/03_feature_matrix.csv", index_col=0)
        pipeline.run_elastic_net_modeling(args.target_tissue, args.source_tissue)
    elif args.step == 'validate':
        pipeline.run_validation(
            run_bootstrap=not args.skip_bootstrap,
            run_permutation=args.run_permutation
        )


if __name__ == "__main__":
    main()
