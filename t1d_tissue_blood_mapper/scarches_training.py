"""
scArches transfer learning module for tissue-blood mapping
Trains reference model on multi-tissue data, then maps query data
"""

import scanpy as sc
import anndata as ad
import scvi
import numpy as np
import pandas as pd
from typing import Optional, Dict, List
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


class scArchesTrainer:
    """
    Transfer learning with scArches for tissue-blood immune cell mapping
    """
    
    def __init__(self, config: dict):
        """
        Initialize trainer with configuration
        
        Args:
            config: Dictionary with scArches parameters
        """
        self.config = config
        self.scarches_params = config['scarches']
        self.model_ref = None
        self.adata_ref = None
        
    def train_reference(
        self, 
        adata: ad.AnnData,
        save_path: Optional[str] = None
    ) -> scvi.model.SCVI:
        """
        Train reference scVI model on multi-tissue data
        
        Args:
            adata: Integrated AnnData with multiple tissues
            save_path: Path to save trained model
            
        Returns:
            Trained scVI model
        """
        print("\n" + "="*60)
        print("TRAINING REFERENCE scVI MODEL")
        print("="*60)
        
        # Store reference data
        self.adata_ref = adata
        
        # Initialize model
        self.model_ref = scvi.model.SCVI(
            adata,
            n_latent=self.scarches_params['n_latent'],
            n_hidden=self.scarches_params['n_hidden'],
            n_layers=self.scarches_params['n_layers'],
            dropout_rate=self.scarches_params['dropout_rate'],
            dispersion=self.scarches_params['dispersion'],
            gene_likelihood=self.scarches_params['gene_likelihood']
        )
        
        print(f"\nModel architecture:")
        print(f"  Latent dimensions: {self.scarches_params['n_latent']}")
        print(f"  Hidden layers: {self.scarches_params['n_layers']} x {self.scarches_params['n_hidden']}")
        print(f"  Dropout: {self.scarches_params['dropout_rate']}")
        
        # Train
        print(f"\nTraining for {self.scarches_params['max_epochs_ref']} epochs...")
        self.model_ref.train(
            max_epochs=self.scarches_params['max_epochs_ref'],
            batch_size=self.scarches_params['batch_size'],
            early_stopping=self.scarches_params['early_stopping'],
            early_stopping_patience=self.scarches_params['early_stopping_patience'],
            train_size=0.9,
            plan_kwargs={'lr': self.scarches_params['lr']}
        )
        
        print("\nReference model training complete!")
        
        # Plot training history
        self._plot_training_history(self.model_ref, "reference")
        
        # Save model
        if save_path:
            self.model_ref.save(save_path, overwrite=True)
            print(f"\nModel saved to {save_path}")
        
        return self.model_ref
    
    def load_reference(self, model_path: str, adata: ad.AnnData):
        """
        Load pre-trained reference model
        
        Args:
            model_path: Path to saved model
            adata: Reference AnnData (must match training data structure)
        """
        print(f"Loading reference model from {model_path}...")
        self.model_ref = scvi.model.SCVI.load(model_path, adata)
        self.adata_ref = adata
        print("Reference model loaded!")
        
    def map_query(
        self,
        adata_query: ad.AnnData,
        save_path: Optional[str] = None,
        freeze_expression: bool = True
    ) -> scvi.model.SCVI:
        """
        Map query data using transfer learning (scArches)
        
        Args:
            adata_query: Query AnnData (e.g., new PBMC samples)
            save_path: Path to save query model
            freeze_expression: If True, freeze reference parameters (recommended)
            
        Returns:
            Trained query model
        """
        print("\n" + "="*60)
        print("MAPPING QUERY DATA WITH scARCHES")
        print("="*60)
        
        if self.model_ref is None:
            raise ValueError("Must train or load reference model first!")
        
        # Setup query data
        print("\nPreparing query data...")
        print(f"  Query: {adata_query.n_obs} cells, {adata_query.n_vars} genes")
        
        # Load query data using reference model
        model_query = scvi.model.SCVI.load_query_data(
            adata_query,
            self.model_ref,
            freeze_dropout=freeze_expression,
            freeze_expression=freeze_expression
        )
        
        print(f"\nQuery model initialized")
        print(f"  Frozen parameters: {freeze_expression}")
        print(f"  Trainable parameters: {sum(p.numel() for p in model_query.module.parameters() if p.requires_grad)}")
        
        # Train on query
        print(f"\nTraining query model for {self.scarches_params['max_epochs_query']} epochs...")
        model_query.train(
            max_epochs=self.scarches_params['max_epochs_query'],
            batch_size=self.scarches_params['batch_size'],
            early_stopping=self.scarches_params['early_stopping'],
            early_stopping_patience=self.scarches_params['early_stopping_patience'],
            train_size=0.9,
            plan_kwargs={'lr': self.scarches_params['lr'], 'weight_decay': 0.0}
        )
        
        print("\nQuery mapping complete!")
        
        # Plot training history
        self._plot_training_history(model_query, "query")
        
        # Save model
        if save_path:
            model_query.save(save_path, overwrite=True)
            print(f"\nQuery model saved to {save_path}")
        
        return model_query
    
    def get_latent_representation(
        self,
        model: scvi.model.SCVI,
        adata: ad.AnnData,
        give_mean: bool = True
    ) -> np.ndarray:
        """
        Extract latent representation from trained model
        
        Args:
            model: Trained scVI model
            adata: AnnData object
            give_mean: If True, return posterior mean; else sample
            
        Returns:
            Latent representation array (n_cells x n_latent)
        """
        latent = model.get_latent_representation(adata, give_mean=give_mean)
        return latent
    
    def compute_umap(
        self,
        adata: ad.AnnData,
        model: scvi.model.SCVI,
        n_neighbors: int = 15,
        min_dist: float = 0.3
    ) -> ad.AnnData:
        """
        Compute UMAP on latent representation
        
        Args:
            adata: AnnData object
            model: Trained scVI model
            n_neighbors: UMAP n_neighbors parameter
            min_dist: UMAP min_dist parameter
            
        Returns:
            AnnData with UMAP coordinates
        """
        print("\nComputing UMAP on latent space...")
        
        # Get latent representation
        latent = self.get_latent_representation(model, adata)
        adata.obsm['X_scVI'] = latent
        
        # Compute neighbors
        sc.pp.neighbors(
            adata, 
            use_rep='X_scVI', 
            n_neighbors=n_neighbors,
            metric='euclidean'
        )
        
        # Compute UMAP
        sc.tl.umap(adata, min_dist=min_dist)
        
        print("UMAP complete!")
        return adata
    
    def integrate_reference_query(
        self,
        adata_ref: ad.AnnData,
        adata_query: ad.AnnData,
        model_ref: scvi.model.SCVI,
        model_query: scvi.model.SCVI
    ) -> ad.AnnData:
        """
        Combine reference and query in shared latent space
        
        Args:
            adata_ref: Reference AnnData
            adata_query: Query AnnData
            model_ref: Reference model
            model_query: Query model
            
        Returns:
            Integrated AnnData
        """
        print("\nIntegrating reference and query in latent space...")
        
        # Get latent representations
        latent_ref = self.get_latent_representation(model_ref, adata_ref)
        latent_query = self.get_latent_representation(model_query, adata_query)
        
        # Add latent to obsm
        adata_ref.obsm['X_scVI'] = latent_ref
        adata_query.obsm['X_scVI'] = latent_query
        
        # Add source label
        adata_ref.obs['data_source'] = 'reference'
        adata_query.obs['data_source'] = 'query'
        
        # Concatenate
        adata_integrated = ad.concat([adata_ref, adata_query], index_unique='_')
        
        # Recompute UMAP on integrated data
        adata_integrated = self.compute_umap(
            adata_integrated, 
            model_ref  # Use reference model for consistency
        )
        
        print(f"Integration complete: {adata_integrated.n_obs} cells")
        return adata_integrated
    
    def _plot_training_history(self, model: scvi.model.SCVI, label: str):
        """Plot training loss history"""
        history = model.history
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # ELBO loss
        axes[0].plot(history['elbo_train'], label='Train')
        if 'elbo_validation' in history:
            axes[0].plot(history['elbo_validation'], label='Validation')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('ELBO Loss')
        axes[0].set_title(f'{label.capitalize()} Model: ELBO')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Reconstruction loss
        axes[1].plot(history['reconstruction_loss_train'], label='Train')
        if 'reconstruction_loss_validation' in history:
            axes[1].plot(history['reconstruction_loss_validation'], label='Validation')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Reconstruction Loss')
        axes[1].set_title(f'{label.capitalize()} Model: Reconstruction')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"results/training_history_{label}.pdf", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Training history plot saved: results/training_history_{label}.pdf")
    
    def visualize_integration(
        self,
        adata: ad.AnnData,
        color_by: List[str] = ['tissue', 'cell_type', 'donor_id'],
        save_prefix: str = "integration"
    ):
        """
        Visualize integrated data
        
        Args:
            adata: Integrated AnnData with UMAP
            color_by: List of columns to color UMAP by
            save_prefix: Prefix for saved figures
        """
        print("\nGenerating integration visualizations...")
        
        for col in color_by:
            if col not in adata.obs.columns:
                print(f"  Warning: Column '{col}' not found, skipping")
                continue
            
            fig, ax = plt.subplots(figsize=(10, 8))
            sc.pl.umap(
                adata, 
                color=col, 
                ax=ax,
                show=False,
                frameon=False
            )
            plt.tight_layout()
            plt.savefig(
                f"results/{save_prefix}_umap_{col}.pdf", 
                dpi=300, 
                bbox_inches='tight'
            )
            plt.close()
            print(f"  Saved: results/{save_prefix}_umap_{col}.pdf")


def train_scarches_models(
    adata_integrated: ad.AnnData,
    adata_query_pbmc: Optional[ad.AnnData] = None,
    config_path: str = "config.yaml"
) -> Dict:
    """
    Convenience function to train scArches models
    
    Args:
        adata_integrated: Integrated multi-tissue reference data
        adata_query_pbmc: Optional query PBMC data for transfer learning
        config_path: Path to config file
        
    Returns:
        Dictionary with models and latent representations
    """
    import yaml
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create output directory
    Path(config['data']['output_dir']).mkdir(parents=True, exist_ok=True)
    
    # Initialize trainer
    trainer = scArchesTrainer(config)
    
    # Train reference model
    model_ref = trainer.train_reference(
        adata_integrated,
        save_path="results/scvi_reference_model"
    )
    
    # Get reference latent
    latent_ref = trainer.get_latent_representation(model_ref, adata_integrated)
    adata_integrated.obsm['X_scVI'] = latent_ref
    
    # Compute UMAP
    adata_integrated = trainer.compute_umap(adata_integrated, model_ref)
    
    # Visualize
    trainer.visualize_integration(
        adata_integrated,
        color_by=['tissue', 'cell_type', 'donor_id'],
        save_prefix="reference"
    )
    
    results = {
        'trainer': trainer,
        'model_ref': model_ref,
        'adata_ref': adata_integrated,
        'latent_ref': latent_ref
    }
    
    # If query data provided, map it
    if adata_query_pbmc is not None:
        print("\n" + "="*60)
        print("QUERY DATA PROVIDED - PERFORMING TRANSFER LEARNING")
        print("="*60)
        
        model_query = trainer.map_query(
            adata_query_pbmc,
            save_path="results/scvi_query_model"
        )
        
        latent_query = trainer.get_latent_representation(model_query, adata_query_pbmc)
        adata_query_pbmc.obsm['X_scVI'] = latent_query
        
        # Integrate for visualization
        adata_combined = trainer.integrate_reference_query(
            adata_integrated.copy(),
            adata_query_pbmc.copy(),
            model_ref,
            model_query
        )
        
        trainer.visualize_integration(
            adata_combined,
            color_by=['tissue', 'cell_type', 'data_source'],
            save_prefix="combined"
        )
        
        results.update({
            'model_query': model_query,
            'adata_query': adata_query_pbmc,
            'latent_query': latent_query,
            'adata_combined': adata_combined
        })
    
    # Save processed data
    adata_integrated.write("results/reference_with_latent.h5ad")
    if adata_query_pbmc is not None:
        adata_query_pbmc.write("results/query_with_latent.h5ad")
    
    print("\n" + "="*60)
    print("scARCHES TRAINING COMPLETE")
    print("="*60)
    
    return results


if __name__ == "__main__":
    # Example usage
    import sys
    
    # Load preprocessed data
    adata_integrated = sc.read_h5ad("results/preprocessed_integrated.h5ad")
    
    # Train models
    results = train_scarches_models(adata_integrated)
    
    print("\nscArches models trained and saved!")
    print(f"  Reference latent shape: {results['latent_ref'].shape}")
