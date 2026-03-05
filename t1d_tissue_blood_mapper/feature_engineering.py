"""
Feature engineering module for tissue-blood immune cell mapping
Computes cell frequencies, gene module scores, and aggregates per donor
"""

import scanpy as sc
import anndata as ad
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """
    Feature engineering for tissue-blood mapping models
    """
    
    def __init__(self, config: dict):
        """
        Initialize feature engineer
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.gene_modules = config['features']['gene_modules']
        self.cell_types = config['features']['cell_types']
        
    def compute_cell_frequencies(
        self,
        adata: ad.AnnData,
        cell_type_col: str = 'cell_type',
        donor_col: str = 'donor_id',
        tissue_col: str = 'tissue'
    ) -> pd.DataFrame:
        """
        Compute cell type frequencies per donor per tissue
        
        Args:
            adata: AnnData object
            cell_type_col: Column name for cell types
            donor_col: Column name for donors
            tissue_col: Column name for tissues
            
        Returns:
            DataFrame with frequencies (rows=donors, cols=cell_types per tissue)
        """
        print("\nComputing cell type frequencies...")
        
        # Count cells
        counts = adata.obs.groupby([donor_col, tissue_col, cell_type_col]).size()
        counts = counts.unstack(fill_value=0)
        
        # Compute frequencies
        freq = counts.div(counts.sum(axis=1), axis=0)
        
        # Reshape to wide format with tissue_celltype columns
        freq_wide = pd.DataFrame()
        for tissue in adata.obs[tissue_col].unique():
            tissue_data = freq.xs(tissue, level=1) if len(freq.index.levels) > 1 else freq
            tissue_data.columns = [f"{tissue}_{ct}_freq" for ct in tissue_data.columns]
            freq_wide = pd.concat([freq_wide, tissue_data], axis=1)
        
        print(f"  Computed frequencies: {freq_wide.shape[0]} donors x {freq_wide.shape[1]} features")
        return freq_wide
    
    def compute_gene_module_scores(
        self,
        adata: ad.AnnData,
        modules: Optional[Dict[str, List[str]]] = None
    ) -> ad.AnnData:
        """
        Compute gene module scores using Scanpy's score_genes
        
        Args:
            adata: AnnData object
            modules: Dictionary of module_name -> gene_list
                     If None, uses config modules
            
        Returns:
            AnnData with module scores in .obs
        """
        print("\nComputing gene module scores...")
        
        if modules is None:
            modules = self.gene_modules
        
        for module_name, gene_list in modules.items():
            # Filter genes present in data
            genes_present = [g for g in gene_list if g in adata.var_names]
            
            if len(genes_present) == 0:
                print(f"  Warning: No genes from {module_name} found in data")
                continue
            
            print(f"  {module_name}: {len(genes_present)}/{len(gene_list)} genes")
            
            # Score genes
            sc.tl.score_genes(
                adata,
                gene_list=genes_present,
                score_name=module_name,
                use_raw=False
            )
        
        print(f"  Module scores computed: {list(modules.keys())}")
        return adata
    
    def aggregate_module_scores(
        self,
        adata: ad.AnnData,
        donor_col: str = 'donor_id',
        tissue_col: str = 'tissue',
        cell_type_col: str = 'cell_type'
    ) -> pd.DataFrame:
        """
        Aggregate module scores per donor/tissue/cell_type
        
        Args:
            adata: AnnData with module scores
            donor_col: Column for donors
            tissue_col: Column for tissues
            cell_type_col: Column for cell types
            
        Returns:
            DataFrame with aggregated scores
        """
        print("\nAggregating module scores per donor...")
        
        # Get module score columns
        module_cols = list(self.gene_modules.keys())
        module_cols = [c for c in module_cols if c in adata.obs.columns]
        
        if len(module_cols) == 0:
            print("  Warning: No module scores found")
            return pd.DataFrame()
        
        # Group and aggregate
        grouped = adata.obs.groupby([donor_col, tissue_col, cell_type_col])
        
        # Mean of module scores
        agg_mean = grouped[module_cols].mean()
        
        # Reshape to wide format
        agg_wide = pd.DataFrame()
        for tissue in adata.obs[tissue_col].unique():
            for cell_type in adata.obs[cell_type_col].unique():
                try:
                    tissue_ct_data = agg_mean.xs((tissue, cell_type), level=(1, 2))
                    tissue_ct_data.columns = [
                        f"{tissue}_{cell_type}_{col}" for col in tissue_ct_data.columns
                    ]
                    agg_wide = pd.concat([agg_wide, tissue_ct_data], axis=1)
                except KeyError:
                    continue
        
        print(f"  Aggregated: {agg_wide.shape[0]} donors x {agg_wide.shape[1]} features")
        return agg_wide
    
    def compute_activation_markers(
        self,
        adata: ad.AnnData,
        markers: Optional[List[str]] = None,
        donor_col: str = 'donor_id',
        tissue_col: str = 'tissue',
        cell_type_col: str = 'cell_type'
    ) -> pd.DataFrame:
        """
        Compute mean expression of activation markers
        
        Args:
            adata: AnnData object
            markers: List of marker genes
            donor_col: Column for donors
            tissue_col: Column for tissues
            cell_type_col: Column for cell types
            
        Returns:
            DataFrame with marker expression
        """
        print("\nComputing activation marker expression...")
        
        if markers is None:
            markers = self.config['features']['activation_markers']
        
        # Filter markers present
        markers_present = [m for m in markers if m in adata.var_names]
        print(f"  Markers: {len(markers_present)}/{len(markers)} present")
        
        if len(markers_present) == 0:
            return pd.DataFrame()
        
        # Extract expression
        marker_expr = pd.DataFrame(
            adata[:, markers_present].X.toarray() if hasattr(adata.X, 'toarray') else adata[:, markers_present].X,
            columns=markers_present,
            index=adata.obs_names
        )
        
        # Add metadata
        marker_expr[donor_col] = adata.obs[donor_col].values
        marker_expr[tissue_col] = adata.obs[tissue_col].values
        marker_expr[cell_type_col] = adata.obs[cell_type_col].values
        
        # Aggregate
        grouped = marker_expr.groupby([donor_col, tissue_col, cell_type_col])
        agg_mean = grouped[markers_present].mean()
        
        # Reshape
        agg_wide = pd.DataFrame()
        for tissue in adata.obs[tissue_col].unique():
            for cell_type in adata.obs[cell_type_col].unique():
                try:
                    tissue_ct_data = agg_mean.xs((tissue, cell_type), level=(1, 2))
                    tissue_ct_data.columns = [
                        f"{tissue}_{cell_type}_{col}_expr" for col in tissue_ct_data.columns
                    ]
                    agg_wide = pd.concat([agg_wide, tissue_ct_data], axis=1)
                except KeyError:
                    continue
        
        print(f"  Activation markers: {agg_wide.shape[0]} donors x {agg_wide.shape[1]} features")
        return agg_wide
    
    def compute_clonotype_diversity(
        self,
        adata: ad.AnnData,
        clonotype_col: str = 'clonotype',
        donor_col: str = 'donor_id',
        tissue_col: str = 'tissue'
    ) -> pd.DataFrame:
        """
        Compute TCR/BCR clonotype diversity (Shannon entropy)
        
        Args:
            adata: AnnData with clonotype information
            clonotype_col: Column with clonotype IDs
            donor_col: Column for donors
            tissue_col: Column for tissues
            
        Returns:
            DataFrame with diversity metrics
        """
        print("\nComputing clonotype diversity...")
        
        if clonotype_col not in adata.obs.columns:
            print(f"  Warning: Column '{clonotype_col}' not found, skipping")
            return pd.DataFrame()
        
        diversity_list = []
        
        for donor in adata.obs[donor_col].unique():
            for tissue in adata.obs[tissue_col].unique():
                mask = (adata.obs[donor_col] == donor) & (adata.obs[tissue_col] == tissue)
                subset = adata.obs[mask]
                
                if len(subset) == 0:
                    continue
                
                # Count clonotypes
                clono_counts = subset[clonotype_col].value_counts()
                
                # Shannon entropy
                probs = clono_counts / clono_counts.sum()
                shannon = -np.sum(probs * np.log(probs + 1e-10))
                
                # Number of unique clonotypes
                n_clonotypes = len(clono_counts)
                
                # Clonal expansion (fraction of cells in top 10 clonotypes)
                top10_frac = clono_counts.head(10).sum() / clono_counts.sum()
                
                diversity_list.append({
                    donor_col: donor,
                    tissue_col: tissue,
                    f'{tissue}_shannon_entropy': shannon,
                    f'{tissue}_n_clonotypes': n_clonotypes,
                    f'{tissue}_top10_expansion': top10_frac
                })
        
        diversity_df = pd.DataFrame(diversity_list)
        diversity_df = diversity_df.set_index(donor_col)
        
        # Drop tissue column and pivot
        diversity_df = diversity_df.drop(columns=[tissue_col])
        
        print(f"  Clonotype diversity: {diversity_df.shape[0]} donors x {diversity_df.shape[1]} features")
        return diversity_df
    
    def aggregate_latent_features(
        self,
        adata: ad.AnnData,
        latent_key: str = 'X_scVI',
        donor_col: str = 'donor_id',
        tissue_col: str = 'tissue',
        cell_type_col: str = 'cell_type'
    ) -> pd.DataFrame:
        """
        Aggregate scVI latent representations per donor/tissue/cell_type
        
        Args:
            adata: AnnData with latent representation
            latent_key: Key in .obsm for latent representation
            donor_col: Column for donors
            tissue_col: Column for tissues
            cell_type_col: Column for cell types
            
        Returns:
            DataFrame with aggregated latent features
        """
        print("\nAggregating latent representations...")
        
        if latent_key not in adata.obsm.keys():
            raise ValueError(f"Latent key '{latent_key}' not found in adata.obsm")
        
        latent = adata.obsm[latent_key]
        n_latent = latent.shape[1]
        
        # Create DataFrame
        latent_df = pd.DataFrame(
            latent,
            columns=[f'latent_{i}' for i in range(n_latent)],
            index=adata.obs_names
        )
        
        # Add metadata
        latent_df[donor_col] = adata.obs[donor_col].values
        latent_df[tissue_col] = adata.obs[tissue_col].values
        latent_df[cell_type_col] = adata.obs[cell_type_col].values
        
        # Aggregate by mean
        grouped = latent_df.groupby([donor_col, tissue_col, cell_type_col])
        agg_mean = grouped[[f'latent_{i}' for i in range(n_latent)]].mean()
        
        # Reshape to wide format
        agg_wide = pd.DataFrame()
        for tissue in adata.obs[tissue_col].unique():
            for cell_type in adata.obs[cell_type_col].unique():
                try:
                    tissue_ct_data = agg_mean.xs((tissue, cell_type), level=(1, 2))
                    tissue_ct_data.columns = [
                        f"{tissue}_{cell_type}_{col}" for col in tissue_ct_data.columns
                    ]
                    agg_wide = pd.concat([agg_wide, tissue_ct_data], axis=1)
                except KeyError:
                    continue
        
        print(f"  Latent features: {agg_wide.shape[0]} donors x {agg_wide.shape[1]} features")
        return agg_wide
    
    def build_feature_matrix(
        self,
        adata: ad.AnnData,
        include_latent: bool = True,
        include_frequencies: bool = True,
        include_modules: bool = True,
        include_activation: bool = True,
        include_clonotypes: bool = False
    ) -> pd.DataFrame:
        """
        Build complete feature matrix for modeling
        
        Args:
            adata: AnnData with all computed features
            include_latent: Include scVI latent features
            include_frequencies: Include cell type frequencies
            include_modules: Include gene module scores
            include_activation: Include activation marker expression
            include_clonotypes: Include clonotype diversity metrics
            
        Returns:
            Complete feature matrix (donors x features)
        """
        print("\n" + "="*60)
        print("BUILDING FEATURE MATRIX")
        print("="*60)
        
        feature_dfs = []
        
        # Cell frequencies
        if include_frequencies:
            freq_df = self.compute_cell_frequencies(adata)
            feature_dfs.append(freq_df)
        
        # Gene modules
        if include_modules:
            adata = self.compute_gene_module_scores(adata)
            module_df = self.aggregate_module_scores(adata)
            if not module_df.empty:
                feature_dfs.append(module_df)
        
        # Activation markers
        if include_activation:
            activation_df = self.compute_activation_markers(adata)
            if not activation_df.empty:
                feature_dfs.append(activation_df)
        
        # Latent features
        if include_latent and 'X_scVI' in adata.obsm.keys():
            latent_df = self.aggregate_latent_features(adata)
            feature_dfs.append(latent_df)
        
        # Clonotype diversity
        if include_clonotypes:
            clonotype_df = self.compute_clonotype_diversity(adata)
            if not clonotype_df.empty:
                feature_dfs.append(clonotype_df)
        
        # Combine all features
        if len(feature_dfs) == 0:
            raise ValueError("No features computed!")
        
        feature_matrix = pd.concat(feature_dfs, axis=1)
        
        # Remove duplicate columns
        feature_matrix = feature_matrix.loc[:, ~feature_matrix.columns.duplicated()]
        
        # Handle missing values
        print(f"\nFeature matrix: {feature_matrix.shape[0]} donors x {feature_matrix.shape[1]} features")
        print(f"Missing values: {feature_matrix.isna().sum().sum()}")
        
        if feature_matrix.isna().sum().sum() > 0:
            print("  Filling missing values with 0")
            feature_matrix = feature_matrix.fillna(0)
        
        print("\n" + "="*60)
        print("FEATURE MATRIX COMPLETE")
        print("="*60)
        
        return feature_matrix


def engineer_features(
    adata: ad.AnnData,
    config_path: str = "config.yaml",
    save_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Convenience function to engineer all features
    
    Args:
        adata: Processed AnnData with annotations
        config_path: Path to config file
        save_path: Optional path to save feature matrix
        
    Returns:
        Feature matrix DataFrame
    """
    import yaml
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    engineer = FeatureEngineer(config)
    feature_matrix = engineer.build_feature_matrix(adata)
    
    if save_path:
        feature_matrix.to_csv(save_path)
        print(f"\nFeature matrix saved to {save_path}")
    
    return feature_matrix


if __name__ == "__main__":
    # Example usage
    adata = sc.read_h5ad("results/reference_with_latent.h5ad")
    
    feature_matrix = engineer_features(
        adata,
        config_path="config.yaml",
        save_path="results/feature_matrix.csv"
    )
    
    print("\nFeature engineering complete!")
    print(f"Features: {feature_matrix.shape}")
