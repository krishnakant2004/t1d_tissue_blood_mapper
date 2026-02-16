"""
Data preprocessing module for T1D tissue-blood immune cell mapping
Handles quality control, normalization, and data integration
"""

import scanpy as sc
import anndata as ad
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


class T1DDataPreprocessor:
    """
    Preprocessing pipeline for single-cell data from multiple tissues
    """
    
    def __init__(self, config: dict):
        """
        Initialize preprocessor with configuration
        
        Args:
            config: Dictionary with QC parameters
        """
        self.config = config
        self.qc_params = config['qc']
        
    def load_data(self, tissue_paths: Dict[str, str]) -> Dict[str, ad.AnnData]:
        """
        Load single-cell data from multiple tissues
        
        Args:
            tissue_paths: Dictionary mapping tissue names to file paths
            
        Returns:
            Dictionary of AnnData objects
        """
        print("Loading data from tissues...")
        data_dict = {}
        
        for tissue_name, path in tissue_paths.items():
            try:
                adata = sc.read_h5ad(path)
                print(f"  {tissue_name}: {adata.n_obs} cells, {adata.n_vars} genes")
                data_dict[tissue_name] = adata
            except Exception as e:
                print(f"  Warning: Could not load {tissue_name} from {path}: {e}")
                
        return data_dict
    
    def quality_control(self, adata: ad.AnnData, tissue_name: str) -> ad.AnnData:
        """
        Apply quality control filters
        
        Args:
            adata: AnnData object
            tissue_name: Name of tissue (for logging)
            
        Returns:
            Filtered AnnData object
        """
        print(f"\nQuality control for {tissue_name}...")
        print(f"  Initial: {adata.n_obs} cells")
        
        # Calculate QC metrics
        adata.var['mt'] = adata.var_names.str.startswith('MT-')
        sc.pp.calculate_qc_metrics(
            adata, qc_vars=['mt'], percent_top=None, log1p=False, inplace=True
        )
        
        # Filter cells
        sc.pp.filter_cells(adata, min_genes=self.qc_params['min_genes'])
        print(f"  After min_genes filter: {adata.n_obs} cells")
        
        adata = adata[adata.obs.n_genes_by_counts < 6000, :]
        adata = adata[adata.obs.pct_counts_mt < self.qc_params['max_mt_percent'], :]
        print(f"  After MT% filter: {adata.n_obs} cells")
        
        adata = adata[adata.obs.total_counts > self.qc_params['min_counts'], :]
        print(f"  After min_counts filter: {adata.n_obs} cells")
        
        # Filter genes
        sc.pp.filter_genes(adata, min_cells=self.qc_params['min_cells'])
        print(f"  Final: {adata.n_obs} cells, {adata.n_vars} genes")
        
        return adata
    
    def normalize_and_log(self, adata: ad.AnnData) -> ad.AnnData:
        """
        Normalize counts and log-transform
        
        Args:
            adata: AnnData object
            
        Returns:
            Normalized AnnData object
        """
        # Store raw counts
        adata.layers['counts'] = adata.X.copy()
        
        # Normalize to target sum
        sc.pp.normalize_total(
            adata, target_sum=self.qc_params['target_sum']
        )
        
        # Log transform
        sc.pp.log1p(adata)
        
        return adata
    
    def find_variable_genes(self, adata: ad.AnnData, n_top_genes: int = 3000) -> ad.AnnData:
        """
        Identify highly variable genes
        
        Args:
            adata: AnnData object
            n_top_genes: Number of variable genes to select
            
        Returns:
            AnnData with HVG information
        """
        sc.pp.highly_variable_genes(
            adata,
            n_top_genes=n_top_genes,
            subset=False,  # Don't subset yet
            layer=None,
            flavor='seurat_v3',
            batch_key='donor_id' if 'donor_id' in adata.obs.columns else None
        )
        
        return adata
    
    def integrate_tissues(
        self, 
        data_dict: Dict[str, ad.AnnData],
        donor_column: str = 'donor_id'
    ) -> ad.AnnData:
        """
        Integrate multiple tissues into single AnnData object
        
        Args:
            data_dict: Dictionary of tissue AnnData objects
            donor_column: Column name for donor IDs
            
        Returns:
            Integrated AnnData object
        """
        print("\nIntegrating tissues...")
        
        # Add tissue labels
        for tissue_name, adata in data_dict.items():
            adata.obs['tissue'] = tissue_name
            
        # Find common genes
        common_genes = set(data_dict[list(data_dict.keys())[0]].var_names)
        for tissue_name, adata in data_dict.items():
            common_genes = common_genes.intersection(set(adata.var_names))
        common_genes = sorted(list(common_genes))
        print(f"  Common genes across tissues: {len(common_genes)}")
        
        # Subset to common genes
        for tissue_name in data_dict.keys():
            data_dict[tissue_name] = data_dict[tissue_name][:, common_genes]
        
        # Concatenate
        adata_integrated = ad.concat(
            data_dict.values(),
            label='tissue_source',
            keys=data_dict.keys(),
            index_unique='_'
        )
        
        print(f"  Integrated: {adata_integrated.n_obs} cells, {adata_integrated.n_vars} genes")
        print(f"  Tissues: {adata_integrated.obs['tissue'].value_counts().to_dict()}")
        
        # Check for paired samples
        if donor_column in adata_integrated.obs.columns:
            donor_tissue_counts = adata_integrated.obs.groupby(
                [donor_column, 'tissue']
            ).size().unstack(fill_value=0)
            print(f"\n  Donor-tissue matrix:\n{donor_tissue_counts}")
            
            # Identify paired donors
            paired_donors = donor_tissue_counts[
                (donor_tissue_counts > 0).sum(axis=1) > 1
            ].index.tolist()
            print(f"  Paired donors (multiple tissues): {len(paired_donors)}")
            adata_integrated.uns['paired_donors'] = paired_donors
        
        return adata_integrated
    
    def prepare_for_scvi(
        self, 
        adata: ad.AnnData,
        batch_key: str = 'tissue',
        labels_key: Optional[str] = 'cell_type'
    ) -> ad.AnnData:
        """
        Prepare data for scVI/scArches training
        
        Args:
            adata: Integrated AnnData object
            batch_key: Column for batch correction
            labels_key: Column for cell type labels
            
        Returns:
            Prepared AnnData object
        """
        print("\nPreparing data for scVI...")
        
        # Subset to highly variable genes
        if 'highly_variable' in adata.var.columns:
            adata_hvg = adata[:, adata.var['highly_variable']].copy()
            print(f"  Using {adata_hvg.n_vars} highly variable genes")
        else:
            print("  Warning: No HVG information, using all genes")
            adata_hvg = adata.copy()
        
        # Ensure required columns exist
        if batch_key not in adata_hvg.obs.columns:
            raise ValueError(f"Batch key '{batch_key}' not found in adata.obs")
        
        if labels_key and labels_key not in adata_hvg.obs.columns:
            print(f"  Warning: Labels key '{labels_key}' not found, skipping")
            labels_key = None
        
        # Setup anndata for scvi-tools
        import scvi
        scvi.model.SCVI.setup_anndata(
            adata_hvg,
            layer='counts',
            batch_key=batch_key,
            labels_key=labels_key
        )
        
        print("  Data prepared for scVI")
        return adata_hvg
    
    def preprocess_pipeline(
        self,
        tissue_paths: Dict[str, str],
        donor_column: str = 'donor_id',
        batch_key: str = 'tissue',
        labels_key: str = 'cell_type'
    ) -> Tuple[ad.AnnData, Dict[str, ad.AnnData]]:
        """
        Complete preprocessing pipeline
        
        Args:
            tissue_paths: Dictionary mapping tissue names to file paths
            donor_column: Column name for donor IDs
            batch_key: Column for batch correction
            labels_key: Column for cell type labels
            
        Returns:
            Tuple of (integrated_adata, tissue_dict)
        """
        print("="*60)
        print("T1D TISSUE-BLOOD MAPPER: PREPROCESSING PIPELINE")
        print("="*60)
        
        # Load data
        data_dict = self.load_data(tissue_paths)
        
        # QC each tissue
        for tissue_name in data_dict.keys():
            data_dict[tissue_name] = self.quality_control(
                data_dict[tissue_name], tissue_name
            )
        
        # Normalize
        for tissue_name in data_dict.keys():
            data_dict[tissue_name] = self.normalize_and_log(
                data_dict[tissue_name]
            )
        
        # Find HVGs per tissue
        for tissue_name in data_dict.keys():
            data_dict[tissue_name] = self.find_variable_genes(
                data_dict[tissue_name]
            )
        
        # Integrate
        adata_integrated = self.integrate_tissues(data_dict, donor_column)
        
        # Find HVGs on integrated data
        adata_integrated = self.find_variable_genes(adata_integrated, n_top_genes=3000)
        
        # Prepare for scVI
        adata_integrated = self.prepare_for_scvi(
            adata_integrated, batch_key, labels_key
        )
        
        print("\n" + "="*60)
        print("PREPROCESSING COMPLETE")
        print("="*60)
        
        return adata_integrated, data_dict


def load_and_preprocess(config_path: str = "config.yaml") -> Tuple[ad.AnnData, Dict]:
    """
    Convenience function to load config and run preprocessing
    
    Args:
        config_path: Path to YAML config file
        
    Returns:
        Tuple of (integrated_adata, tissue_dict)
    """
    import yaml
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Build tissue paths dict
    tissue_paths = {}
    if config['data']['pbmc_path']:
        tissue_paths['PBMC'] = config['data']['pbmc_path']
    if config['data']['pln_path']:
        tissue_paths['pLN'] = config['data']['pln_path']
    if config['data'].get('mln_path'):
        tissue_paths['mLN'] = config['data']['mln_path']
    if config['data'].get('spleen_path'):
        tissue_paths['Spleen'] = config['data']['spleen_path']
    
    preprocessor = T1DDataPreprocessor(config)
    return preprocessor.preprocess_pipeline(tissue_paths)


if __name__ == "__main__":
    # Example usage
    adata_integrated, tissue_dict = load_and_preprocess("config.yaml")
    
    # Save preprocessed data
    adata_integrated.write("results/preprocessed_integrated.h5ad")
    print("\nPreprocessed data saved to results/preprocessed_integrated.h5ad")
