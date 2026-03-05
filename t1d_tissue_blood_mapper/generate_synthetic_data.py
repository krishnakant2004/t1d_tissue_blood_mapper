"""
Generate synthetic test data for T1D tissue-blood mapper
Creates realistic single-cell data with known ground truth
"""

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
from scipy.sparse import csr_matrix


def generate_synthetic_counts(
    n_cells: int,
    n_genes: int,
    mean_counts: int = 1000,
    sparsity: float = 0.7
):
    """
    Generate synthetic count matrix
    
    Args:
        n_cells: Number of cells
        n_genes: Number of genes
        mean_counts: Mean library size
        sparsity: Fraction of zeros
        
    Returns:
        Count matrix
    """
    # Generate from negative binomial
    counts = np.random.negative_binomial(
        n=5, 
        p=5/(5+mean_counts), 
        size=(n_cells, n_genes)
    )
    
    # Add sparsity
    mask = np.random.random((n_cells, n_genes)) < sparsity
    counts[mask] = 0
    
    return counts


def generate_synthetic_dataset(
    n_donors: int = 20,
    n_cells_per_donor: int = 500,
    n_genes: int = 2000,
    tissues: list = ['PBMC', 'pLN'],
    cell_types: list = ['CD8 T', 'CD4 T', 'Treg', 'NK', 'B', 'Monocyte'],
    disease_ratio: float = 0.5,
    dysregulation_strength: float = 2.0,
    seed: int = 42
):
    """
    Generate complete synthetic dataset
    
    Args:
        n_donors: Number of donors
        n_cells_per_donor: Cells per donor per tissue
        n_genes: Number of genes
        tissues: List of tissues
        cell_types: List of cell types
        disease_ratio: Fraction of T1D donors
        dysregulation_strength: Strength of tissue dysregulation
        seed: Random seed
        
    Returns:
        Dictionary of AnnData objects (one per tissue)
    """
    np.random.seed(seed)
    
    print("="*60)
    print("GENERATING SYNTHETIC T1D DATA")
    print("="*60)
    print(f"  Donors: {n_donors} (T1D: {int(n_donors*disease_ratio)})")
    print(f"  Cells per donor: {n_cells_per_donor}")
    print(f"  Genes: {n_genes}")
    print(f"  Tissues: {tissues}")
    print(f"  Cell types: {cell_types}")
    
    # Gene names
    gene_names = [f"Gene_{i}" for i in range(n_genes)]
    
    # Add marker genes
    module_genes = {
        'Module_14': ['TXK', 'IKZF1', 'CD8A', 'LEF1', 'TCF7'],
        'Module_6': ['CCL5', 'STAT4', 'NKG7', 'GZMA', 'GZMB'],
        'Module_5': ['IL7R', 'CD247', 'FYB1', 'LCK'],
        'Treg_stability': ['FOXP3', 'IL2RA', 'IKZF4', 'CTLA4'],
        'Activation': ['CD69', 'CD25', 'HLA-DR', 'Ki67']
    }
    
    # Replace some gene names with markers
    idx = 0
    for module, genes in module_genes.items():
        for gene in genes:
            if idx < n_genes:
                gene_names[idx] = gene
                idx += 1
    
    # Generate donor metadata
    donor_ids = [f"Donor_{i:02d}" for i in range(n_donors)]
    disease_status = ['T1D' if i < int(n_donors*disease_ratio) else 'Healthy' 
                     for i in range(n_donors)]
    
    # Store datasets
    datasets = {}
    
    for tissue in tissues:
        print(f"\nGenerating {tissue} data...")
        
        all_counts = []
        all_obs = []
        
        for donor_idx, donor_id in enumerate(donor_ids):
            is_disease = disease_status[donor_idx] == 'T1D'
            
            # Cell type proportions
            cell_type_props = np.random.dirichlet(np.ones(len(cell_types)) * 2)
            
            # Dysregulation: change proportions in diseased tissue
            if is_disease and tissue != 'PBMC':
                # Increase CD8 T, decrease Treg
                if 'CD8 T' in cell_types:
                    cd8_idx = cell_types.index('CD8 T')
                    cell_type_props[cd8_idx] *= dysregulation_strength
                if 'Treg' in cell_types:
                    treg_idx = cell_types.index('Treg')
                    cell_type_props[treg_idx] /= dysregulation_strength
                
                # Renormalize
                cell_type_props /= cell_type_props.sum()
            
            # Generate cells
            n_cells_donor = n_cells_per_donor
            cell_type_labels = np.random.choice(
                cell_types, 
                size=n_cells_donor, 
                p=cell_type_props
            )
            
            # Generate counts
            counts = generate_synthetic_counts(n_cells_donor, n_genes)
            
            # Add cell-type-specific expression
            for ct_idx, ct in enumerate(cell_types):
                ct_mask = cell_type_labels == ct
                n_ct_cells = ct_mask.sum()
                
                if n_ct_cells == 0:
                    continue
                
                # Increase expression of marker genes
                marker_idx = ct_idx * 10 % n_genes  # Simplified
                counts[ct_mask, marker_idx:marker_idx+5] *= 3
            
            # Add dysregulation signature in diseased tissue
            if is_disease and tissue != 'PBMC':
                # Module 6 up, Module 14 down
                module6_idx = [gene_names.index(g) for g in module_genes['Module_6'] 
                              if g in gene_names]
                module14_idx = [gene_names.index(g) for g in module_genes['Module_14'] 
                               if g in gene_names]
                
                if len(module6_idx) > 0:
                    counts[:, module6_idx] *= 2  # Up-regulated
                if len(module14_idx) > 0:
                    counts[:, module14_idx] //= 2  # Down-regulated
            
            all_counts.append(counts)
            
            # Cell metadata
            obs_donor = pd.DataFrame({
                'donor_id': [donor_id] * n_cells_donor,
                'disease_status': [disease_status[donor_idx]] * n_cells_donor,
                'cell_type': cell_type_labels,
                'tissue': [tissue] * n_cells_donor
            })
            all_obs.append(obs_donor)
        
        # Combine all donors
        X = np.vstack(all_counts)
        obs = pd.concat(all_obs, ignore_index=True)
        var = pd.DataFrame(index=gene_names)
        
        # Create AnnData
        adata = ad.AnnData(
            X=csr_matrix(X, dtype=np.float32),
            obs=obs,
            var=var
        )
        
        datasets[tissue] = adata
        print(f"  {tissue}: {adata.n_obs} cells, {adata.n_vars} genes")
    
    return datasets, donor_ids, disease_status


def save_synthetic_data(
    datasets: dict,
    output_dir: str = "data/synthetic"
):
    """Save synthetic datasets"""
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print("\nSaving synthetic data...")
    for tissue, adata in datasets.items():
        filename = f"{output_dir}/{tissue.lower()}_anndata.h5ad"
        adata.write(filename)
        print(f"  Saved: {filename}")
    
    print("\n✓ Synthetic data generation complete!")


def create_config_for_synthetic(output_path: str = "config_synthetic.yaml"):
    """Create config file for synthetic data"""
    config = {
        'data': {
            'pbmc_path': 'data/synthetic/pbmc_anndata.h5ad',
            'pln_path': 'data/synthetic/pln_anndata.h5ad',
            'mln_path': None,
            'spleen_path': None,
            'output_dir': 'results_synthetic/'
        },
        'qc': {
            'min_genes': 50,
            'min_cells': 3,
            'max_mt_percent': 20,
            'min_counts': 100,
            'target_sum': 10000
        },
        'scarches': {
            'n_latent': 20,
            'n_hidden': 64,
            'n_layers': 2,
            'dropout_rate': 0.1,
            'dispersion': 'gene',
            'gene_likelihood': 'nb',
            'max_epochs_ref': 100,
            'max_epochs_query': 50,
            'batch_size': 128,
            'early_stopping': True,
            'early_stopping_patience': 15,
            'lr': 0.001
        },
        'features': {
            'gene_modules': {
                'Module_14': ['TXK', 'IKZF1', 'CD8A', 'LEF1', 'TCF7'],
                'Module_6': ['CCL5', 'STAT4', 'NKG7', 'GZMA', 'GZMB'],
                'Module_5': ['IL7R', 'CD247', 'FYB1', 'LCK'],
                'Treg_stability': ['FOXP3', 'IL2RA', 'IKZF4', 'CTLA4']
            },
            'cell_types': ['CD8 T', 'CD4 T', 'Treg', 'NK', 'B', 'Monocyte'],
            'activation_markers': ['CD69', 'CD25', 'HLA-DR', 'Ki67']
        },
        'elastic_net': {
            'l1_ratio': [0.1, 0.5, 0.9],
            'alphas': 50,
            'cv_folds': 'loocv',
            'max_iter': 5000,
            'n_jobs': -1
        },
        'targets': {
            'type': 'composite',
            'composite_weights': {
                'frequency': 0.3,
                'activation': 0.4,
                'gene_modules': 0.3
            }
        },
        'validation': {
            'test_size': 0.2,
            'n_bootstrap': 500,
            'stratify_by': 'disease_status'
        },
        'plotting': {
            'figsize': [10, 8],
            'dpi': 300,
            'format': 'pdf',
            'style': 'seaborn-v0_8-darkgrid'
        }
    }
    
    import yaml
    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"\n✓ Config saved to {output_path}")


def main():
    """Generate synthetic data and run test"""
    print("\n" + "="*60)
    print("SYNTHETIC DATA GENERATOR FOR T1D MAPPER")
    print("="*60 + "\n")
    
    # Generate data
    datasets, donor_ids, disease_status = generate_synthetic_dataset(
        n_donors=20,
        n_cells_per_donor=500,
        n_genes=2000,
        tissues=['PBMC', 'pLN'],
        disease_ratio=0.5,
        dysregulation_strength=2.0,
        seed=42
    )
    
    # Save
    save_synthetic_data(datasets, output_dir="data/synthetic")
    
    # Create config
    create_config_for_synthetic("config_synthetic.yaml")
    
    # Print ground truth
    print("\n" + "="*60)
    print("GROUND TRUTH (for validation)")
    print("="*60)
    print("\nDonor Status:")
    for donor, status in zip(donor_ids, disease_status):
        print(f"  {donor}: {status}")
    
    print("\nExpected findings:")
    print("  • T1D donors: CD8 T ↑ in pLN, Treg ↓ in pLN")
    print("  • Module 6 (CCL5, STAT4, NKG7) ↑ in T1D pLN")
    print("  • Module 14 (TXK, IKZF1) ↓ in T1D pLN")
    print("  • PBMC: minimal dysregulation")
    
    print("\n" + "="*60)
    print("TEST PIPELINE WITH:")
    print("  python main_pipeline.py --config config_synthetic.yaml")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
