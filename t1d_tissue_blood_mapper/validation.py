"""
Validation and visualization module
Comprehensive model evaluation and result visualization
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import permutation_test_score
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['font.size'] = 12
plt.rcParams['figure.dpi'] = 300


class ModelValidator:
    """
    Comprehensive validation and visualization for tissue-blood mapping models
    """
    
    def __init__(self, config: dict):
        """
        Initialize validator
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        
    def plot_predictions_vs_actual(
        self,
        results: Dict,
        save_prefix: str = "predictions"
    ):
        """
        Plot predicted vs actual for each cell type
        
        Args:
            results: Results dictionary from model training
            save_prefix: Prefix for saved figures
        """
        print("\nGenerating prediction plots...")
        
        n_models = len(results)
        n_cols = min(3, n_models)
        n_rows = int(np.ceil(n_models / n_cols))
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5*n_rows))
        axes = np.atleast_2d(axes).flatten()
        
        for idx, (cell_type, result) in enumerate(results.items()):
            ax = axes[idx]
            
            model = result['model']
            X = result['X']
            y = result['y']
            scaler = result['scaler']
            
            # Get predictions
            X_scaled = scaler.transform(X)
            y_pred = model.predict(X_scaled)
            
            # Plot
            ax.scatter(y, y_pred, alpha=0.6, s=80, edgecolors='k', linewidths=0.5)
            
            # Identity line
            min_val = min(y.min(), y_pred.min())
            max_val = max(y.max(), y_pred.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, alpha=0.7)
            
            # Metrics
            metrics = result['metrics']
            ax.text(
                0.05, 0.95,
                f"R² = {metrics['r2']:.3f}\n"
                f"Pearson r = {metrics['pearson_r']:.3f}\n"
                f"MAE = {metrics['mae']:.3f}",
                transform=ax.transAxes,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
            )
            
            ax.set_xlabel('Actual')
            ax.set_ylabel('Predicted')
            ax.set_title(cell_type, fontweight='bold')
            ax.grid(True, alpha=0.3)
        
        # Remove empty subplots
        for idx in range(len(results), len(axes)):
            fig.delaxes(axes[idx])
        
        plt.tight_layout()
        plt.savefig(f"results/{save_prefix}_scatter.pdf", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Saved: results/{save_prefix}_scatter.pdf")
    
    def plot_feature_importance(
        self,
        results: Dict,
        top_n: int = 15,
        save_prefix: str = "feature_importance"
    ):
        """
        Plot feature importance for each model
        
        Args:
            results: Results dictionary
            top_n: Number of top features to show
            save_prefix: Prefix for saved figures
        """
        print("\nGenerating feature importance plots...")
        
        for cell_type, result in results.items():
            importance = result['feature_importance'].head(top_n)
            
            fig, ax = plt.subplots(figsize=(10, 8))
            
            colors = ['red' if x < 0 else 'blue' for x in importance.values]
            importance.plot(kind='barh', ax=ax, color=colors, edgecolor='black', linewidth=0.5)
            
            ax.set_xlabel('Coefficient Value', fontweight='bold')
            ax.set_ylabel('Feature', fontweight='bold')
            ax.set_title(f'{cell_type}: Top {top_n} Features', fontweight='bold', fontsize=14)
            ax.axvline(0, color='black', linestyle='-', linewidth=0.8)
            ax.grid(True, alpha=0.3, axis='x')
            
            plt.tight_layout()
            plt.savefig(
                f"results/{save_prefix}_{cell_type}.pdf", 
                dpi=300, 
                bbox_inches='tight'
            )
            plt.close()
            print(f"  Saved: results/{save_prefix}_{cell_type}.pdf")
    
    def plot_cv_performance(
        self,
        results: Dict,
        save_prefix: str = "cv_performance"
    ):
        """
        Plot cross-validation performance summary
        
        Args:
            results: Results dictionary
            save_prefix: Prefix for saved figures
        """
        print("\nGenerating CV performance plot...")
        
        # Extract metrics
        cell_types = []
        r2_scores = []
        r2_stds = []
        pearson_rs = []
        maes = []
        
        for cell_type, result in results.items():
            metrics = result['metrics']
            cell_types.append(cell_type)
            r2_scores.append(metrics['cv_r2_mean'])
            r2_stds.append(metrics['cv_r2_std'])
            pearson_rs.append(metrics['pearson_r'])
            maes.append(metrics['mae'])
        
        # Create figure with subplots
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # R² with error bars
        axes[0].barh(cell_types, r2_scores, xerr=r2_stds, 
                     color='steelblue', edgecolor='black', linewidth=1)
        axes[0].set_xlabel('Cross-Validated R²', fontweight='bold')
        axes[0].set_title('Model Performance (R²)', fontweight='bold')
        axes[0].axvline(0, color='black', linewidth=0.8)
        axes[0].grid(True, alpha=0.3, axis='x')
        
        # Pearson correlation
        axes[1].barh(cell_types, pearson_rs, 
                     color='coral', edgecolor='black', linewidth=1)
        axes[1].set_xlabel('Pearson Correlation', fontweight='bold')
        axes[1].set_title('Correlation (Actual vs Predicted)', fontweight='bold')
        axes[1].axvline(0, color='black', linewidth=0.8)
        axes[1].grid(True, alpha=0.3, axis='x')
        
        # MAE
        axes[2].barh(cell_types, maes, 
                     color='lightgreen', edgecolor='black', linewidth=1)
        axes[2].set_xlabel('Mean Absolute Error', fontweight='bold')
        axes[2].set_title('Prediction Error (MAE)', fontweight='bold')
        axes[2].grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(f"results/{save_prefix}.pdf", dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Saved: results/{save_prefix}.pdf")
    
    def bootstrap_confidence_intervals(
        self,
        results: Dict,
        n_bootstrap: int = 1000,
        alpha: float = 0.05
    ) -> pd.DataFrame:
        """
        Compute bootstrap confidence intervals for model performance
        
        Args:
            results: Results dictionary
            n_bootstrap: Number of bootstrap samples
            alpha: Significance level
            
        Returns:
            DataFrame with confidence intervals
        """
        print(f"\nComputing bootstrap confidence intervals (n={n_bootstrap})...")
        
        ci_results = []
        
        for cell_type, result in results.items():
            X = result['X']
            y = result['y']
            model = result['model']
            scaler = result['scaler']
            
            # Bootstrap
            r2_bootstrap = []
            pearson_bootstrap = []
            
            for _ in range(n_bootstrap):
                # Sample with replacement
                idx = np.random.choice(len(y), size=len(y), replace=True)
                X_boot = X.iloc[idx]
                y_boot = y.iloc[idx]
                
                # Predict
                X_scaled = scaler.transform(X_boot)
                y_pred = model.predict(X_scaled)
                
                # Metrics
                r2_bootstrap.append(r2_score(y_boot, y_pred))
                pearson_bootstrap.append(stats.pearsonr(y_boot, y_pred)[0])
            
            # Confidence intervals
            r2_ci = np.percentile(r2_bootstrap, [100*alpha/2, 100*(1-alpha/2)])
            pearson_ci = np.percentile(pearson_bootstrap, [100*alpha/2, 100*(1-alpha/2)])
            
            ci_results.append({
                'cell_type': cell_type,
                'r2_mean': np.mean(r2_bootstrap),
                'r2_ci_lower': r2_ci[0],
                'r2_ci_upper': r2_ci[1],
                'pearson_mean': np.mean(pearson_bootstrap),
                'pearson_ci_lower': pearson_ci[0],
                'pearson_ci_upper': pearson_ci[1]
            })
        
        ci_df = pd.DataFrame(ci_results)
        ci_df.to_csv("results/bootstrap_confidence_intervals.csv", index=False)
        print(f"  Saved: results/bootstrap_confidence_intervals.csv")
        
        return ci_df
    
    def permutation_test(
        self,
        results: Dict,
        n_permutations: int = 100
    ) -> pd.DataFrame:
        """
        Perform permutation test to assess statistical significance
        
        Args:
            results: Results dictionary
            n_permutations: Number of permutations
            
        Returns:
            DataFrame with p-values
        """
        print(f"\nPerforming permutation tests (n={n_permutations})...")
        
        perm_results = []
        
        for cell_type, result in results.items():
            print(f"  {cell_type}...", end='')
            
            X = result['X']
            y = result['y']
            model = result['model']
            scaler = result['scaler']
            
            # Scale X
            X_scaled = scaler.transform(X)
            
            # Permutation test
            score, perm_scores, p_value = permutation_test_score(
                model, X_scaled, y,
                scoring='r2',
                cv=5,
                n_permutations=n_permutations,
                n_jobs=-1,
                random_state=42
            )
            
            perm_results.append({
                'cell_type': cell_type,
                'score': score,
                'p_value': p_value,
                'perm_mean': perm_scores.mean(),
                'perm_std': perm_scores.std()
            })
            
            print(f" p={p_value:.4f}")
        
        perm_df = pd.DataFrame(perm_results)
        perm_df.to_csv("results/permutation_test.csv", index=False)
        print(f"\n  Saved: results/permutation_test.csv")
        
        return perm_df
    
    def generate_summary_table(
        self,
        results: Dict,
        save_path: str = "results/model_summary.csv"
    ) -> pd.DataFrame:
        """
        Generate comprehensive summary table
        
        Args:
            results: Results dictionary
            save_path: Path to save summary
            
        Returns:
            Summary DataFrame
        """
        print("\nGenerating summary table...")
        
        summary_data = []
        
        for cell_type, result in results.items():
            metrics = result['metrics']
            
            summary_data.append({
                'Cell Type': cell_type,
                'N Samples': metrics['n_samples'],
                'N Features': metrics['n_features'],
                'N Non-zero Coefs': metrics['n_nonzero_coefs'],
                'R²': f"{metrics['r2']:.3f}",
                'CV R²': f"{metrics['cv_r2_mean']:.3f} ± {metrics['cv_r2_std']:.3f}",
                'Pearson r': f"{metrics['pearson_r']:.3f}",
                'Pearson p': f"{metrics['pearson_p']:.2e}",
                'Spearman ρ': f"{metrics['spearman_r']:.3f}",
                'MAE': f"{metrics['mae']:.3f}",
                'RMSE': f"{metrics['rmse']:.3f}",
                'Best Alpha': f"{metrics['best_alpha']:.4f}",
                'Best L1 Ratio': f"{metrics['best_l1_ratio']:.2f}"
            })
        
        summary_df = pd.DataFrame(summary_data)
        summary_df.to_csv(save_path, index=False)
        print(f"  Saved: {save_path}")
        
        return summary_df
    
    def validate_all(
        self,
        results: Dict,
        run_bootstrap: bool = True,
        run_permutation: bool = True,
        n_bootstrap: int = 1000,
        n_permutations: int = 100
    ):
        """
        Run all validation analyses
        
        Args:
            results: Results dictionary from model training
            run_bootstrap: Whether to run bootstrap CI
            run_permutation: Whether to run permutation test
            n_bootstrap: Number of bootstrap samples
            n_permutations: Number of permutations
        """
        print("\n" + "="*60)
        print("COMPREHENSIVE MODEL VALIDATION")
        print("="*60)
        
        # Summary table
        summary_df = self.generate_summary_table(results)
        print("\n" + summary_df.to_string(index=False))
        
        # Visualization
        self.plot_predictions_vs_actual(results)
        self.plot_feature_importance(results)
        self.plot_cv_performance(results)
        
        # Statistical tests
        if run_bootstrap:
            ci_df = self.bootstrap_confidence_intervals(
                results, n_bootstrap=n_bootstrap
            )
            print("\nBootstrap 95% Confidence Intervals:")
            print(ci_df.to_string(index=False))
        
        if run_permutation:
            perm_df = self.permutation_test(
                results, n_permutations=n_permutations
            )
            print("\nPermutation Test Results:")
            print(perm_df.to_string(index=False))
        
        print("\n" + "="*60)
        print("VALIDATION COMPLETE")
        print("="*60)


def validate_models(
    results: Dict,
    config_path: str = "config.yaml",
    run_bootstrap: bool = True,
    run_permutation: bool = False
):
    """
    Convenience function to validate all models
    
    Args:
        results: Results dictionary from model training
        config_path: Path to config file
        run_bootstrap: Whether to run bootstrap CI
        run_permutation: Whether to run permutation test (slow)
    """
    import yaml
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    validator = ModelValidator(config)
    validator.validate_all(
        results,
        run_bootstrap=run_bootstrap,
        run_permutation=run_permutation,
        n_bootstrap=config['validation']['n_bootstrap'],
        n_permutations=100  # Reduced for speed
    )


if __name__ == "__main__":
    # Example usage
    import pickle
    
    # Load results
    with open("results/model_results.pkl", "rb") as f:
        results = pickle.load(f)
    
    # Validate
    validate_models(results, run_bootstrap=True, run_permutation=False)
    
    print("\nValidation complete!")
