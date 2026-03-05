"""
Elastic Net regression models for tissue-blood immune cell mapping
Trains cell-type-specific predictive models with cross-validation
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from sklearn.linear_model import ElasticNetCV, ElasticNet
from sklearn.model_selection import LeaveOneOut, KFold, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr, spearmanr
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import warnings
warnings.filterwarnings('ignore')


class TissueBloodElasticNetMapper:
    """
    Elastic Net models for mapping PBMC features to tissue dysregulation
    """
    
    def __init__(self, config: dict):
        """
        Initialize mapper
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.enet_params = config['elastic_net']
        self.cell_types = config['features']['cell_types']
        self.models = {}
        self.scalers = {}
        self.feature_importance = {}
        
    def prepare_X_y(
        self,
        feature_matrix: pd.DataFrame,
        target_tissue: str = 'pLN',
        source_tissue: str = 'PBMC',
        cell_type: Optional[str] = None
    ) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        """
        Prepare feature (X) and target (y) matrices
        
        Args:
            feature_matrix: Full feature matrix (donors x features)
            target_tissue: Target tissue to predict
            source_tissue: Source tissue (blood)
            cell_type: Specific cell type to model (None = all cell types)
            
        Returns:
            Tuple of (X, y, feature_names)
        """
        # Select source features (PBMC)
        source_cols = [c for c in feature_matrix.columns if c.startswith(f'{source_tissue}_')]
        
        if cell_type:
            # Filter to specific cell type
            source_cols = [c for c in source_cols if f'_{cell_type}_' in c]
        
        X = feature_matrix[source_cols].copy()
        
        # Select target (tissue dysregulation)
        # For this example, we'll use cell frequency as target
        # You can replace with custom dysregulation scores
        target_col = f'{target_tissue}_{cell_type}_freq' if cell_type else None
        
        if target_col and target_col in feature_matrix.columns:
            y = feature_matrix[target_col].copy()
        else:
            # Use composite score or first available target
            target_cols = [c for c in feature_matrix.columns if c.startswith(f'{target_tissue}_')]
            if cell_type:
                target_cols = [c for c in target_cols if f'_{cell_type}_' in c]
            
            if len(target_cols) == 0:
                raise ValueError(f"No target columns found for {target_tissue}")
            
            # Use first available or compute composite
            y = feature_matrix[target_cols[0]].copy()
        
        # Remove rows with missing data
        valid_idx = X.notna().all(axis=1) & y.notna()
        X = X[valid_idx]
        y = y[valid_idx]
        
        feature_names = X.columns.tolist()
        
        return X, y, feature_names
    
    def train_model(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        cv_strategy: str = 'loocv',
        n_folds: int = 5,
        stratify_labels: Optional[pd.Series] = None
    ) -> Tuple[ElasticNetCV, StandardScaler, Dict]:
        """
        Train Elastic Net model with cross-validation
        
        Args:
            X: Feature matrix
            y: Target vector
            cv_strategy: 'loocv', 'kfold', or 'stratified'
            n_folds: Number of folds for k-fold CV
            stratify_labels: Labels for stratified CV
            
        Returns:
            Tuple of (trained_model, scaler, metrics)
        """
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
        
        # Set up cross-validation
        if cv_strategy == 'loocv':
            cv = LeaveOneOut()
        elif cv_strategy == 'stratified' and stratify_labels is not None:
            cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        else:
            cv = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        # Train Elastic Net with CV
        model = ElasticNetCV(
            l1_ratio=self.enet_params['l1_ratio'],
            n_alphas=self.enet_params['alphas'],
            cv=cv,
            max_iter=self.enet_params['max_iter'],
            n_jobs=self.enet_params['n_jobs'],
            random_state=42
        )
        
        model.fit(X_scaled, y)
        
        # Get predictions
        y_pred = model.predict(X_scaled)
        
        # Compute metrics
        metrics = {
            'r2': r2_score(y, y_pred),
            'pearson_r': pearsonr(y, y_pred)[0],
            'pearson_p': pearsonr(y, y_pred)[1],
            'spearman_r': spearmanr(y, y_pred)[0],
            'spearman_p': spearmanr(y, y_pred)[1],
            'mae': mean_absolute_error(y, y_pred),
            'rmse': np.sqrt(mean_squared_error(y, y_pred)),
            'best_alpha': model.alpha_,
            'best_l1_ratio': model.l1_ratio_,
            'n_features': X.shape[1],
            'n_samples': X.shape[0],
            'n_nonzero_coefs': np.sum(model.coef_ != 0)
        }
        
        # Cross-validated R²
        cv_scores = cross_val_score(
            model, X_scaled, y, cv=cv, scoring='r2', n_jobs=self.enet_params['n_jobs']
        )
        metrics['cv_r2_mean'] = cv_scores.mean()
        metrics['cv_r2_std'] = cv_scores.std()
        
        return model, scaler, metrics
    
    def train_cell_type_models(
        self,
        feature_matrix: pd.DataFrame,
        target_tissue: str = 'pLN',
        source_tissue: str = 'PBMC',
        disease_labels: Optional[pd.Series] = None
    ) -> Dict:
        """
        Train separate models for each cell type
        
        Args:
            feature_matrix: Full feature matrix
            target_tissue: Target tissue
            source_tissue: Source tissue
            disease_labels: Disease status for stratified CV
            
        Returns:
            Dictionary with results for each cell type
        """
        print("\n" + "="*60)
        print("TRAINING ELASTIC NET MODELS")
        print("="*60)
        
        results = {}
        
        for cell_type in self.cell_types:
            print(f"\n{cell_type}:")
            print("-" * 40)
            
            try:
                # Prepare data
                X, y, feature_names = self.prepare_X_y(
                    feature_matrix, target_tissue, source_tissue, cell_type
                )
                
                print(f"  Features: {X.shape[1]}, Samples: {X.shape[0]}")
                
                if X.shape[0] < 5:
                    print(f"  Skipping: insufficient samples")
                    continue
                
                # Train model
                cv_strategy = 'loocv' if X.shape[0] < 20 else 'kfold'
                model, scaler, metrics = self.train_model(
                    X, y, cv_strategy=cv_strategy, stratify_labels=disease_labels
                )
                
                # Store model
                self.models[cell_type] = model
                self.scalers[cell_type] = scaler
                
                # Feature importance
                importance = pd.Series(
                    model.coef_, index=feature_names
                ).sort_values(key=abs, ascending=False)
                self.feature_importance[cell_type] = importance
                
                # Store results
                results[cell_type] = {
                    'model': model,
                    'scaler': scaler,
                    'metrics': metrics,
                    'feature_importance': importance,
                    'feature_names': feature_names,
                    'X': X,
                    'y': y
                }
                
                # Print metrics
                print(f"  R² = {metrics['r2']:.3f}")
                print(f"  CV R² = {metrics['cv_r2_mean']:.3f} ± {metrics['cv_r2_std']:.3f}")
                print(f"  Pearson r = {metrics['pearson_r']:.3f} (p={metrics['pearson_p']:.2e})")
                print(f"  MAE = {metrics['mae']:.3f}")
                print(f"  Non-zero features: {metrics['n_nonzero_coefs']}/{metrics['n_features']}")
                print(f"  Best alpha = {metrics['best_alpha']:.4f}, l1_ratio = {metrics['best_l1_ratio']:.2f}")
                
                # Top features
                print(f"  Top 5 features:")
                for feat, coef in importance.head(5).items():
                    print(f"    {feat}: {coef:.3f}")
                
            except Exception as e:
                print(f"  Error: {e}")
                continue
        
        print("\n" + "="*60)
        print(f"TRAINED {len(results)} MODELS")
        print("="*60)
        
        return results
    
    def predict(
        self,
        X_new: pd.DataFrame,
        cell_type: str
    ) -> np.ndarray:
        """
        Make predictions on new data
        
        Args:
            X_new: New feature matrix
            cell_type: Cell type model to use
            
        Returns:
            Predictions array
        """
        if cell_type not in self.models:
            raise ValueError(f"No model trained for {cell_type}")
        
        model = self.models[cell_type]
        scaler = self.scalers[cell_type]
        
        # Scale features
        X_scaled = scaler.transform(X_new)
        
        # Predict
        y_pred = model.predict(X_scaled)
        
        return y_pred
    
    def compute_shap_values(
        self,
        cell_type: str,
        X: pd.DataFrame,
        max_display: int = 20
    ) -> np.ndarray:
        """
        Compute SHAP values for feature importance interpretation
        
        Args:
            cell_type: Cell type model
            X: Feature matrix
            max_display: Max features to display in plot
            
        Returns:
            SHAP values array
        """
        if cell_type not in self.models:
            raise ValueError(f"No model trained for {cell_type}")
        
        model = self.models[cell_type]
        scaler = self.scalers[cell_type]
        
        # Scale features
        X_scaled = scaler.transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
        
        # Create SHAP explainer
        explainer = shap.LinearExplainer(model, X_scaled)
        shap_values = explainer.shap_values(X_scaled)
        
        # Plot
        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(
            shap_values, X_scaled, 
            max_display=max_display,
            show=False
        )
        plt.tight_layout()
        plt.savefig(f"results/shap_{cell_type}.pdf", dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"SHAP plot saved: results/shap_{cell_type}.pdf")
        
        return shap_values
    
    def save_models(self, output_dir: str = "results/models"):
        """
        Save all trained models
        
        Args:
            output_dir: Directory to save models
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        for cell_type, model in self.models.items():
            # Save model
            model_path = f"{output_dir}/enet_{cell_type}.pkl"
            joblib.dump(model, model_path)
            
            # Save scaler
            scaler_path = f"{output_dir}/scaler_{cell_type}.pkl"
            joblib.dump(self.scalers[cell_type], scaler_path)
            
            # Save feature importance
            importance_path = f"{output_dir}/importance_{cell_type}.csv"
            self.feature_importance[cell_type].to_csv(importance_path)
        
        print(f"\nModels saved to {output_dir}/")
    
    def load_models(self, output_dir: str = "results/models"):
        """
        Load saved models
        
        Args:
            output_dir: Directory with saved models
        """
        import os
        
        for cell_type in self.cell_types:
            model_path = f"{output_dir}/enet_{cell_type}.pkl"
            scaler_path = f"{output_dir}/scaler_{cell_type}.pkl"
            
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                self.models[cell_type] = joblib.load(model_path)
                self.scalers[cell_type] = joblib.load(scaler_path)
                print(f"Loaded model for {cell_type}")


def train_elastic_net_models(
    feature_matrix: pd.DataFrame,
    target_tissue: str = 'pLN',
    source_tissue: str = 'PBMC',
    disease_labels: Optional[pd.Series] = None,
    config_path: str = "config.yaml"
) -> Tuple[TissueBloodElasticNetMapper, Dict]:
    """
    Convenience function to train all models
    
    Args:
        feature_matrix: Feature matrix from feature engineering
        target_tissue: Target tissue to predict
        source_tissue: Source tissue (blood)
        disease_labels: Optional disease status for stratified CV
        config_path: Path to config file
        
    Returns:
        Tuple of (mapper object, results dictionary)
    """
    import yaml
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize mapper
    mapper = TissueBloodElasticNetMapper(config)
    
    # Train models
    results = mapper.train_cell_type_models(
        feature_matrix,
        target_tissue=target_tissue,
        source_tissue=source_tissue,
        disease_labels=disease_labels
    )
    
    # Save models
    mapper.save_models()
    
    return mapper, results


if __name__ == "__main__":
    # Example usage
    feature_matrix = pd.read_csv("results/feature_matrix.csv", index_col=0)
    
    # Optional: load disease labels for stratified CV
    # disease_labels = pd.read_csv("metadata.csv", index_col=0)['disease_status']
    
    mapper, results = train_elastic_net_models(
        feature_matrix,
        target_tissue='pLN',
        source_tissue='PBMC',
        disease_labels=None
    )
    
    print("\nElastic Net models trained and saved!")
