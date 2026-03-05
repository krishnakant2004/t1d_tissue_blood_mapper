#!/usr/bin/env python3
"""
Installation verification script for T1D Tissue-Blood Mapper
Tests that all dependencies are correctly installed
"""

import sys

def test_imports():
    """Test all required imports"""
    print("Testing package imports...")
    print("-" * 60)
    
    tests = []
    
    # Core scientific
    try:
        import numpy as np
        print(f"✓ numpy {np.__version__}")
        tests.append(True)
    except ImportError as e:
        print(f"✗ numpy: {e}")
        tests.append(False)
    
    try:
        import pandas as pd
        print(f"✓ pandas {pd.__version__}")
        tests.append(True)
    except ImportError as e:
        print(f"✗ pandas: {e}")
        tests.append(False)
    
    try:
        import scipy
        print(f"✓ scipy {scipy.__version__}")
        tests.append(True)
    except ImportError as e:
        print(f"✗ scipy: {e}")
        tests.append(False)
    
    # Single-cell
    try:
        import scanpy as sc
        print(f"✓ scanpy {sc.__version__}")
        tests.append(True)
    except ImportError as e:
        print(f"✗ scanpy: {e}")
        tests.append(False)
    
    try:
        import anndata
        print(f"✓ anndata {anndata.__version__}")
        tests.append(True)
    except ImportError as e:
        print(f"✗ anndata: {e}")
        tests.append(False)
    
    try:
        import scvi
        print(f"✓ scvi-tools {scvi.__version__}")
        tests.append(True)
    except ImportError as e:
        print(f"✗ scvi-tools: {e}")
        tests.append(False)
    
    # Machine learning
    try:
        import sklearn
        print(f"✓ scikit-learn {sklearn.__version__}")
        tests.append(True)
    except ImportError as e:
        print(f"✗ scikit-learn: {e}")
        tests.append(False)
    
    try:
        import shap
        print(f"✓ shap {shap.__version__}")
        tests.append(True)
    except ImportError as e:
        print(f"✗ shap: {e}")
        tests.append(False)
    
    # Visualization
    try:
        import matplotlib
        print(f"✓ matplotlib {matplotlib.__version__}")
        tests.append(True)
    except ImportError as e:
        print(f"✗ matplotlib: {e}")
        tests.append(False)
    
    try:
        import seaborn as sns
        print(f"✓ seaborn {sns.__version__}")
        tests.append(True)
    except ImportError as e:
        print(f"✗ seaborn: {e}")
        tests.append(False)
    
    # Utilities
    try:
        import yaml
        print(f"✓ pyyaml")
        tests.append(True)
    except ImportError as e:
        print(f"✗ pyyaml: {e}")
        tests.append(False)
    
    return all(tests)


def test_custom_modules():
    """Test custom module imports"""
    print("\n" + "="*60)
    print("Testing custom modules...")
    print("-" * 60)
    
    tests = []
    
    try:
        from preprocessing import T1DDataPreprocessor
        print("✓ preprocessing.py")
        tests.append(True)
    except Exception as e:
        print(f"✗ preprocessing.py: {e}")
        tests.append(False)
    
    try:
        from scarches_training import scArchesTrainer
        print("✓ scarches_training.py")
        tests.append(True)
    except Exception as e:
        print(f"✗ scarches_training.py: {e}")
        tests.append(False)
    
    try:
        from feature_engineering import FeatureEngineer
        print("✓ feature_engineering.py")
        tests.append(True)
    except Exception as e:
        print(f"✗ feature_engineering.py: {e}")
        tests.append(False)
    
    try:
        from elastic_net_models import TissueBloodElasticNetMapper
        print("✓ elastic_net_models.py")
        tests.append(True)
    except Exception as e:
        print(f"✗ elastic_net_models.py: {e}")
        tests.append(False)
    
    try:
        from validation import ModelValidator
        print("✓ validation.py")
        tests.append(True)
    except Exception as e:
        print(f"✗ validation.py: {e}")
        tests.append(False)
    
    try:
        from main_pipeline import T1DTissueBloodPipeline
        print("✓ main_pipeline.py")
        tests.append(True)
    except Exception as e:
        print(f"✗ main_pipeline.py: {e}")
        tests.append(False)
    
    return all(tests)


def test_config():
    """Test configuration file"""
    print("\n" + "="*60)
    print("Testing configuration...")
    print("-" * 60)
    
    try:
        import yaml
        with open("config.yaml", 'r') as f:
            config = yaml.safe_load(f)
        
        # Check required sections
        required_sections = ['data', 'qc', 'scarches', 'features', 'elastic_net']
        for section in required_sections:
            if section in config:
                print(f"✓ config.yaml: {section} section found")
            else:
                print(f"✗ config.yaml: {section} section missing")
                return False
        
        return True
    except Exception as e:
        print(f"✗ config.yaml: {e}")
        return False


def main():
    """Run all tests"""
    print("\n" + "="*60)
    print("="*60)
    print(" "*10 + "T1D TISSUE-BLOOD MAPPER")
    print(" "*12 + "Installation Verification")
    print("="*60)
    print("="*60 + "\n")
    
    # Test dependencies
    deps_ok = test_imports()
    
    # Test custom modules
    modules_ok = test_custom_modules()
    
    # Test config
    config_ok = test_config()
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    if deps_ok:
        print("✓ All dependencies installed correctly")
    else:
        print("✗ Some dependencies missing - run: pip install -r requirements.txt")
    
    if modules_ok:
        print("✓ All custom modules working")
    else:
        print("✗ Some custom modules have issues")
    
    if config_ok:
        print("✓ Configuration file valid")
    else:
        print("✗ Configuration file has issues")
    
    print()
    
    if deps_ok and modules_ok and config_ok:
        print("🎉 Installation successful! Ready to run pipeline.")
        print("\nNext steps:")
        print("  1. Test with synthetic data:")
        print("     python generate_synthetic_data.py")
        print("  2. Run pipeline:")
        print("     python main_pipeline.py --config config_synthetic.yaml")
        print()
        return 0
    else:
        print("❌ Installation incomplete. Please fix issues above.")
        print()
        return 1


if __name__ == "__main__":
    sys.exit(main())
