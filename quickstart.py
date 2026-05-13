#!/usr/bin/env python
"""
Quick start script to demonstrate the complete ML pipeline.
Run this file to see both regression and classification examples.
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_generator import generate_classification_data, generate_regression_data
from models import RegressionModels, ClassificationModels, ModelTrainer
from evaluation import RegressionEvaluator, ClassificationEvaluator
from visualization import RegressionVisualizer, ClassificationVisualizer
import warnings
warnings.filterwarnings('ignore')


def demo_regression():
    """Demonstrate regression workflow."""
    print("\n" + "="*70)
    print("REGRESSION DEMO: Linear Regression vs Decision Tree vs Random Forest")
    print("="*70)
    
    # Generate data
    X_train, X_test, y_train, y_test = generate_regression_data(n_samples=150)
    
    # Train models
    models = {
        'Linear Regression': RegressionModels.linear_regression(),
        'Decision Tree': RegressionModels.decision_tree_regression(max_depth=5),
        'Random Forest': RegressionModels.random_forest_regression(n_estimators=50, max_depth=8)
    }
    
    evaluator = RegressionEvaluator()
    
    # Train and evaluate
    for name, model in models.items():
        trainer = ModelTrainer(scale_features=False)
        trainer.train(X_train, y_train, model)
        y_pred = trainer.predict(X_test)
        metrics = evaluator.evaluate(y_test, y_pred)
        
        print(f"\n{name}:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")


def demo_classification():
    """Demonstrate classification workflow."""
    print("\n" + "="*70)
    print("CLASSIFICATION DEMO: Decision Tree vs Random Forest")
    print("="*70)
    
    # Generate data
    X_train, X_test, y_train, y_test = generate_classification_data(n_samples=300)
    
    # Train models
    models = {
        'Decision Tree': ClassificationModels.decision_tree_classification(max_depth=5),
        'Random Forest': ClassificationModels.random_forest_classification(n_estimators=50, max_depth=8)
    }
    
    evaluator = ClassificationEvaluator()
    
    # Train and evaluate
    for name, model in models.items():
        trainer = ModelTrainer(scale_features=True)
        trainer.train(X_train, y_train, model)
        y_pred = trainer.predict(X_test)
        metrics = evaluator.evaluate(y_test, y_pred)
        
        print(f"\n{name}:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")


def main():
    """Run quick start demo."""
    print("\n" + "🚀 "*30)
    print("PREDICTIVE MODELING - QUICK START DEMO")
    print("🚀 "*30)
    
    demo_regression()
    demo_classification()
    
    print("\n" + "="*70)
    print("✓ DEMO COMPLETE!")
    print("="*70)
    print("\nNext steps:")
    print("1. Run full scripts: python src/train_regression.py")
    print("2. Open notebook:   jupyter notebook notebooks/Predictive_Modeling.ipynb")
    print("3. Explore modules: Check src/ directory for detailed code")
    print("\n")


if __name__ == "__main__":
    main()
