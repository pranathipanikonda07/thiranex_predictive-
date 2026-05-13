"""
Main training script for regression models.
Demonstrates training and evaluation of Linear Regression, Decision Trees, and Random Forests.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_generator import generate_regression_data
from models import RegressionModels, ModelTrainer
from evaluation import RegressionEvaluator
from visualization import RegressionVisualizer
import matplotlib.pyplot as plt


def main():
    """Main function to train and evaluate regression models."""
    
    print("\n" + "=" * 70)
    print("REGRESSION MODEL TRAINING AND EVALUATION")
    print("=" * 70 + "\n")
    
    # Generate data
    print("Generating synthetic regression dataset...")
    X_train, X_test, y_train, y_test = generate_regression_data(
        n_samples=200, n_features=10, random_state=42
    )
    print(f"Training set: {X_train.shape}, Test set: {X_test.shape}\n")
    
    # Initialize evaluator and visualizer
    evaluator = RegressionEvaluator()
    visualizer = RegressionVisualizer()
    
    # Dictionary to store results
    results = {}
    
    # ==================== Linear Regression ====================
    print("Training Linear Regression...")
    lr_model = RegressionModels.linear_regression()
    trainer_lr = ModelTrainer(scale_features=False)
    trainer_lr.train(X_train, y_train, lr_model)
    
    y_pred_lr = trainer_lr.predict(X_test)
    metrics_lr = evaluator.evaluate(y_test, y_pred_lr)
    results['Linear Regression'] = metrics_lr
    print(f"Linear Regression - R² Score: {metrics_lr['R2_Score']:.4f}")
    
    # ==================== Decision Tree Regression ====================
    print("\nTraining Decision Tree Regression...")
    dt_model = RegressionModels.decision_tree_regression(max_depth=5)
    trainer_dt = ModelTrainer(scale_features=False)
    trainer_dt.train(X_train, y_train, dt_model)
    
    y_pred_dt = trainer_dt.predict(X_test)
    metrics_dt = evaluator.evaluate(y_test, y_pred_dt)
    results['Decision Tree'] = metrics_dt
    print(f"Decision Tree - R² Score: {metrics_dt['R2_Score']:.4f}")
    
    # ==================== Random Forest Regression ====================
    print("\nTraining Random Forest Regression...")
    rf_model = RegressionModels.random_forest_regression(n_estimators=100, max_depth=10)
    trainer_rf = ModelTrainer(scale_features=False)
    trainer_rf.train(X_train, y_train, rf_model)
    
    y_pred_rf = trainer_rf.predict(X_test)
    metrics_rf = evaluator.evaluate(y_test, y_pred_rf)
    results['Random Forest'] = metrics_rf
    print(f"Random Forest - R² Score: {metrics_rf['R2_Score']:.4f}")
    
    # ==================== Results Summary ====================
    print("\n" + "=" * 70)
    print("MODEL COMPARISON - RESULTS SUMMARY")
    print("=" * 70)
    
    for model_name, metrics in results.items():
        print(f"\n{model_name}:")
        for metric_name, value in metrics.items():
            print(f"  {metric_name}: {value:.4f}")
    
    # ==================== Visualizations ====================
    print("\n" + "=" * 70)
    print("GENERATING VISUALIZATIONS")
    print("=" * 70 + "\n")
    
    # Create output directory if it doesn't exist
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs')
    os.makedirs(output_dir, exist_ok=True)
    
    # Linear Regression visualization
    print("Saving Linear Regression plots...")
    fig1 = visualizer.plot_predictions(
        y_test, y_pred_lr, 
        title="Linear Regression: Actual vs Predicted",
        save_path=os.path.join(output_dir, 'lr_predictions.png')
    )
    
    fig2 = visualizer.plot_residuals(
        y_test, y_pred_lr,
        title="Linear Regression: Residuals",
        save_path=os.path.join(output_dir, 'lr_residuals.png')
    )
    
    # Decision Tree visualization
    print("Saving Decision Tree plots...")
    fig3 = visualizer.plot_predictions(
        y_test, y_pred_dt,
        title="Decision Tree: Actual vs Predicted",
        save_path=os.path.join(output_dir, 'dt_predictions.png')
    )
    
    fig4 = visualizer.plot_residuals(
        y_test, y_pred_dt,
        title="Decision Tree: Residuals",
        save_path=os.path.join(output_dir, 'dt_residuals.png')
    )
    
    # Random Forest visualization
    print("Saving Random Forest plots...")
    fig5 = visualizer.plot_predictions(
        y_test, y_pred_rf,
        title="Random Forest: Actual vs Predicted",
        save_path=os.path.join(output_dir, 'rf_predictions.png')
    )
    
    fig6 = visualizer.plot_residuals(
        y_test, y_pred_rf,
        title="Random Forest: Residuals",
        save_path=os.path.join(output_dir, 'rf_residuals.png')
    )
    
    # Feature importance for tree-based models
    print("Saving Feature Importance plots...")
    fig7 = visualizer.plot_feature_importance(
        dt_model.feature_importances_,
        feature_names=[f"Feature {i}" for i in range(X_train.shape[1])],
        top_n=10,
        title="Decision Tree: Feature Importance",
        save_path=os.path.join(output_dir, 'dt_feature_importance.png')
    )
    
    fig8 = visualizer.plot_feature_importance(
        rf_model.feature_importances_,
        feature_names=[f"Feature {i}" for i in range(X_train.shape[1])],
        top_n=10,
        title="Random Forest: Feature Importance",
        save_path=os.path.join(output_dir, 'rf_feature_importance.png')
    )
    
    print("\n" + "=" * 70)
    print("All visualizations saved to 'outputs' folder!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
