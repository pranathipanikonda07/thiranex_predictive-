"""
Main training script for classification models.
Demonstrates training and evaluation of Decision Trees and Random Forests for binary classification.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_generator import load_real_dataset, generate_classification_data
from models import ClassificationModels, ModelTrainer
from evaluation import ClassificationEvaluator
from visualization import ClassificationVisualizer
import matplotlib.pyplot as plt


def main():
    """Main function to train and evaluate classification models."""
    
    print("\n" + "=" * 70)
    print("CLASSIFICATION MODEL TRAINING AND EVALUATION")
    print("=" * 70 + "\n")
    
    # Load real dataset (Breast Cancer)
    print("Loading Breast Cancer classification dataset...")
    X_train, X_test, y_train, y_test, feature_names = load_real_dataset()
    print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
    print(f"Classes: {set(y_train)}\n")
    
    # Initialize evaluator and visualizer
    evaluator = ClassificationEvaluator()
    visualizer = ClassificationVisualizer()
    
    # Dictionary to store results
    results = {}
    
    # ==================== Decision Tree Classification ====================
    print("Training Decision Tree Classifier...")
    dt_model = ClassificationModels.decision_tree_classification(max_depth=5)
    trainer_dt = ModelTrainer(scale_features=True)
    trainer_dt.train(X_train, y_train, dt_model)
    
    y_pred_dt = trainer_dt.predict(X_test)
    metrics_dt = evaluator.evaluate(y_test, y_pred_dt)
    results['Decision Tree'] = metrics_dt
    print(f"Decision Tree - Accuracy: {metrics_dt['Accuracy']:.4f}")
    
    # ==================== Random Forest Classification ====================
    print("\nTraining Random Forest Classifier...")
    rf_model = ClassificationModels.random_forest_classification(n_estimators=100, max_depth=10)
    trainer_rf = ModelTrainer(scale_features=True)
    trainer_rf.train(X_train, y_train, rf_model)
    
    y_pred_rf = trainer_rf.predict(X_test)
    metrics_rf = evaluator.evaluate(y_test, y_pred_rf)
    results['Random Forest'] = metrics_rf
    print(f"Random Forest - Accuracy: {metrics_rf['Accuracy']:.4f}")
    
    # ==================== Results Summary ====================
    print("\n" + "=" * 70)
    print("MODEL COMPARISON - RESULTS SUMMARY")
    print("=" * 70)
    
    for model_name, metrics in results.items():
        print(f"\n{model_name}:")
        for metric_name, value in metrics.items():
            print(f"  {metric_name}: {value:.4f}")
    
    # ==================== Detailed Reports ====================
    print("\n" + "=" * 70)
    print("DETAILED CLASSIFICATION REPORTS")
    print("=" * 70)
    
    print("\nDecision Tree:")
    evaluator.print_classification_report(y_test, y_pred_dt)
    
    print("\nRandom Forest:")
    evaluator.print_classification_report(y_test, y_pred_rf)
    
    # ==================== Visualizations ====================
    print("\n" + "=" * 70)
    print("GENERATING VISUALIZATIONS")
    print("=" * 70 + "\n")
    
    # Create output directory if it doesn't exist
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs')
    os.makedirs(output_dir, exist_ok=True)
    
    # Confusion Matrices
    print("Saving Confusion Matrix plots...")
    fig1 = visualizer.plot_confusion_matrix(
        y_test, y_pred_dt,
        labels=['Negative', 'Positive'],
        title="Decision Tree: Confusion Matrix",
        save_path=os.path.join(output_dir, 'dt_confusion_matrix.png')
    )
    
    fig2 = visualizer.plot_confusion_matrix(
        y_test, y_pred_rf,
        labels=['Negative', 'Positive'],
        title="Random Forest: Confusion Matrix",
        save_path=os.path.join(output_dir, 'rf_confusion_matrix.png')
    )
    
    # ROC Curves
    print("Saving ROC Curve plots...")
    
    # Get prediction probabilities
    y_proba_dt = trainer_dt.predict_proba(X_test)[:, 1]
    fpr_dt, tpr_dt, _, auc_dt = evaluator.get_roc_curve(y_test, y_proba_dt)
    
    fig3 = visualizer.plot_roc_curve(
        fpr_dt, tpr_dt, auc_dt,
        title="Decision Tree: ROC Curve",
        save_path=os.path.join(output_dir, 'dt_roc_curve.png')
    )
    
    y_proba_rf = trainer_rf.predict_proba(X_test)[:, 1]
    fpr_rf, tpr_rf, _, auc_rf = evaluator.get_roc_curve(y_test, y_proba_rf)
    
    fig4 = visualizer.plot_roc_curve(
        fpr_rf, tpr_rf, auc_rf,
        title="Random Forest: ROC Curve",
        save_path=os.path.join(output_dir, 'rf_roc_curve.png')
    )
    
    # Feature Importance
    print("Saving Feature Importance plots...")
    fig5 = visualizer.plot_feature_importance(
        dt_model.feature_importances_,
        feature_names=feature_names,
        top_n=15,
        title="Decision Tree: Top 15 Feature Importance",
        save_path=os.path.join(output_dir, 'dt_feature_importance.png')
    )
    
    fig6 = visualizer.plot_feature_importance(
        rf_model.feature_importances_,
        feature_names=feature_names,
        top_n=15,
        title="Random Forest: Top 15 Feature Importance",
        save_path=os.path.join(output_dir, 'rf_feature_importance.png')
    )
    
    print("\n" + "=" * 70)
    print("All visualizations saved to 'outputs' folder!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
