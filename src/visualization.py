"""
Visualization module for model performance and analysis.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


class RegressionVisualizer:
    """Visualizer for regression model results."""
    
    @staticmethod
    def plot_predictions(y_true, y_pred, title="Actual vs Predicted", save_path=None):
        """
        Plot actual vs predicted values.
        
        Parameters:
        -----------
        y_true : array-like
            True values
        y_pred : array-like
            Predicted values
        title : str
            Plot title
        save_path : str
            Path to save the figure
        """
        plt.figure(figsize=(10, 6))
        plt.scatter(y_true, y_pred, alpha=0.6, edgecolors='k')
        plt.plot([y_true.min(), y_true.max()], 
                [y_true.min(), y_true.max()], 
                'r--', lw=2, label='Perfect Prediction')
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.tight_layout()
        return plt.gcf()
    
    @staticmethod
    def plot_residuals(y_true, y_pred, title="Residual Plot", save_path=None):
        """
        Plot residuals.
        
        Parameters:
        -----------
        y_true : array-like
            True values
        y_pred : array-like
            Predicted values
        title : str
            Plot title
        save_path : str
            Path to save the figure
        """
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Residuals vs Predicted
        axes[0].scatter(y_pred, residuals, alpha=0.6, edgecolors='k')
        axes[0].axhline(y=0, color='r', linestyle='--', lw=2)
        axes[0].set_xlabel('Predicted Values')
        axes[0].set_ylabel('Residuals')
        axes[0].set_title('Residuals vs Predicted')
        axes[0].grid(True, alpha=0.3)
        
        # Residuals histogram
        axes[1].hist(residuals, bins=30, edgecolor='k', alpha=0.7)
        axes[1].set_xlabel('Residuals')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Distribution of Residuals')
        axes[1].grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.tight_layout()
        return fig


class ClassificationVisualizer:
    """Visualizer for classification model results."""
    
    @staticmethod
    def plot_confusion_matrix(y_true, y_pred, labels=None, title="Confusion Matrix", save_path=None):
        """
        Plot confusion matrix heatmap.
        
        Parameters:
        -----------
        y_true : array-like
            True labels
        y_pred : array-like
            Predicted labels
        labels : list
            Class labels
        title : str
            Plot title
        save_path : str
            Path to save the figure
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=labels, yticklabels=labels, cbar=True)
        plt.title(title)
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.tight_layout()
        return plt.gcf()
    
    @staticmethod
    def plot_roc_curve(fpr, tpr, auc_score, title="ROC Curve", save_path=None):
        """
        Plot ROC curve.
        
        Parameters:
        -----------
        fpr : array-like
            False positive rates
        tpr : array-like
            True positive rates
        auc_score : float
            Area under the curve
        title : str
            Plot title
        save_path : str
            Path to save the figure
        """
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.3f})', linewidth=2)
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(title)
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.tight_layout()
        return plt.gcf()
    
    @staticmethod
    def plot_feature_importance(importances, feature_names=None, top_n=10, 
                               title="Feature Importance", save_path=None):
        """
        Plot feature importance.
        
        Parameters:
        -----------
        importances : array-like
            Feature importance scores
        feature_names : list
            Names of features
        top_n : int
            Number of top features to display
        title : str
            Plot title
        save_path : str
            Path to save the figure
        """
        # Sort features by importance
        indices = np.argsort(importances)[::-1][:top_n]
        top_importances = importances[indices]
        
        if feature_names is not None:
            top_names = [feature_names[i] for i in indices]
        else:
            top_names = [f"Feature {i}" for i in indices]
        
        plt.figure(figsize=(10, 6))
        plt.bar(range(len(top_importances)), top_importances, align='center', edgecolor='k')
        plt.xticks(range(len(top_importances)), top_names, rotation=45, ha='right')
        plt.xlabel('Features')
        plt.ylabel('Importance')
        plt.title(title)
        plt.grid(True, alpha=0.3, axis='y')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.tight_layout()
        return plt.gcf()
