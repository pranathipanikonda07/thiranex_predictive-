"""
Model evaluation and metrics calculation module.
"""

import numpy as np
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    classification_report
)


class RegressionEvaluator:
    """Evaluator for regression models."""
    
    @staticmethod
    def evaluate(y_true, y_pred):
        """
        Evaluate regression model performance.
        
        Parameters:
        -----------
        y_true : array-like
            True target values
        y_pred : array-like
            Predicted values
            
        Returns:
        --------
        metrics : dict
            Dictionary containing MSE, MAE, and R² score
        """
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        
        metrics = {
            'MSE': mse,
            'MAE': mae,
            'RMSE': rmse,
            'R2_Score': r2
        }
        
        return metrics
    
    @staticmethod
    def print_metrics(metrics):
        """
        Print regression metrics.
        
        Parameters:
        -----------
        metrics : dict
            Metrics dictionary
        """
        print("=" * 50)
        print("Regression Metrics")
        print("=" * 50)
        for key, value in metrics.items():
            print(f"{key}: {value:.4f}")
        print("=" * 50)


class ClassificationEvaluator:
    """Evaluator for classification models."""
    
    @staticmethod
    def evaluate(y_true, y_pred):
        """
        Evaluate classification model performance.
        
        Parameters:
        -----------
        y_true : array-like
            True target values
        y_pred : array-like
            Predicted values
            
        Returns:
        --------
        metrics : dict
            Dictionary containing accuracy, precision, recall, and F1 score
        """
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        metrics = {
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1_Score': f1
        }
        
        return metrics
    
    @staticmethod
    def get_confusion_matrix(y_true, y_pred):
        """
        Calculate confusion matrix.
        
        Parameters:
        -----------
        y_true : array-like
            True target values
        y_pred : array-like
            Predicted values
            
        Returns:
        --------
        cm : numpy array
            Confusion matrix
        """
        return confusion_matrix(y_true, y_pred)
    
    @staticmethod
    def get_roc_curve(y_true, y_scores):
        """
        Calculate ROC curve data.
        
        Parameters:
        -----------
        y_true : array-like
            True target values (binary)
        y_scores : array-like
            Predicted probabilities or scores
            
        Returns:
        --------
        fpr, tpr, thresholds : arrays
            False positive rate, True positive rate, and thresholds
        auc_score : float
            Area under the ROC curve
        """
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        auc_score = roc_auc_score(y_true, y_scores)
        
        return fpr, tpr, thresholds, auc_score
    
    @staticmethod
    def print_metrics(metrics):
        """
        Print classification metrics.
        
        Parameters:
        -----------
        metrics : dict
            Metrics dictionary
        """
        print("=" * 50)
        print("Classification Metrics")
        print("=" * 50)
        for key, value in metrics.items():
            print(f"{key}: {value:.4f}")
        print("=" * 50)
    
    @staticmethod
    def print_classification_report(y_true, y_pred):
        """
        Print detailed classification report.
        
        Parameters:
        -----------
        y_true : array-like
            True target values
        y_pred : array-like
            Predicted values
        """
        print("\n" + "=" * 50)
        print("Classification Report")
        print("=" * 50)
        print(classification_report(y_true, y_pred))
        print("=" * 50)
