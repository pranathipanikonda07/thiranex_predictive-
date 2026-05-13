"""
Model implementations for supervised learning tasks.
"""

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import numpy as np


class RegressionModels:
    """Collection of regression models."""
    
    @staticmethod
    def linear_regression(random_state=42):
        """
        Create a Linear Regression model.
        
        Returns:
        --------
        model : sklearn.linear_model.LinearRegression
        """
        return LinearRegression()
    
    @staticmethod
    def decision_tree_regression(max_depth=5, random_state=42):
        """
        Create a Decision Tree Regression model.
        
        Parameters:
        -----------
        max_depth : int
            Maximum depth of the tree
        random_state : int
            Random seed
            
        Returns:
        --------
        model : sklearn.tree.DecisionTreeRegressor
        """
        return DecisionTreeRegressor(max_depth=max_depth, random_state=random_state)
    
    @staticmethod
    def random_forest_regression(n_estimators=100, max_depth=10, random_state=42):
        """
        Create a Random Forest Regression model.
        
        Parameters:
        -----------
        n_estimators : int
            Number of trees
        max_depth : int
            Maximum depth of trees
        random_state : int
            Random seed
            
        Returns:
        --------
        model : sklearn.ensemble.RandomForestRegressor
        """
        return RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state
        )


class ClassificationModels:
    """Collection of classification models."""
    
    @staticmethod
    def decision_tree_classification(max_depth=5, random_state=42):
        """
        Create a Decision Tree Classification model.
        
        Parameters:
        -----------
        max_depth : int
            Maximum depth of the tree
        random_state : int
            Random seed
            
        Returns:
        --------
        model : sklearn.tree.DecisionTreeClassifier
        """
        return DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    
    @staticmethod
    def random_forest_classification(n_estimators=100, max_depth=10, random_state=42):
        """
        Create a Random Forest Classification model.
        
        Parameters:
        -----------
        n_estimators : int
            Number of trees
        max_depth : int
            Maximum depth of trees
        random_state : int
            Random seed
            
        Returns:
        --------
        model : sklearn.ensemble.RandomForestClassifier
        """
        return RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state
        )


class ModelTrainer:
    """Trainer class for model training and prediction."""
    
    def __init__(self, scale_features=False):
        """
        Initialize the trainer.
        
        Parameters:
        -----------
        scale_features : bool
            Whether to scale features before training
        """
        self.scale_features = scale_features
        self.scaler = StandardScaler() if scale_features else None
        self.model = None
        
    def train(self, X_train, y_train, model):
        """
        Train a model.
        
        Parameters:
        -----------
        X_train : array-like
            Training features
        y_train : array-like
            Training target
        model : sklearn model
            Model to train
            
        Returns:
        --------
        model : trained sklearn model
        """
        if self.scale_features:
            X_train = self.scaler.fit_transform(X_train)
        
        model.fit(X_train, y_train)
        self.model = model
        return model
    
    def predict(self, X_test):
        """
        Make predictions on test data.
        
        Parameters:
        -----------
        X_test : array-like
            Test features
            
        Returns:
        --------
        predictions : array
        """
        if self.scale_features and self.scaler is not None:
            X_test = self.scaler.transform(X_test)
        
        return self.model.predict(X_test)
    
    def predict_proba(self, X_test):
        """
        Get prediction probabilities (for classifiers).
        
        Parameters:
        -----------
        X_test : array-like
            Test features
            
        Returns:
        --------
        probabilities : array
        """
        if self.scale_features and self.scaler is not None:
            X_test = self.scaler.transform(X_test)
        
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X_test)
        else:
            raise AttributeError("Model does not support predict_proba")
