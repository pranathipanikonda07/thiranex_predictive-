"""
Data generation module for creating synthetic datasets for model training and testing.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_regression, make_classification, load_breast_cancer
from sklearn.model_selection import train_test_split


def generate_regression_data(n_samples=200, n_features=10, random_state=42):
    """
    Generate synthetic regression dataset.
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to generate
    n_features : int
        Number of features
    random_state : int
        Random seed for reproducibility
        
    Returns:
    --------
    X_train, X_test, y_train, y_test : numpy arrays
        Training and testing splits
    """
    X, y = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        noise=20,
        random_state=random_state
    )
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )
    
    return X_train, X_test, y_train, y_test


def generate_classification_data(n_samples=300, n_features=20, random_state=42):
    """
    Generate synthetic classification dataset.
    
    Parameters:
    -----------
    n_samples : int
        Number of samples to generate
    n_features : int
        Number of features
    random_state : int
        Random seed for reproducibility
        
    Returns:
    --------
    X_train, X_test, y_train, y_test : numpy arrays
        Training and testing splits
    """
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=int(n_features * 0.7),
        n_redundant=int(n_features * 0.2),
        n_clusters_per_class=2,
        random_state=random_state
    )
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )
    
    return X_train, X_test, y_train, y_test


def load_real_dataset():
    """
    Load real breast cancer dataset for classification.
    
    Returns:
    --------
    X_train, X_test, y_train, y_test : numpy arrays
        Training and testing splits
    """
    data = load_breast_cancer()
    X = data.data
    y = data.target
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    return X_train, X_test, y_train, y_test, data.feature_names


def save_dataset(X, y, filepath, format='csv'):
    """
    Save dataset to file.
    
    Parameters:
    -----------
    X : numpy array
        Feature matrix
    y : numpy array
        Target vector
    filepath : str
        Path to save the data
    format : str
        Format to save ('csv' or 'npy')
    """
    if format == 'csv':
        data_df = pd.DataFrame(X)
        data_df['target'] = y
        data_df.to_csv(filepath, index=False)
    elif format == 'npy':
        np.save(filepath, np.column_stack((X, y)))
    else:
        raise ValueError("Format must be 'csv' or 'npy'")
