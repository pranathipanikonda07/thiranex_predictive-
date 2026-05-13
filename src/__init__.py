"""
Predictive Modeling Using Machine Learning

A comprehensive ML project demonstrating supervised learning with:
- Data preprocessing and feature engineering
- Model implementation (Linear Regression, Decision Trees, Random Forests)
- Model evaluation and metrics
- Visualization and analysis
"""

__version__ = "1.0.0"
__author__ = "ML Student"
__description__ = "Predictive Modeling with Supervised Learning Algorithms"

from . import data_generator
from . import models
from . import evaluation
from . import visualization

__all__ = [
    'data_generator',
    'models',
    'evaluation',
    'visualization'
]
