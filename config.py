"""
Configuration file for the ML project.
Modify these settings to customize model behavior and training.
"""

# =============================================================================
# DATA GENERATION SETTINGS
# =============================================================================

# Regression data generation
REGRESSION_SAMPLES = 200
REGRESSION_FEATURES = 10
REGRESSION_NOISE = 20
REGRESSION_RANDOM_STATE = 42

# Classification data generation
CLASSIFICATION_SAMPLES = 300
CLASSIFICATION_FEATURES = 20
CLASSIFICATION_RANDOM_STATE = 42

# Train-test split
TEST_SIZE = 0.2
RANDOM_STATE = 42
USE_STRATIFY = True

# =============================================================================
# MODEL HYPERPARAMETERS
# =============================================================================

# Decision Tree
DECISION_TREE_MAX_DEPTH = 5
DECISION_TREE_MIN_SAMPLES_SPLIT = 2
DECISION_TREE_MIN_SAMPLES_LEAF = 1

# Random Forest
RANDOM_FOREST_N_ESTIMATORS = 100
RANDOM_FOREST_MAX_DEPTH = 10
RANDOM_FOREST_MIN_SAMPLES_SPLIT = 2
RANDOM_FOREST_MIN_SAMPLES_LEAF = 1

# =============================================================================
# PREPROCESSING SETTINGS
# =============================================================================

# Feature scaling
SCALE_FEATURES = True
SCALING_METHOD = 'standard'  # Options: 'standard', 'minmax'

# =============================================================================
# VISUALIZATION SETTINGS
# =============================================================================

# Plot settings
FIGURE_DPI = 300
FIGURE_SIZE = (12, 6)
COLOR_PALETTE = 'viridis'

# Feature importance
TOP_N_FEATURES = 10

# =============================================================================
# OUTPUT SETTINGS
# =============================================================================

# Directory for saving outputs
OUTPUT_DIR = 'outputs'
SAVE_PLOTS = True
VERBOSE = True

# =============================================================================
# EVALUATION SETTINGS
# =============================================================================

# Metrics to calculate
CLASSIFICATION_METRICS = ['accuracy', 'precision', 'recall', 'f1', 'auc']
REGRESSION_METRICS = ['mse', 'mae', 'rmse', 'r2']

# =============================================================================
# ADVANCED SETTINGS
# =============================================================================

# Cross-validation
USE_CROSS_VALIDATION = False
CV_FOLDS = 5

# Random seeds for reproducibility
NUMPY_RANDOM_SEED = 42
SKLEARN_RANDOM_STATE = 42

# Warnings
IGNORE_WARNINGS = True
