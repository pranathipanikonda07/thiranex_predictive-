# Exercises: Predictive Modeling with Machine Learning

Practice your skills with these hands-on exercises. Solutions are provided in the code!

## Beginner Level Exercises

### Exercise 1: Basic Model Training
**Objective**: Train a simple model and make predictions

```python
from src.data_generator import generate_classification_data
from src.models import ClassificationModels, ModelTrainer

# TODO: Generate classification data
# TODO: Create a Decision Tree model
# TODO: Train the model
# TODO: Make predictions on test set
# TODO: Print the shape of predictions
```

**Expected Output**:
```
Predictions shape: (114,)  # For 20% test split of 569 samples
```

---

### Exercise 2: Model Evaluation
**Objective**: Calculate and interpret performance metrics

```python
from src.evaluation import ClassificationEvaluator

# TODO: Evaluate your model using ClassificationEvaluator
# TODO: Print all metrics
# TODO: Identify which metric is highest/lowest
```

**Questions to Answer**:
1. What does accuracy mean?
2. Why might precision and recall be different?
3. When would you care more about recall than precision?

---

### Exercise 3: Confusion Matrix
**Objective**: Visualize classification performance

```python
from src.visualization import ClassificationVisualizer

# TODO: Create a confusion matrix for your predictions
# TODO: Save it to a file
# TODO: Interpret the values (True Positives, False Negatives, etc.)
```

**Questions to Answer**:
1. How many True Negatives are there?
2. How many False Positives?
3. What do these numbers mean in practical terms?

---

## Intermediate Level Exercises

### Exercise 4: Model Comparison
**Objective**: Train multiple models and compare performance

```python
# TODO: Train Decision Tree and Random Forest on the same data
# TODO: Create a comparison DataFrame with metrics for both
# TODO: Visualize the comparison
# TODO: Determine which model is better
```

**Expected Output**:
```
         Model  Accuracy  Precision  Recall  F1-Score       AUC
0  Decision Tree   0.9386    0.9368  0.9298    0.9333  0.9831
1  Random Forest   0.9649    0.9650  0.9631    0.9640  0.9890
```

---

### Exercise 5: Hyperparameter Tuning
**Objective**: Improve model performance by adjusting hyperparameters

```python
# TODO: Try different max_depth values: [3, 5, 7, 10, 15]
# TODO: Train a model for each depth
# TODO: Record the accuracy for each
# TODO: Plot accuracy vs. max_depth
# TODO: Find the optimal depth
```

**Hint**: Watch for overfitting at higher depths!

---

### Exercise 6: Feature Importance
**Objective**: Identify which features matter most

```python
# TODO: Train a Random Forest model
# TODO: Get feature importances
# TODO: Plot top 10 features
# TODO: Interpret the results
```

**Questions to Answer**:
1. Which features are most important?
2. Why might these features be important?
3. Can you remove low-importance features without hurting accuracy?

---

### Exercise 7: ROC Curve Analysis
**Objective**: Understand classification thresholds

```python
# TODO: Get prediction probabilities
# TODO: Calculate ROC curve
# TODO: Calculate AUC score
# TODO: Compare AUC for different models
```

**Questions to Answer**:
1. What does AUC = 1.0 mean?
2. What does AUC = 0.5 mean?
3. How does AUC relate to model quality?

---

## Advanced Level Exercises

### Exercise 8: Feature Scaling Impact
**Objective**: Understand the impact of feature scaling

```python
# TODO: Train a model WITHOUT scaling
# TODO: Train the same model WITH scaling
# TODO: Compare the results
# TODO: Explain the difference
```

**Questions to Answer**:
1. Does scaling always improve performance?
2. Which algorithms are affected most by scaling?

---

### Exercise 9: Custom Dataset
**Objective**: Create and work with your own data

```python
# TODO: Create a custom dataset (e.g., from a CSV file)
# TODO: Explore the data (shape, statistics, distributions)
# TODO: Split into train/test
# TODO: Train multiple models
# TODO: Evaluate and compare
```

**Bonus**: 
- Handle missing values
- Encode categorical variables
- Normalize features

---

### Exercise 10: Cross-Validation
**Objective**: Robust model evaluation

```python
from sklearn.model_selection import cross_val_score

# TODO: Implement 5-fold cross-validation
# TODO: Calculate mean and std of CV scores
# TODO: Compare with single train-test split
```

**Questions to Answer**:
1. Why is cross-validation better than single train-test split?
2. When would you use 10-fold vs. 5-fold?

---

### Exercise 11: Regression Pipeline
**Objective**: Build a complete regression workflow

```python
# TODO: Generate regression data
# TODO: Train Linear Regression, Decision Tree, Random Forest
# TODO: Evaluate with MSE, MAE, RMSE, R²
# TODO: Create residual plots
# TODO: Compare predictions
```

**Expected Visualization**:
- Actual vs. Predicted scatter plot
- Residuals vs. Fitted values
- Residuals histogram

---

### Exercise 12: Ensemble Methods
**Objective**: Combine multiple models

```python
# TODO: Train Decision Tree and Random Forest
# TODO: Make predictions with both
# TODO: Average the predictions (voting)
# TODO: Evaluate ensemble
# TODO: Compare with individual models
```

**Question**: 
Is the ensemble always better than individual models?

---

## Challenge Exercises

### Challenge 1: Precision-Recall Trade-off
Build a classifier where you can adjust the decision threshold to trade precision for recall.

### Challenge 2: Feature Engineering
Create new features and show how they improve model performance.

### Challenge 3: Imbalanced Dataset
Handle a dataset with unequal class distribution.

### Challenge 4: Real-World Data
Download a dataset from Kaggle and build a complete pipeline.

### Challenge 5: Model Deployment
Save a trained model and load it to make predictions on new data.

---

## Solutions Guide

### How to Debug Your Code

1. **Check data shapes**: Print X_train.shape, y_train.shape after splitting
2. **Verify data types**: Print df.dtypes to check column types
3. **Check metrics**: Ensure metrics are between 0-1 for classification
4. **Visualize**: Plot predictions vs. actual to spot issues
5. **Read errors**: Error messages contain valuable information

### Common Mistakes to Avoid

❌ **Don't**: Train on full data and test on same data (data leakage)
✅ **Do**: Always split into separate train and test sets

❌ **Don't**: Scale before splitting
✅ **Do**: Scale after splitting to avoid data leakage

❌ **Don't**: Use accuracy for imbalanced datasets
✅ **Do**: Use precision, recall, or F1-score

❌ **Don't**: Ignore validation errors
✅ **Do**: Check both train and test performance

---

## Self-Assessment Checklist

After completing all exercises, check off what you've learned:

- [ ] Can train a classification model from scratch
- [ ] Can evaluate models with multiple metrics
- [ ] Understand confusion matrices
- [ ] Can interpret ROC curves and AUC
- [ ] Know the difference between algorithms
- [ ] Can tune hyperparameters
- [ ] Understand feature importance
- [ ] Can visualize model performance
- [ ] Know when to use which metric
- [ ] Can handle different data preprocessing needs
- [ ] Understand overfitting and underfitting
- [ ] Can compare multiple models

---

## Next Steps After Completing Exercises

1. **Explore Advanced Algorithms**
   - Gradient Boosting (XGBoost, LightGBM)
   - Support Vector Machines (SVM)
   - Neural Networks
   - K-Nearest Neighbors (KNN)

2. **Handle Real-World Challenges**
   - Missing data imputation
   - Outlier detection
   - Feature selection
   - Class imbalance

3. **Build Production-Ready Systems**
   - Model validation frameworks
   - Performance monitoring
   - Model versioning
   - A/B testing

4. **Master Advanced Techniques**
   - Ensemble learning
   - Stacking
   - Blending
   - Meta-learning

5. **Join the Community**
   - Kaggle competitions
   - GitHub collaborations
   - ML blogs and forums
   - Conferences and meetups

---

## Resources for Solutions

If you get stuck:
1. Check the example scripts in `src/train_*.py`
2. Read the docstrings in module files
3. Look at the Jupyter notebook for working examples
4. Refer to scikit-learn documentation
5. Search Stack Overflow with specific error messages

---

**Remember**: The best way to learn ML is by doing. Start with simple exercises and gradually move to complex challenges. Don't worry about getting perfect results—focus on understanding the concepts!

**Happy Learning! 🚀**
