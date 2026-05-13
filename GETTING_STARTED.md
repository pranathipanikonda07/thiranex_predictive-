# Predictive Modeling - Getting Started Guide

## What is This Project?

This project teaches you **Machine Learning** through practical implementation of:
- **Regression Models**: Predicting continuous values
- **Classification Models**: Predicting categories/classes
- **Model Evaluation**: Measuring performance
- **Visualization**: Understanding results

## Quick Start (5 minutes)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Quick Demo
```bash
python quickstart.py
```

### 3. Run Full Examples
```bash
# For regression
python src/train_regression.py

# For classification  
python src/train_classification.py
```

### 4. Open Interactive Notebook
```bash
jupyter notebook notebooks/Predictive_Modeling.ipynb
```

## Project Organization

```
📦 thiranex_predictive/
├── 📁 src/                          # Source code
│   ├── data_generator.py            # Create training data
│   ├── models.py                    # ML algorithms
│   ├── evaluation.py                # Performance metrics
│   ├── visualization.py             # Charts & plots
│   ├── train_regression.py          # Regression demo
│   └── train_classification.py      # Classification demo
├── 📁 notebooks/                    # Jupyter Notebooks
│   └── Predictive_Modeling.ipynb    # Interactive tutorial
├── 📁 outputs/                      # Generated charts
├── 📁 data/                         # Datasets
├── requirements.txt                 # Dependencies
├── config.py                        # Settings
├── quickstart.py                    # Quick demo
└── README.md                        # Full documentation
```

## Learning Path

### For Beginners
1. ✅ Run `quickstart.py` to see output
2. ✅ Read the Jupyter notebook
3. ✅ Modify hyperparameters in `config.py`
4. ✅ Run training scripts and explore outputs

### For Intermediate
1. ✅ Study model implementations in `src/models.py`
2. ✅ Modify evaluation metrics in `src/evaluation.py`
3. ✅ Create custom datasets in `src/data_generator.py`
4. ✅ Experiment with different plots

### For Advanced
1. ✅ Add new algorithms (SVM, KNN, Neural Networks)
2. ✅ Implement hyperparameter tuning
3. ✅ Add cross-validation
4. ✅ Build model pipelines
5. ✅ Implement feature selection

## Key Concepts Explained

### What is Machine Learning?
Machine Learning enables computers to learn patterns from data without being explicitly programmed.

### Supervised Learning
Learning from labeled data where we know the correct answers.
- **Regression**: Predicting numbers (price, temperature, sales)
- **Classification**: Predicting categories (spam/not spam, disease/healthy)

### Model Training
The process of adjusting model parameters to minimize prediction errors.

### Model Evaluation
Measuring how well a model performs on data it hasn't seen before.

### Overfitting vs Underfitting
- **Overfitting**: Model memorizes training data but fails on new data
- **Underfitting**: Model is too simple to capture patterns

## Algorithms in This Project

### Linear Regression
- **Use**: Predicting continuous values
- **Pros**: Simple, interpretable, fast
- **Cons**: Assumes linear relationship

### Decision Tree
- **Use**: Classification and regression
- **Pros**: Interpretable, handles non-linearity
- **Cons**: Prone to overfitting

### Random Forest
- **Use**: Robust predictions
- **Pros**: High accuracy, reduces overfitting
- **Cons**: Less interpretable, slower

## Evaluation Metrics

### Regression
- **R² Score**: How well predictions match reality (0-1, higher is better)
- **MAE**: Average absolute difference (lower is better)
- **RMSE**: Square root of squared differences (lower is better)

### Classification
- **Accuracy**: Percentage of correct predictions
- **Precision**: Accuracy of positive predictions
- **Recall**: Percentage of actual positives found
- **F1-Score**: Balance between precision and recall
- **AUC**: How well the model separates classes (0-1)

## Common Questions

**Q: How do I modify the algorithms?**
A: Edit `src/models.py` and `config.py` to change hyperparameters.

**Q: Can I use my own data?**
A: Yes! Modify data loading in `src/data_generator.py`.

**Q: How do I add a new algorithm?**
A: Add a new class in `src/models.py` following the existing pattern.

**Q: Why do we split data into training and testing?**
A: To check if the model can predict on unseen data (generalization).

**Q: What's the difference between training and testing?**
A: Training: Learning from data. Testing: Evaluating on new data.

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Import errors | Run `pip install -r requirements.txt` |
| Jupyter not found | Run `pip install jupyter` |
| Plots not showing | Use `%matplotlib inline` in Jupyter |
| Out of memory | Reduce dataset size in `config.py` |
| Slow training | Reduce `RANDOM_FOREST_N_ESTIMATORS` |

## Next Steps

1. **Experiment**: Change hyperparameters and see the impact
2. **Explore**: Read papers about ML algorithms
3. **Practice**: Apply to different datasets
4. **Build**: Create your own ML project
5. **Share**: Contribute back to the community

## Resources for Learning

- **Scikit-learn Docs**: https://scikit-learn.org/
- **Andrew Ng's ML Course**: https://www.coursera.org/learn/machine-learning
- **StatQuest**: https://www.youtube.com/c/joshstarmer
- **Kaggle**: https://www.kaggle.com/learn

## Tips for Success

✓ Start with the notebook for visual understanding
✓ Run training scripts to see real results
✓ Read the code comments carefully
✓ Modify one thing at a time
✓ Check outputs in the `outputs/` folder
✓ Experiment with different hyperparameters
✓ Join ML communities for help

---

**Good luck! 🚀 Happy learning!**
