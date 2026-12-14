# Machine Learning from Scratch — Model Selection & Bias–Variance

Personal project exploring model complexity, model selection and the bias–variance tradeoff. Models and evaluation procedures are implemented from scratch with NumPy (scikit-learn is used only for datasets and the classifiers in notebook 3).

| Notebook | Topic |
|---|---|
| `01_knn_cross_validation.ipynb` | KNN regressor, blocked L-fold CV with gap, nested CV for automatic selection of k (`WeightedKnnRegressorCV`) |
| `02_ridge_regression_bias_variance.ipynb` | Ridge regression: derivation, mini-batch SGD, bias–variance analysis over repeated independent training sets |
| `03_generative_vs_discriminative.ipynb` | Logistic regression vs Naive Bayes / LDA / QDA learning curves |

Requirements: Python 3, `numpy`, `scikit-learn`, `matplotlib`.
