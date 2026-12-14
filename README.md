# Machine Learning from Scratch: Model Selection & the Bias–Variance Tradeoff

A hands-on study of **model complexity, model selection, uncertainty estimation, probabilistic classifiers and linear models**. The core algorithms are written from scratch in NumPy. The project deliberately avoids library shortcuts such as `KNeighborsRegressor`, `StandardScaler`, `KFold`, `GridSearchCV` and `sklearn.linear_model` for regression, so that every step of fitting and evaluating a model is explicit.

## Contents

| Notebook | What it covers |
|---|---|
| [`01_knn_cross_validation.ipynb`](01_knn_cross_validation.ipynb) | Weighted KNN regression, leakage-aware blocked cross-validation, nested CV for automatic selection of k |
| [`02_ridge_regression_bias_variance.ipynb`](02_ridge_regression_bias_variance.ipynb) | Ridge regression: closed-form derivation, mini-batch SGD implementation, bias–variance study |
| [`03_generative_vs_discriminative.ipynb`](03_generative_vs_discriminative.ipynb) | Logistic regression vs Gaussian Bayes classifiers (Naive Bayes, LDA, QDA) as training size grows |

---

## 1. KNN regression and model selection

**Dataset:** scikit-learn `diabetes` (442 patients, 10 features).

- **`KnnRegressor`**: a scikit-learn-style estimator (`fit` / `predict`) with Minkowski-p distance, uniform or inverse-distance weights $w = 1/(d+\varepsilon)$, and optional z-scoring fitted on the training data only. It is fully vectorised.
- **Effect of k**: train and test MSE are swept over k = 1…50 to show the move from a high-variance model (small k) to a high-bias one (large k). k is never chosen from the test curve.
- **`BlockedLFold`**: a leakage-aware L-fold splitter. Test folds are contiguous blocks in index order, and a gap of g samples on each side of the test block is excluded from training. Uncertainty is reported as both a Normal-approximation 95 % CI and a bootstrap 95 % CI over the fold errors.
- **`WeightedKnnRegressorCV`**: an estimator that runs inner blocked CV over many values of k, selects the best k, and refits on all of its training data. Placing it inside an outer blocked CV (L_outer = 5, L_inner = 6) gives a **nested CV** estimate of the error of the whole "select k, then fit" procedure.

| Evaluation | Result |
|---|---|
| Single 70/30 split, k = 7 (uniform / inverse + standardised) | test MSE 3236 / 3129 |
| Blocked CV, L = 7, gap = 1, k = 7 | mean MSE 3550, 95 % CI ≈ [3200, 3900] |
| Nested CV, k chosen by inner CV | mean MSE **3227 ± 203**; selected k = 16–18 in 4 of 5 folds (31 in one) |

## 2. Ridge regression and the bias–variance tradeoff

- **Derivation** of $\mathbf{w}^* = (X^\top X + n\lambda I)^{-1} X^\top \mathbf{y}$ from $E(\mathbf{w}) = \frac{1}{2n}\|\mathbf{y}-X\mathbf{w}\|^2 + \frac{\lambda}{2}\|\mathbf{w}\|^2$, with a proof of existence and uniqueness for λ > 0 and a geometric interpretation of the λI term.
- **Implementation**: ridge regression trained by mini-batch SGD with an unpenalised intercept, inverse-time learning-rate decay, gradient clipping and early stopping. It is checked against the closed-form solution.
- **Experiment**: a degree-4 polynomial fitted to $y = \sin^2(2\pi x) + 3x + \varepsilon$ with $x \sim U(-0.6, 0.6)$. The fit is repeated on **50 independent training sets of 20 points** and tested on one large test set (1 000 points), for 30 values of λ in $[10^{-10}, 10^{-1}]$. Bias² and variance are measured directly from the 50 fits.

**Findings:**
- The exact ridge solution shows the classic U-shape: test MSE is 0.31 at λ → 0 (variance-dominated), falls to a minimum of 0.23 at λ ≈ 10⁻³, and rises to 0.48 at λ = 0.1 (bias-dominated).
- With a fixed epoch budget, SGD does not converge on the poorly scaled x³ and x⁴ features. Stopping early acts as **implicit regularisation**, which hides the overfitting regime at small λ.

## 3. Generative vs discriminative classifiers

**Dataset:** scikit-learn `breast_cancer` (569 samples, 30 features). A fixed 80/20 split is used, and learning curves are computed with 10 random training subsets per size N.

- **Models**: logistic regression (discriminative), and three generative Gaussian Bayes classifiers — Naive Bayes (diagonal covariance), LDA (shared full covariance) and QDA (class-specific covariance).
- **Small N**: the generative models learn faster. At N = 30, LDA reaches 0.93 test accuracy against 0.90 for logistic regression, because their distributional assumptions reduce variance.
- **Large N**: logistic regression is the most accurate (0.974 at N = 455). The assumptions of the generative models become a source of irreducible bias.
- QDA can only be fitted once every class has more samples than features (here more than 30), which shows how parameter count limits what can be learned from small data.
- The analysis covers model complexity, number of parameters, the bias–variance tradeoff and the strength of distributional assumptions (Ng & Jordan, 2001). It also explains the 0.5 decision threshold and the difference between LDA and QDA.

---

## Running

```bash
pip install numpy scipy scikit-learn matplotlib jupyter
jupyter notebook
```

Each notebook is self-contained and reproducible (fixed random seeds). Notebook 2 runs 1 500 SGD fits and takes a few minutes.

## Author

Minh Quan Nguyen
