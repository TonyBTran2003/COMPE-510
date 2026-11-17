# Classification Methods

The classifiers use the temporal matrix $H\in\mathbb R^{n\times1500}$.
Training uses Monday–Wednesday data. Thursday determines configuration
selection and the threshold, and Friday supplies the test observations.

| Method | Configuration |
|---|---|
| [Logistic regression](Logistic_Regression/README.md) | Balanced weighted likelihood, $C=0.1$ |
| [Linear SVM](Linear_SVM/README.md) | Balanced squared hinge loss, $C=0.1$ |
| [Random forest](Random_Forest/README.md) | 300 trees, minimum leaf size 5 |
| [XGBoost](XGBoost/README.md) | Depth 5, learning rate 0.05, validation AP stopping |
| [AdaBoost](AdaBoost/README.md) | Decision stumps, learning rate 0.5 |
| [Gaussian Naive Bayes](Naive_Bayes/README.md) | Class means, smoothed variances, empirical priors |
| [CatBoost](CatBoost/README.md) | Symmetric trees, depth and regularization selection |

Logistic regression, SVM, and Naive Bayes use training medians and feature
scaling. AdaBoost uses median imputation. Random forest, XGBoost, and CatBoost
use native handling of missing values. The corresponding calculations are
given in [Common](Common/README.md).

Each main script defines the calculation and saves its fitted model. Its
`functions.py` contains the training and scoring functions. `Common.saveResults`
stores predictions and metrics in `Results/<model>/<run>/`.

The root driver fits all classifiers. A single method can also be run from the
repository root, for example:

```bash
python -m Models.Logistic_Regression.LogisticRegression
python -m Models.Comparison.Comparison
```

The [comparison](Comparison/README.md) presents AP, F1, and precision–recall
curves. Numerical and saved model checks are run with

```bash
python -m unittest discover -s Models/tests -v
```
