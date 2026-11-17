# Model Comparison

The classifiers are compared on the same chronological rows. Model fitting
uses Monday–Wednesday data. Thursday determines model selection and the F1
threshold, which is then applied to Friday scores.

Average precision (AP) measures the ranking of attack segments. F1 measures
the precision and recall at the selected threshold. The results are shown below.

| Model | Thursday AP | Thursday F1 | Friday AP | Friday F1 |
|---|---:|---:|---:|---:|
| Logistic regression | 68.4% | 61.5% | 65.2% | 69.5% |
| Random forest | 53.5% | 64.2% | 62.3% | 60.5% |
| XGBoost | 66.8% | 60.2% | 64.7% | 54.7% |
| Linear SVM | 64.6% | 58.2% | 61.4% | 69.3% |
| AdaBoost | 67.2% | 65.3% | 56.8% | 51.8% |
| Gaussian NB | 70.6% | 61.9% | 56.4% | 59.6% |
| CatBoost | 70.0% | 61.3% | 59.6% | 58.7% |
| Gaussian NB: current PCs | 38.2% | 44.7% | 52.0% | 46.4% |

Logistic regression gives the highest Friday AP and F1 among these
configurations. Linear SVM gives a similar Friday F1 with lower AP. The Naive
Bayes comparison shows higher AP and F1 when temporal history is included.

Attack segments account for 23.5% of Thursday rows and 26.3% of Friday rows.
The labels describe overlap with scheduled attacks. The capture week was
inspected during method development, and the models received different amounts
of parameter selection. These results characterize the specified configurations
on this collection.

`summary.csv` contains the selected metrics. `metrics.csv` includes the default
cutoffs as well. `precision_recall_validation` and `precision_recall_test` are
saved as PNG and PDF, with dots marking the selected operating points. The
outputs are stored in `Models/Results/Comparison/`.

```bash
python -m Models.Comparison.Comparison
```

## Reduced tree configurations

`SimplerModels.py` fits a forest with depth 6, XGBoost with depth 3 and 170
trees, CatBoost with depth 4 and 31 trees, and AdaBoost with eight stumps.
Thursday selects their decision thresholds.

| Configuration | Friday AP | Friday F1 |
|---|---:|---:|
| Random forest, depth 6 | 64.3% | 61.8% |
| XGBoost, depth 3 | 60.5% | 62.3% |
| CatBoost, depth 4 | 55.7% | 59.6% |
| AdaBoost, eight stumps | 57.6% | 53.8% |

These outputs are stored in `Models/Results/Comparison/simpler_fixed/`.

```bash
python -m Models.Comparison.SimplerModels
```
