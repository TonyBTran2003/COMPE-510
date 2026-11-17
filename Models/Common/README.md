# Shared Calculations

For training column $j$, let $m_j$ be the median of its observed values. The
imputed value is $\widetilde H_{ij}=H_{ij}$ when observed and $m_j$ otherwise.
A column with no observations receives $m_j=0$. Training means and population
standard deviations then determine the normalized matrix:

$$
Z=(\widetilde H-\mu)\oslash\sigma.
$$

Constant columns receive an effective scale of one. Validation and test
matrices use the same $m$, $\mu$, and $\sigma$. Logistic regression and SVM
append an intercept column, giving $X=[\mathbf1\mid Z]$.

For scores $s_i$ and threshold $\tau$, the classification is
$\hat y_i=\mathbf1[s_i\geq\tau]$. Precision, recall, and F1 are given by

$$
P=\frac{TP}{TP+FP},\qquad R=\frac{TP}{TP+FN},\qquad
F_1=\frac{2TP}{2TP+FP+FN}.
$$

Rates with a zero denominator are assigned zero. Average precision is
calculated at distinct descending score groups:

$$
AP=\sum_g(R_g-R_{g-1})P_g,\qquad R_0=0.
$$

The validation threshold maximizes F1. Ties are resolved by higher precision,
then higher threshold. Probability scores use observed values and the grid
$\{0,0.001,\ldots,1\}$. Signed scores use observed values, zero, and the next
representable value above the maximum.

```python
k = np.flatnonzero(f1 == f1.max())
k = k[precision[k] == precision[k].max()]
best = k[np.argmax(thresholds[k])]
```

`evaluateSplits` calculates validation and test metrics at the default and
selected cutoffs. `saveResults(folder, input_file, val_scores, test_scores,
report)` writes `predictions.npz`, `comparison.csv`, and `metrics.json`, and
returns the feature names and interval width.
