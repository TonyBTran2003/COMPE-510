# Linear Support Vector Machine

The temporal predictors are imputed and normalized using training statistics.
The intercept is included in $X=[\mathbf1\mid Z]$. Let $q_i=2y_i-1$,
$z=X\beta$, and $a_i=\max(0,1-q_i z_i)$. The balanced weight is
$w_i=n/(2n_{y_i})$, with $W=\sum_iw_i$.

The squared hinge objective and gradient are given by

$$
J(\beta)=\frac{\sum_iw_i a_i^2+\|\beta\|_2^2/(2C)}{W},
\qquad
\nabla J=\frac{-2X^{\mathsf T}[w\odot q\odot a]+\beta/C}{W}.
$$

The penalty applies to all 1,501 coefficients. The NumPy expressions are

```python
slack = np.maximum(0, 1 - target * (X @ beta))
loss = (weights @ (slack ** 2) + (beta @ beta) / (2 * C)) / W
grad = (-2 * (X.T @ (weights * target * slack)) + beta / C) / W
```

L-BFGS uses $C=0.1$, 10,000 maximum iterations, and gradient tolerance $10^{-7}$.
The score is the signed margin $s=X\beta$. Thursday F1 selects
$\tau=-0.814774109$.

`Models/Results/Linear_SVM/svm_5s/model.npz` stores the coefficients,
preprocessing parameters, feature order, and threshold.

```bash
python -m Models.Linear_SVM.LinearSVM
```
