# Logistic Regression

The temporal predictors are imputed with training medians and normalized using
training means and scales. An intercept is appended, giving
$X\in\mathbb R^{n\times1501}$. The score is defined by

$$
z=X\beta,\qquad p=\frac1{1+\exp(-z)}.
$$

For class counts $n_0$ and $n_1$, the training weight is $w_i=n/(2n_{y_i})$.
Let $W=\sum_iw_i$ and $r=[0,\beta_1,\ldots,\beta_{1500}]^{\mathsf T}$.
The penalized log likelihood and gradient are given by

$$
\ell(\beta)=\frac{\sum_iw_i[y_i z_i-\log(1+e^{z_i})]-\|r\|_2^2/(2C)}{W},
\qquad
\nabla\ell=\frac{X^{\mathsf T}[w\odot(y-p)]-r/C}{W}.
$$

The calculation follows these expressions:

```python
row_likelihood = y * z - np.logaddexp(0, z)
likelihood = (weights @ row_likelihood - (slopes @ slopes) / (2 * C)) / W
grad = (X.T @ (weights * (y - p)) - slopes / C) / W
```

L-BFGS minimizes $-\ell$ from zero coefficients. The settings are $C=0.1$,
2,000 maximum iterations, and gradient tolerance $10^{-4}$. Thursday F1 selects
$\tau=0.0146099081$. The sigmoid output is interpreted as a weighted model score.

`model.npz` stores $\beta$, medians, means, scales, feature order, and threshold
in `Models/Results/Logistic_Regression/logistic_5s/`. For a new temporal matrix:

```python
X_new = (np.where(np.isnan(H_new), medians, H_new) - mu) / sigma
X_new = np.column_stack((np.ones(len(X_new)), X_new))
scores = predictScores(beta, X_new)
predictions = scores >= threshold
```

```bash
python -m Models.Logistic_Regression.LogisticRegression
```
