# Normalization and PCA

The training matrix $X\in\mathbb R^{17765\times51}$ determines the feature
means and population standard deviations:

$$
\mu_j=\frac1n\sum_i X_{ij},\qquad
\sigma_j=\sqrt{\frac1n\sum_i(X_{ij}-\mu_j)^2}.
$$

The effective scale is set to one for constant columns. Each partition is
normalized using these training parameters.

```python
mu = X_train.mean(axis=0)
sigma = X_train.std(axis=0)
sigma[sigma == 0] = 1
Z_train = (X_train - mu) / sigma
Z_val = (X_val - mu) / sigma
Z_test = (X_test - mu) / sigma
```

PCA is obtained from $Z_{\mathrm{train}}=U\Sigma V^{\mathsf T}$. For singular
values $s_j$, the retained dimension is defined by

$$
\rho_j=\frac{s_j^2}{\sum_\ell s_\ell^2},\qquad
k=\min\left\{q:\sum_{j=1}^q\rho_j\geq0.95\right\}.
$$

The calculation retains 15 components and 95.3453% of training variance.
For each partition, the projected matrix is $ZV_k$.

```python
_, s, Vt = np.linalg.svd(Z_train, full_matrices=False)
ratio = s ** 2 / np.sum(s ** 2)
V = Vt[:k].T
X_pca = Z @ V
```

`data/pca_5s.npz` stores the projected matrices, labels, training means and
scales, retained directions, variance ratios, and timestamps.

```bash
python -m Problem_and_Data.Normalization_PCA.PCA
```
