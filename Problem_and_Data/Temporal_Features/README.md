# Temporal Features

Let $z_{t,j}$ denote PCA component $j$ in segment $t$. The temporal expansion
uses three sets of segment offsets:

$$
\begin{aligned}
\mathcal L&=\{1,\ldots,60,90,120,180\},\\
\mathcal W&=\{3,6,12,24,60,120,180\},\\
\mathcal D&=\{1,3,6,12,24,60,120,180\}.
\end{aligned}
$$

For each component, lag and difference features are given by

$$
L_{t,j,\ell}=z_{t-\ell,j},\qquad
D_{t,j,d}=z_{t,j}-z_{t-d,j}.
$$

For $w\in\mathcal W$, define the past vector
$P_{t,j,w}=(z_{t-1,j},\ldots,z_{t-w,j})$. Its mean, population standard
deviation, minimum, and maximum supply four rolling features.

The component history matrix $H_j$ contains the lag columns, rolling statistics,
and difference columns in that order. The complete matrix is

$$
H=[Z\mid H_1\mid\cdots\mid H_{15}]\in\mathbb R^{n\times1500},\qquad
1500=15[1+63+4(7)+8].
$$

Each UTC capture day starts a new history. Unavailable values are stored as
`NaN`, affecting the first 180 rows of each day. The longest history is 900
seconds. The current segment's PCA scores occupy the first 15 columns.

```python
H = buildHistory(Z, t, lags, windows, differences)
H_train, H_val, H_test = H[:a], H[a:b], H[b:]
```

`data/history_5s.npz` stores the three temporal matrices, labels, feature names,
offset sets, and timestamps. Their shapes are `(17765, 1500)`, `(5830, 1500)`,
and `(5798, 1500)`.

```bash
python -m Problem_and_Data.Temporal_Features.TemporalFeatures
```
