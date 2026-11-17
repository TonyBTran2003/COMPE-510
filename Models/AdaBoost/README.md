# AdaBoost

AdaBoost fits decision stumps to the temporal matrix after training median
imputation. The initial weight of row $i$ is $w_i=1/(2n_{y_i})$, assigning
half of the total weight to each class.

For stump $b$, let $h_b(x)\in\{-1,1\}$ be its vote. The weighted error,
coefficient, and weight update are given by

$$
\epsilon_b=\frac{\sum_iw_i\mathbf1[h_b(x_i)\ne2y_i-1]}{\sum_iw_i},\qquad
\alpha_b=\frac\eta2\log\frac{1-\epsilon_b}{\epsilon_b},
$$

$$
w_i\leftarrow w_i\exp[-\alpha_b(2y_i-1)h_b(x_i)],\qquad
w\leftarrow w/\sum_iw_i.
$$

Here, $\eta=0.5$. Each stump has depth one and minimum leaf size five.
The random seed is 42. The coefficient calculation bounds a zero error at
$10^{-15}$. Training ends at zero error, error reaching one half, validation
patience 20, or the maximum of 100 rounds.

The ensemble score is the weighted vote

$$
s(x)=\sum_{b=1}^{B}\alpha_b h_b(x).
$$

Thursday AP selects the retained prefix and Thursday F1 selects its threshold.
The selected model retains 17 stumps and uses $\tau=0.0905400885$.

`trees.joblib` stores the stumps. `settings.npz` stores their coefficients,
training medians, feature order, and threshold. Both are written to
`Models/Results/AdaBoost/adaboost_5s/`.

```bash
python -m Models.AdaBoost.AdaBoost
```
