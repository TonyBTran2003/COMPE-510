# CatBoost

CatBoost fits symmetric trees to the temporal predictors. The same split is
applied at every node of a given tree level. With missing values represented by
$x_j=-\infty$ under Min mode, the leaf index for split feature $j_{br}$ and
threshold $q_{br}$ is

$$
\ell_b(x)=\sum_{r=0}^{d_b-1}2^r\mathbf1[x_{j_{br}}>q_{br}].
$$

The raw score is formed by adding the tree outputs. Weighted logistic loss is
used, with benign weight one and attack weight $n_0/n_1$. Missing values use
CatBoost's Min mode. The boosting scheme is Plain.

The configuration set contains depths $\{4,6\}$ and leaf L2 penalties
$\{1,10,100\}$. Learning rate is 0.05. Bernoulli row sampling and feature
sampling both use fraction 0.8. The border count is 128 and the seed is 42.

Each configuration starts with 600 rounds. Thursday AP is calculated at every
tree prefix. If the best prefix is in the final 10% of the budget, the budget
is doubled up to 2,400 rounds. Exact AP ties retain the earliest tree count and
configuration, ordered by depth then penalty. A repeated configuration records
its latest completed budget.

The selected configuration uses depth 6, penalty 100, and 31 trees. Its raw
margin threshold is $\tau=-1.28933043$, selected by Thursday F1.

`model.cbm` stores the retained trees. The selected configuration and resolved
parameters are included in `metrics.json` under
`Models/Results/CatBoost/catboost_5s/`.

```bash
python -m Models.CatBoost.CatBoost
```
