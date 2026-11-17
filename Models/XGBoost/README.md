# XGBoost

XGBoost fits an additive tree score to the temporal matrix. For tree $f_b$ and
learning rate $\eta$, the model is represented by

$$
F_B(x)=F_0(x)+\eta\sum_{b=1}^{B}f_b(x),\qquad
s(x)=\frac1{1+e^{-F_B(x)}}.
$$

The training objective combines weighted logistic loss with a leaf penalty:

$$
J=\sum_iw_i[\log(1+e^{F_i})-y_iF_i]+\sum_b\Omega(f_b).
$$

Benign rows receive weight one and attack rows receive $n_0/n_1$.
The settings are depth 5, $\eta=0.05$, minimum child weight 5, row and column
sampling fractions 0.8, and leaf L2 penalty 2. Histogram splits and native
missing value routing are used. The random seed is 42.

The maximum tree count is 2,000. Thursday AP determines the retained prefix,
with patience 50. The saved fit retains 170 trees. Thursday F1 then selects
$\tau=0.00639781961$.

`model.json` contains the retained trees. It is stored with `settings.npz` in
`Models/Results/XGBoost/xgboost_5s/`.

```bash
python -m Models.XGBoost.XGBoost
```
