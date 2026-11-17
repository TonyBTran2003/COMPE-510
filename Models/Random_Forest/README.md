# Random Forest

A forest of 300 classification trees is fitted to the 1,500 temporal predictors.
Each tree uses a bootstrap sample of the training rows. At each split,
$\lfloor\sqrt{1500}\rfloor=38$ candidate features are considered. A leaf
contains at least five training rows.

For class proportions $\pi_c$, the split impurity is given by

$$
G=1-\sum_{c\in\{0,1\}}\pi_c^2.
$$

Training weights are balanced as $w_i=n/(2n_{y_i})$. Each tree learns the branch
used by missing values. If $p_b(x)$ is the weighted attack proportion in the
leaf of tree $b$, the forest score is

$$
s(x)=\frac1{300}\sum_{b=1}^{300}p_b(x).
$$

```python
forest = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                class_weight="balanced", random_state=42)
forest.fit(H_train, y_train)
scores = forest.predict_proba(H_test)[:, 1]
```

Thursday F1 selects $\tau=0.146281396$. `forest.joblib` and `settings.npz` are stored in
`Models/Results/Random_Forest/forest_5s/`.

```bash
python -m Models.Random_Forest.RandomForest
```
