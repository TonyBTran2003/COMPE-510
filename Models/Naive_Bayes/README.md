# Gaussian Naive Bayes

Gaussian Naive Bayes is fitted to two representations: the full temporal
matrix with 1,500 columns and the 15 current PCA scores. Each representation is
imputed and normalized using its training statistics.

For class $c$, let $n_c$ denote its row count. Class parameters are given by

$$
\mu_{cj}=\frac1{n_c}\sum_{i:y_i=c}X_{ij},\qquad
v_{cj}=\frac1{n_c}\sum_{i:y_i=c}(X_{ij}-\mu_{cj})^2,\qquad
\pi_c=n_c/n.
$$

Variance smoothing uses
$\widetilde v_{cj}=v_{cj}+a\max(\max_j\operatorname{Var}(X_j),10^{-15})$.
Conditional independence gives the log odds score

$$
s(x)=\log\frac{\pi_1}{\pi_0}+\frac12\sum_j
\left[\log\frac{\widetilde v_{0j}}{\widetilde v_{1j}}
+\frac{(x_j-\mu_{0j})^2}{\widetilde v_{0j}}
-\frac{(x_j-\mu_{1j})^2}{\widetilde v_{1j}}\right].
$$

Thursday AP selects $a$ from $\{10^{-9},10^{-8},\ldots,10^6\}$. The saved
temporal model uses $a=10$, while the current PCA model uses $a=10^5$.
Thursday F1 selects the corresponding score thresholds.

Each `model.npz` contains the class distributions, priors, imputation and
scaling parameters, column indices, and threshold. Results are stored under
`Models/Results/Naive_Bayes/naive_bayes_5s_expanded/`.

```bash
python -m Models.Naive_Bayes.NaiveBayes
```
