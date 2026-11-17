# Related Work

Statistical traffic measurements, PCA, and temporal models have been used for
network attack and anomaly detection. The present method combines these
elements for supervised classification of five second traffic segments.

Sharafaldin et al. [1] introduced CICIDS2017 and compared seven classifiers
using more than 80 flow measurements. Their features include packet sizes,
interarrival times, flow duration, and TCP flags. The reported weighted F1 is
0.98 for ID3 and 0.97 for random forest. These results establish the relevance
of the traffic measurements. The present method obtains 51 interval
measurements directly from packet headers and labels each interval by overlap
with the attack schedule. Its observation unit and attack class F1 differ from
the flow observations and weighted F1 in [1].

Elsayed et al. [2] compared PCA and linear predictive coding (LPC) on CICIDS2017
with 78 features, 15 classes, and a stratified 80/20 partition. Random forest
gave weighted F1 of 0.9981 with the original features and 0.9972 with four
principal components. Macro F1 decreased from 0.9055 to 0.7852. The findings
show that the effect of compression depends on the class averaging measure.
Their LPC follows the feature order within a flow. Here, temporal features
follow earlier traffic intervals, and complete days determine the partitions.

Lakhina et al. [3] used PCA to separate network traffic into modeled and
residual subspaces. Large residual energy identifies traffic anomalies. Zhang
et al. [4] studied temporal and spatial methods, including ARIMA and PCA, to
detect and infer anomalies from aggregate network measurements. These studies
provide the basis for using correlation among traffic measurements and their history.
The present classifier uses retained PCA scores, their lags, past statistics,
and differences as supervised inputs. Residual subspace energy and ARIMA
prediction errors would provide additional representations for comparison.

Jairu and Mailewa [5] compared supervised classifiers on CICIDS2017 subsets
using 14 flow features selected by correlation and an 80/20 partition. Logistic
regression achieved approximately 96.93% accuracy on Tuesday traffic, while
random forest performed best in several other subsets. The results show that
classifier ranking depends on the traffic subset and representation.

In the present method, normalization and PCA are fitted on Monday–Wednesday
data. Fifteen components retain 95.3453% of training variance and produce
1,500 temporal predictors. Thursday selects model parameters and the F1
threshold. Friday supplies the test observations. Logistic regression gives
Friday AP 65.2% and F1 69.5% among the saved configurations. Interpretation of
these values depends on the chronological partition, scheduled interval labels,
and prior use of the capture week during method development.

## References

1. I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization,” ICISSP, 2018, pp. 108–116. DOI: 10.5220/0006639801080116. [Paper](https://pdfs.semanticscholar.org/2342/9b5be933e16e6988da9a322ad95dfdc8c4b0.pdf).
2. N. Elsayed, Z. ElSayed, and N. Asadizanjani, “Dimensionality Reduction for Cyberattack Classification: A Comparative Evaluation of PCA and Linear Predictive Coding,” arXiv:2606.05584, 2026. [Preprint](https://arxiv.org/abs/2606.05584).
3. A. Lakhina, M. Crovella, and C. Diot, “Diagnosing Network-Wide Traffic Anomalies,” ACM SIGCOMM, 2004, pp. 219–230. [Paper](https://conferences.sigcomm.org/sigcomm/2004/papers/p405-lakhina111.pdf).
4. Y. Zhang, Z. Ge, A. Greenberg, and M. Roughan, “Network Anomography,” Internet Measurement Conference, 2005, pp. 317–330. [Paper](https://www.usenix.org/legacy/event/imc05/tech/full_papers/zhang/zhang.pdf).
5. P. Jairu and A. B. Mailewa, “Network Anomaly Uncovering on CICIDS-2017 Dataset: A Supervised Artificial Intelligence Approach,” IEEE eIT, 2022. DOI: 10.1109/eIT53891.2022.9814045. [Paper](https://ieeexplore.ieee.org/abstract/document/9814045/).
