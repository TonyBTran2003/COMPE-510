# Network Attack Detection

The method classifies attack activity in five second segments of CICIDS2017
traffic. Packet headers are represented by 51 statistical features. Principal
component analysis (PCA) reduces this representation to 15 components, which are
expanded into 1,500 temporal predictors. Seven classifiers are fitted to the
resulting matrices.

The calculation is given by

$$
\mathcal P_t \xrightarrow{\phi} x_t\in\mathbb R^{51}
\xrightarrow{\text{normalization and PCA}} z_t\in\mathbb R^{15}
\xrightarrow{\text{temporal expansion}} h_t\in\mathbb R^{1500}
\xrightarrow{f} s_t,
\qquad \hat y_t=\mathbf1[s_t\geq\tau].
$$

Here, $\mathcal P_t$ contains the packets in interval $t$, $s_t$ is the classifier
score, and $\tau$ is selected by validation F1. The label $y_t$ indicates overlap
with a scheduled attack interval.

The July 3–7, 2017 captures contain 56,370,702 packets and produce 29,393 segments.
The chronological partition is shown below.

| Partition | Capture days | Segments | Attack segments |
|---|---|---:|---:|
| Training | Monday–Wednesday | 17,765 | 2,568 |
| Validation | Thursday | 5,830 | 1,368 |
| Test | Friday | 5,798 | 1,524 |

Normalization, PCA, and classifier fitting use the training data.
Thursday determines model selection and the decision threshold. Friday is used
to calculate the test metrics.

| Calculation | Source |
|---|---|
| Packet extraction | [Packet_Processing](Problem_and_Data/Packet_Processing/README.md) |
| Statistical features and labels | [Preprocessing](Problem_and_Data/Preprocessing/README.md) |
| Normalization and PCA | [Normalization_PCA](Problem_and_Data/Normalization_PCA/README.md) |
| Temporal features | [Temporal_Features](Problem_and_Data/Temporal_Features/README.md) |
| Classifiers | [Models](Models/README.md) |
| Metrics and results | [Comparison](Models/Comparison/README.md) |
| Related work | [Related_Work](Related_Work/Related_Work.md) |

## Execution

Run from the repository root:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_project.py
```

Place the five captures in `pcap/`:

```text
Monday-WorkingHours.pcap
Tuesday-WorkingHours.pcap
Wednesday-workingHours.pcap
Thursday-WorkingHours.pcap
Friday-WorkingHours.pcap
```

The driver constructs the features, fits the classifiers, and compares their predictions. Set
`process_data = False` in `run_project.py` to use the saved temporal matrix at
`Problem_and_Data/Temporal_Features/data/history_5s.npz`. Each run overwrites its
generated outputs.
