# Traffic Representation

The CICIDS2017 captures are converted into packet records, statistical feature
vectors, PCA scores, and temporal predictors. The observation unit is a fixed
five second interval. Its label indicates scheduled attack activity.

| Representation | Columns | Calculation |
|---|---:|---|
| Packet record | 15 | [Header extraction](Packet_Processing/README.md) |
| Interval vector $x_t$ | 51 | [Statistical expansion](Preprocessing/README.md) |
| PCA vector $z_t$ | 15 | [Projection](Normalization_PCA/README.md) |
| Temporal vector $h_t$ | 1,500 | [History expansion](Temporal_Features/README.md) |

The matrices are partitioned by capture day. Monday–Wednesday supplies the
training data, Thursday supplies validation data, and Friday supplies test data.
