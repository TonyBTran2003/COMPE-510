from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from typing import Literal

def make_model(n_neighbors=5, weights: Literal["uniform", "distance"] = "distance", p=2):
    return make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(
            n_neighbors=n_neighbors,
            weights=weights,
            p=p,
            n_jobs=2
        )
    )