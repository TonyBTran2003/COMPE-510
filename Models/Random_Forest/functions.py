from Models.Common.functions import *
from sklearn.ensemble import RandomForestClassifier


def predictScores(forest, H):
    # Mean attack proportion across the tree leaves.
    return forest.predict_proba(H)[:, 1]


def trainRandomForest(H, y, num_trees=300, min_leaf=5, seed=42):

    forest = RandomForestClassifier(n_estimators=num_trees, min_samples_leaf=min_leaf, class_weight="balanced",
                                    random_state=seed)
    forest.fit(H, y)
    return forest
