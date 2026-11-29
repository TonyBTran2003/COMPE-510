"""Outside-class method: library AdaBoost with depth-one decision trees."""
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from config import SEED


def make_model(n_estimators=100, learning_rate=0.5):
    return AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1, random_state=SEED),
        n_estimators=n_estimators, learning_rate=learning_rate,
        random_state=SEED,
    )
