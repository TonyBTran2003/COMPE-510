"""Outside-class method: library XGBoost with shallow boosted trees."""
from xgboost import XGBClassifier
from config import SEED


def make_model(max_depth=3, n_estimators=150):
    return XGBClassifier(max_depth=max_depth, n_estimators=n_estimators,
                         learning_rate=0.05, objective="binary:logistic",
                         eval_metric="logloss", tree_method="hist",
                         n_jobs=2, random_state=SEED)
