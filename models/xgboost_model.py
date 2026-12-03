"""Outside-class method: library XGBoost with shallow boosted trees."""
from xgboost import XGBClassifier
from config import SEED


def make_model(max_depth=3, n_estimators=150, learning_rate=0.05, min_child_weight=1,
               subsample=1.0, colsample_bytree=1.0, reg_lambda=1.0):
    return XGBClassifier(max_depth=max_depth, n_estimators=n_estimators,
                         learning_rate=learning_rate, min_child_weight=min_child_weight,
                         subsample=subsample, colsample_bytree=colsample_bytree,
                         reg_lambda=reg_lambda, objective="binary:logistic",
                         eval_metric="logloss", tree_method="hist",
                         n_jobs=2, random_state=SEED)
