import numpy as np
from Models.Common.functions import *
from xgboost import XGBClassifier
from xgboost.callback import EarlyStopping


def predictScores(model, H):
    return model.predict_proba(H)[:, 1]


def trainXGBoost(H_train, y_train, H_val, y_val, max_rounds=2000, patience=50, seed=42):
    positive_weight = float(np.sum(y_train == 0) / np.sum(y_train == 1))

    stopping = EarlyStopping(rounds=patience, maximize=True, save_best=True)
    model = XGBClassifier(n_estimators=max_rounds, learning_rate=0.05, max_depth=5,
                          min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                          reg_lambda=2, scale_pos_weight=positive_weight,
                          eval_metric=averagePrecision, callbacks=[stopping],
                          random_state=seed)
    model.fit(H_train, y_train, eval_set=[(H_val, y_val)], verbose=False)
    return model
