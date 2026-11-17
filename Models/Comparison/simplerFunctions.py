import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from Models.AdaBoost.functions import *
from Models.AdaBoost.functions import predictScores as predictAdaBoost
from Models.Common.functions import *
from Models.CatBoost.functions import *
import joblib


def scoresForModel(name, model, medians, H):
    if name == "adaboost":
        X = np.where(np.isnan(H), medians, H)
        trees, alpha = model
        return predictAdaBoost(trees, alpha, X)
    if name == "catboost":
        return model.predict(H, prediction_type="RawFormulaVal")
    return model.predict_proba(H)[:, 1]


def fitSimplerModels(H, y, name):
    n0 = np.sum(y == 0)
    n1 = np.sum(y == 1)
    positive_weight = float(n0 / n1)

    if name == "random_forest":
        model = RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=5,
                                       class_weight="balanced", random_state=42)
        model.fit(H, y)
        return model, None

    if name == "xgboost":
        model = XGBClassifier(n_estimators=170, learning_rate=0.05, max_depth=3,
                              min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                              reg_lambda=2, scale_pos_weight=positive_weight,
                              random_state=42)
        model.fit(H, y, verbose=False)
        return model, None

    if name == "catboost":
        model = trainCatBoost(H, y, depth=4, penalty=100, rounds=31)
        return model, None

    if name == "adaboost":
        X, medians = imputeMissing(H)
        weights = np.where(y == 1, 1 / (2 * n1), 1 / (2 * n0))
        trees, coefficients = [], []
        rng = np.random.RandomState(42)
        for j in range(8):
            tree = DecisionTreeClassifier(max_depth=1, min_samples_leaf=5,
                                          random_state=rng.randint(2147483647))
            tree.fit(X, y, sample_weight=weights)
            predicted = tree.predict(X)
            weights, alpha, error = updateWeights(weights, y, predicted, 0.5)
            if alpha == 0:
                break
            trees.append(tree)
            coefficients.append(alpha)
            if error == 0:
                break
        return (trees, np.array(coefficients)), medians


def saveSimplerModel(folder, name, model, medians):
    if name == "random_forest":
        joblib.dump(model, folder / "model.joblib")
    elif name == "xgboost":
        model.save_model(folder / "model.json")
    elif name == "catboost":
        model.save_model(str(folder / "model.cbm"))
    else:
        trees, alpha = model
        joblib.dump(trees, folder / "trees.joblib")
        np.savez_compressed(folder / "preprocessing.npz", medians=medians, alpha=alpha)
