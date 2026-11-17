import numpy as np
from Models.Common.functions import *
from catboost import CatBoostClassifier


def selectRounds(model, H_val, y_val):
    scores = model.staged_predict(H_val, prediction_type="RawFormulaVal")
    ap = np.array([averagePrecision(y_val, score) for score in scores])
    best_round = int(np.argmax(ap)) + 1
    return best_round, float(ap[best_round - 1])


def selectCatBoost(H_train, y_train, H_val, y_val, depths, penalties,
                   initial_rounds=600, max_rounds=2400, seed=42):
    best_ap = -1.0
    best_depth, best_penalty = None, None
    for depth in sorted(set(depths)):
        for penalty in sorted(set(penalties)):
            rounds = initial_rounds
            while True:
                print(f"Depth={depth}, L2={penalty}, round budget={rounds}")
                model = trainCatBoost(H_train, y_train, depth, penalty, rounds, seed)
                best_round, ap = selectRounds(model, H_val, y_val)
                near_limit = best_round >= 0.9 * rounds
                print(f"Selected round {best_round}, validation AP={ap:.5f}")

                # Exact AP ties retain the first configuration.
                same_choice = ap == best_ap and depth == best_depth and penalty == best_penalty
                if ap > best_ap or same_choice:
                    best_ap = ap
                    best_depth, best_penalty = depth, penalty
                    selected = {"depth": int(depth), "l2_leaf_reg": float(penalty),
                                "evaluated_rounds": rounds, "best_round": best_round,
                                "validation_ap": ap, "near_round_limit": bool(near_limit)}
                    model.shrink(best_round)
                    best_model = model
                if not near_limit or rounds >= max_rounds:
                    break
                rounds = min(2 * rounds, max_rounds)

    return best_model, selected


def predictScores(model, H):
    # Raw margins preserve score ordering.
    return model.predict(H, prediction_type="RawFormulaVal")


def trainCatBoost(H, y, depth=6, penalty=10, rounds=600, seed=42):
    positive_weight = float(np.sum(y == 0) / np.sum(y == 1))
    model = CatBoostClassifier(
        iterations=rounds, learning_rate=0.05,
        depth=depth, l2_leaf_reg=penalty, class_weights=[1, positive_weight],
        bootstrap_type="Bernoulli", subsample=0.8, rsm=0.8,
        border_count=128, random_seed=seed, allow_writing_files=False)
    model.fit(H, y, verbose=100)
    return model
