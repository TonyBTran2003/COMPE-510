import numpy as np
from Models.Common.functions import *
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compareModels(y, scores, thresholds):
    m = scores.shape[1]
    M = np.zeros((m, 10))
    for j in range(m):
        M[j] = scoreMetrics(y, scores[:, j], thresholds[j])
    return M


def describeConfiguration(report):
    model = report["model"]
    if model in ["logistic_regression", "linear_svm"]:
        return f"C={report['C']}, tolerance={report['tolerance']}"
    if model == "random_forest":
        p = report["parameters"]
        return f"{p['n_estimators']} trees, minimum leaf {p['min_samples_leaf']}, max depth {p['max_depth']}"
    if model == "xgboost":
        return f"{report['saved_rounds']} retained rounds, max depth {report['parameters']['max_depth']}"
    if model == "binary_adaboost":
        return f"{report['training']['selected_rounds']} retained stumps, learning rate {report['learning_rate']}"
    if model == "gaussian_naive_bayes":
        return f"{report['variant']}, {report['predictors']} predictors, smoothing {report['smoothing']}"
    if model == "catboost":
        selected = report["selected"]
        return f"depth {selected['depth']}, L2 {selected['l2_leaf_reg']}, {selected['best_round']} retained trees"
    return model


def loadComparison(folder, runs):
    records, val_scores, test_scores, thresholds = [], [], [], []
    for label, run in runs:
        predictions, report = loadResults(folder / run)
        records.append({"label": label, "source": "Models/Results/" + run,
                        "configuration": describeConfiguration(report), "predictions": predictions, "report": report})
        val_scores.append(predictions["val_scores"])
        test_scores.append(predictions["test_scores"])
        thresholds.append(report["threshold"])
    y_val = records[0]["predictions"]["y_val"]
    y_test = records[0]["predictions"]["y_test"]
    S_val = np.column_stack(val_scores)
    S_test = np.column_stack(test_scores)
    return y_val, y_test, S_val, S_test, np.array(thresholds), records


def loadResults(folder):
    with np.load(folder / "predictions.npz") as data:
        predictions = dict(data)
    report = json.loads((folder / "metrics.json").read_text())
    return predictions, report


def plotPrecisionRecall(results, split, filename):
    fig, ax = plt.subplots(figsize=(12, 6.5))
    colors = plt.get_cmap("tab10").colors
    for j, result in enumerate(results):
        predictions, report = result["predictions"], result["report"]
        y, scores = predictions["y_" + split], predictions[split + "_scores"]
        precision, recall, thresholds = precisionRecallCurve(y, scores)
        ap = averagePrecision(y, scores)
        label = f"{result['label']}  |  AP {ap:.1%}"
        style = "--" if report["predictors"] == 15 else "-"
        ax.step(recall, precision, color=colors[j % len(colors)],
                linestyle=style, label=label)
        metrics = evaluatePerformance(y, scores, report["threshold"])
        ax.scatter(metrics["attack_recall"], metrics["attack_precision"],
                   color=colors[j % len(colors)])

    prevalence = results[0]["predictions"]["y_" + split].mean()
    ax.axhline(prevalence, color="0.5", linestyle=":", label=f"Attack prevalence  |  {prevalence:.1%}")
    title = "Thursday validation" if split == "val" else "Friday test"
    ax.set(title=title, xlabel="Attack recall", ylabel="Attack precision",
           xlim=(0, 1.01), ylim=(0, 1.02))
    ax.grid()
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.suptitle("Attack classification in 5 s segments")
    fig.text(0.08, 0.065, "Dots: validation F1 thresholds. Dashed curve: 15 current PCA scores. Temporal models: 1,500 predictors.")
    fig.text(0.08, 0.035, "Parameter selection differs by model. The capture week was inspected during method development.")
    fig.subplots_adjust(left=0.08, right=0.62, bottom=0.16, top=0.88)
    fig.savefig(filename.with_suffix(".png"))
    fig.savefig(filename.with_suffix(".pdf"))
    plt.close(fig)


def saveComparison(output_folder, results):
    rows, summary = [], []
    for result in results:
        predictions, report = result["predictions"], result["report"]
        description = {"model": result["label"], "configuration": result["configuration"],
                       "source": result["source"], "predictors": report["predictors"]}
        selected = {**description, "threshold": report["threshold"]}
        for split, prefix in [("validation", "val"), ("test", "test")]:
            y, scores = predictions["y_" + prefix], predictions[prefix + "_scores"]
            for selection in ["default", "validation_selected"]:
                saved = [r for r in report["metrics"] if r["split"] == split and r["selection"] == selection]
                cutoff = saved[0]["threshold"]
                metrics = evaluatePerformance(y, scores, cutoff)
                rows.append({**description, "split": split, "selection": selection,
                             "threshold": cutoff, **metrics})
                if selection == "validation_selected":
                    for key in ["average_precision", "attack_precision", "attack_recall",
                                "attack_f1", "false_positives", "false_positive_rate"]:
                        selected[split + "_" + key] = metrics[key]
        summary.append(selected)
    output_folder.mkdir(parents=True, exist_ok=True)
    saveTable(output_folder / "metrics.csv", rows)
    saveTable(output_folder / "summary.csv", summary)
    configurations = [{"model": r["label"], "configuration": r["configuration"],
                       "source": r["source"], "predictors": r["report"]["predictors"],
                       "threshold": r["report"]["threshold"]} for r in results]
    saveTable(output_folder / "configurations.csv", configurations)
    predictions = results[0]["predictions"]
    report = {"configurations": configurations, "window_seconds": 5,
              "validation_rows": len(predictions["y_val"]), "test_rows": len(predictions["y_test"]),
              "validation_attack_prevalence": float(predictions["y_val"].mean()),
              "test_attack_prevalence": float(predictions["y_test"].mean()),
              "metrics_recomputed": True,
              "retrained": False, "thresholds_reselected": False,
              "includes_validation_only_audit_models": False,
              "scope": "Parameter selection differs by model. The capture week was inspected during method development."}
    (output_folder / "comparison.json").write_text(json.dumps(report) + "\n")
