from pathlib import Path

from Models.Comparison.evaluation import *


def main():
    folder = Path(__file__).resolve().parent
    results_folder = folder.parent / "Results"
    output_folder = results_folder / "Comparison"
    runs = [
        ("Logistic regression", "Logistic_Regression/logistic_5s"),
        ("Random forest", "Random_Forest/forest_5s"),
        ("XGBoost", "XGBoost/xgboost_5s"),
        ("Linear SVM", "Linear_SVM/svm_5s"),
        ("AdaBoost", "AdaBoost/adaboost_5s"),
        ("Gaussian NB", "Naive_Bayes/naive_bayes_5s_expanded/history"),
        ("CatBoost", "CatBoost/catboost_5s"),
        ("Gaussian NB: current PCs", "Naive_Bayes/naive_bayes_5s_expanded/current_pca"),
    ]

    y_val, y_test, S_val, S_test, thresholds, records = loadComparison(results_folder, runs)

    M_val = compareModels(y_val, S_val, thresholds)
    M_test = compareModels(y_test, S_test, thresholds)
    for j in range(len(runs)):
        label = runs[j][0]
        print(f"{label}: Thursday AP {M_val[j, 0]:.1%}, "
              f"Friday AP {M_test[j, 0]:.1%}, Friday F1 {M_test[j, 3]:.1%}")

    saveComparison(output_folder, records)

    plotPrecisionRecall(records, "val", output_folder / "precision_recall_validation")
    plotPrecisionRecall(records, "test", output_folder / "precision_recall_test")
    print("Output:", output_folder)


if __name__ == "__main__":
    main()
