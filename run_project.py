from Problem_and_Data.Packet_Processing.PacketProcessing import main as processPackets
from Problem_and_Data.Preprocessing.Preprocessing import main as buildFeatures
from Problem_and_Data.Normalization_PCA.PCA import main as runPCA
from Problem_and_Data.Temporal_Features.TemporalFeatures import main as buildHistory

from Models.Logistic_Regression.LogisticRegression import main as logisticRegression
from Models.Random_Forest.RandomForest import main as randomForest
from Models.XGBoost.XGBoost import main as xgboost
from Models.Linear_SVM.LinearSVM import main as linearSVM
from Models.AdaBoost.AdaBoost import main as adaBoost
from Models.Naive_Bayes.NaiveBayes import main as naiveBayes
from Models.CatBoost.CatBoost import main as catBoost

from Models.Comparison.Comparison import main as compareModels


# False reuses the saved temporal matrix.
process_data = True


def main():
    if process_data:
        processPackets()
        buildFeatures()
        runPCA()
        buildHistory()

    logisticRegression()
    randomForest()
    xgboost()
    linearSVM()
    adaBoost()
    naiveBayes()
    catBoost()
    compareModels()


if __name__ == "__main__":
    main()
