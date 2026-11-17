from pathlib import Path
import numpy as np

from Problem_and_Data.Preprocessing.functions import *


def main():
    folder = Path(__file__).resolve().parent
    input_file = folder.parent / "Packet_Processing" / "data" / "packets.csv"
    schedule_file = folder / "attack_schedule.csv"
    output_file = folder / "data" / "splits_5s.npz"
    window_seconds = 5

    X, t = buildFeatureMatrix(input_file, report=True)
    y = labelAttacks(t, window_seconds, schedule_file)
    names = baseFeatureNames()
    print("Feature matrix:", X.shape)
    print("Attack segments:", y.sum())

    X_train, y_train, X_val, y_val, X_test, y_test = splitData(X, y, t)
    print("Training:", X_train.shape, "Validation:", X_val.shape, "Test:", X_test.shape)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_file,
                        X_train=X_train, y_train=y_train,
                        X_val=X_val, y_val=y_val,
                        X_test=X_test, y_test=y_test,
                        window_start=t, feature_names=names, window_seconds=window_seconds)
    print("Output:", output_file)


if __name__ == "__main__":
    main()
