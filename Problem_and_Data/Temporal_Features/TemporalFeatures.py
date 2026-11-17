from pathlib import Path
import numpy as np

from Problem_and_Data.Temporal_Features.functions import *


def main():
    folder = Path(__file__).resolve().parent
    input_file = folder.parent / "Normalization_PCA" / "data" / "pca_5s.npz"
    output_file = folder / "data" / "history_5s.npz"

    with np.load(input_file) as data:
        Z_train, Z_val, Z_test = data["X_train_pca"], data["X_val_pca"], data["X_test_pca"]
        y_train, y_val, y_test = data["y_train"], data["y_val"], data["y_test"]
        t = data["window_start"]
        window_seconds = data["window_seconds"].item()

    lags = np.concatenate((np.arange(1, 61), [90, 120, 180]))
    windows = [3, 6, 12, 24, 60, 120, 180]
    differences = [1, 3, 6, 12, 24, 60, 120, 180]

    Z = np.vstack((Z_train, Z_val, Z_test))
    H = buildHistory(Z, t, lags, windows, differences)
    names = historyFeatureNames(Z.shape[1], lags, windows, differences)

    a = len(Z_train)
    b = a + len(Z_val)
    H_train, H_val, H_test = H[:a], H[a:b], H[b:]
    print(f"{Z.shape[1]} PCs -> {H.shape[1]} predictors per 5 s segment")
    print("Training:", H_train.shape, "Validation:", H_val.shape, "Test:", H_test.shape)
    print("Day boundaries contain unavailable history.")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_file,
                        H_train=H_train, y_train=y_train,
                        H_val=H_val, y_val=y_val,
                        H_test=H_test, y_test=y_test,
                        window_start=t, feature_names=names, window_seconds=window_seconds,
                        lags=lags, rolling_windows=windows, difference_lags=differences,
                        pca_file=str(input_file))
    print("Output:", output_file)


if __name__ == "__main__":
    main()
