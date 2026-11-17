from pathlib import Path
import numpy as np

from Problem_and_Data.Normalization_PCA.functions import *


def main():
    folder = Path(__file__).resolve().parent
    input_file = folder.parent / "Preprocessing" / "data" / "splits_5s.npz"
    output_file = folder / "data" / "pca_5s.npz"

    with np.load(input_file) as data:
        X_train, X_val, X_test = data["X_train"], data["X_val"], data["X_test"]
        y_train, y_val, y_test = data["y_train"], data["y_val"], data["y_test"]
        t, names = data["window_start"], data["feature_names"]
        window_seconds = data["window_seconds"].item()

    Z_train, mu, sigma = featureNormalize(X_train)
    Z_val = (X_val - mu) / sigma
    Z_test = (X_test - mu) / sigma

    V, ratio = fitPCA(Z_train)
    k = V.shape[1]
    X_train_pca = projectPCA(Z_train, V)
    X_val_pca = projectPCA(Z_val, V)
    X_test_pca = projectPCA(Z_test, V)
    print(f"{len(names)} features -> {k} principal components")
    print(f"Retained training variance: {ratio[:k].sum():.2%}")
    print("Training:", X_train_pca.shape, "Validation:", X_val_pca.shape, "Test:", X_test_pca.shape)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_file,
                        X_train_pca=X_train_pca, y_train=y_train,
                        X_val_pca=X_val_pca, y_val=y_val,
                        X_test_pca=X_test_pca, y_test=y_test,
                        mu=mu, sigma=sigma, V=V, explained_variance_ratio=ratio,
                        retained_variance=ratio[:k].sum(), window_start=t,
                        feature_names=names, window_seconds=window_seconds)
    print("Output:", output_file)


if __name__ == "__main__":
    main()
