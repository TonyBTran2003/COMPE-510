"""Step 3: exploratory data analysis, sizes, statistics and plots for the report."""
import argparse
import json
import platform
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from config import DATA, RESULTS, FEATURES
from data_utils import load_intervals


def main(data_dir=DATA, results_dir=RESULTS):
    table = load_intervals(data_dir)
    folder = results_dir / "eda"
    folder.mkdir(parents=True, exist_ok=True)
    environment = {"python": platform.python_version(), "platform": platform.platform(), "packages": {}}
    for package in ["numpy", "pandas", "scikit-learn", "xgboost", "scapy", "matplotlib", "joblib", "streamlit"]:
        try:
            environment["packages"][package] = version(package)
        except PackageNotFoundError:
            environment["packages"][package] = None
    (folder / "environment.json").write_text(json.dumps(environment, indent=2))
    summary = table.groupby(["date", "split"], sort=True).agg(
        intervals=("label", "size"), attacks=("label", "sum"), packets=("packet_count", "sum")
    ).reset_index()
    summary["normal"] = summary["intervals"] - summary["attacks"]
    summary["attack_fraction"] = summary["attacks"] / summary["intervals"]
    summary.to_csv(folder / "daily_summary.csv", index=False)
    table[FEATURES].describe().T.to_csv(folder / "feature_statistics.csv")
    train = table[table["split"] == "train"]
    train.groupby("label")[FEATURES].mean().T.to_csv(folder / "train_feature_means_by_label.csv")
    train[FEATURES].describe().T.to_csv(folder / "train_feature_statistics.csv")
    manifest_path = data_dir / "capture_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    raw_bytes = manifest.get("raw_bytes")
    processed_bytes = (data_dir / "intervals.csv").stat().st_size
    sizes = {"dataset": manifest.get("dataset", "unverified capture source"),
             "raw_pcap_bytes": raw_bytes, "processed_csv_bytes": processed_bytes,
             "packet_csv_bytes": (data_dir / "packets.csv").stat().st_size if (data_dir / "packets.csv").exists() else None,
             "processed_to_raw_ratio": processed_bytes / raw_bytes if raw_bytes else None,
             "compression_goal_met": processed_bytes <= raw_bytes / 10 if raw_bytes else None,
             "packets_represented": int(table["packet_count"].sum()),
             "intervals": len(table), "features": len(FEATURES),
             "captures": manifest.get("captures", [])}
    (folder / "dataset_summary.json").write_text(json.dumps(sizes, indent=2))
    if manifest.get("packets") is not None and manifest["packets"] != sizes["packets_represented"]:
        print("WARNING: capture manifest packet count does not match processed data; regenerate both.")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(summary["date"], summary["normal"], label="Normal")
    ax.bar(summary["date"], summary["attacks"], bottom=summary["normal"], label="Attack")
    ax.set(ylabel="5-second intervals", title="Network activity labels by capture day")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(); fig.tight_layout(); fig.savefig(folder / "class_distribution.png", dpi=160); plt.close(fig)

    corr = train[FEATURES].corr()
    corr.to_csv(folder / "train_correlations.csv")
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr.fillna(0), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=90)
    ax.set_yticks(range(len(FEATURES)), FEATURES)
    ax.set_title("Training feature correlations (constant features shown as 0)")
    fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(folder / "correlation.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(len(summary), 1, figsize=(10, 2 * len(summary)), squeeze=False)
    for ax, (day, part) in zip(axes[:, 0], table.groupby("date", sort=True)):
        elapsed = (part["window_start"] - part["window_start"].iloc[0]) / 3600
        ax.plot(elapsed, part["packet_count"], linewidth=0.7, label="Packets")
        ax.fill_between(elapsed.to_numpy(), 0, 1, where=part["label"].eq(1).to_numpy(),
                        transform=ax.get_xaxis_transform(), alpha=0.2, color="red", label="Scheduled attack")
        ax.set(title=day, ylabel="Packets / 5 s", xlabel="Hours since first interval")
    axes[0, 0].legend(loc="upper right"); fig.tight_layout(); fig.savefig(folder / "traffic_over_time.png", dpi=160); plt.close(fig)
    print(summary.to_string(index=False)); print(f"EDA saved to {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    main(args.data_dir, args.results_dir)
