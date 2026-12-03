"""Run the project from extraction through evaluation. App is started separately."""
import argparse
from config import DATA, RESULTS, SCHEDULE, PCAP
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--skip-packets", action="store_true", help="Reuse data/packets.csv")
    group.add_argument("--reuse-processed", action="store_true", help="Reuse data/intervals.csv")
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--threshold-policy", choices=["f1", "f0.5", "accuracy"], default="f0.5")
    parser.add_argument("--min-recall", type=float, default=.5)
    parser.add_argument("--search", choices=["original", "expanded"], default="expanded")
    args = parser.parse_args()
    from preprocessing import main as preprocess
    from explore import main as explore
    from train import main as train
    from evaluate import main as evaluate
    data_dir, results_dir, schedule = DATA, args.results_dir, SCHEDULE
    if not args.skip_packets and not args.reuse_processed:
        from packet_processing import main as extract
        extract(PCAP, data_dir)
    if not args.reuse_processed:
        preprocess(data_dir, schedule)
    explore(data_dir, results_dir)
    train("all", data_dir, results_dir, args.threshold_policy, args.min_recall, args.search)
    evaluate(data_dir, results_dir)
    print(f"\nFinished. Launch the app: streamlit run app.py -- --results-dir \"{results_dir}\"")


if __name__ == "__main__":
    main()
