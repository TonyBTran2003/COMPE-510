"""Run the project from extraction through evaluation. App is started separately."""
import argparse
from config import DATA, RESULTS, SCHEDULE, PCAP


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--skip-packets", action="store_true", help="Reuse data/packets.csv")
    group.add_argument("--reuse-processed", action="store_true", help="Reuse data/intervals.csv")
    args = parser.parse_args()
    from packet_processing import main as extract
    from preprocessing import main as preprocess
    from explore import main as explore
    from train import main as train
    from evaluate import main as evaluate
    data_dir, results_dir, schedule = DATA, RESULTS, SCHEDULE
    if not args.skip_packets and not args.reuse_processed:
        extract(PCAP, data_dir)
    if not args.reuse_processed:
        preprocess(data_dir, schedule)
    explore(data_dir, results_dir)
    train("all", data_dir, results_dir)
    evaluate(data_dir, results_dir)
    print("\nFinished. Launch the app: streamlit run app.py")


if __name__ == "__main__":
    main()
