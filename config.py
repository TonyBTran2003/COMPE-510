"""Shared paths and feature definitions. All times are UTC Unix seconds."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
PCAP = ROOT / "pcap"
SCHEDULE = ROOT / "attack_schedule.csv"
WINDOW_SECONDS = 5
SEED = 510
CAPTURE_NAMES = [
    "Monday-WorkingHours.pcap", "Tuesday-WorkingHours.pcap",
    "Wednesday-workingHours.pcap", "Thursday-WorkingHours.pcap",
    "Friday-WorkingHours.pcap",
]
FEATURES = [
    "packet_count", "total_bytes", "mean_packet_size", "std_packet_size",
    "min_packet_size", "max_packet_size", "tcp_count", "udp_count",
    "other_count", "unique_src_ips", "unique_dst_ips", "unique_src_ports",
    "unique_dst_ports", "syn_count", "ack_count", "rst_count",
]
PACKET_COLUMNS = ["timestamp", "wire_len", "src_ip", "dst_ip", "protocol",
                  "src_port", "dst_port", "tcp_flags"]
MODEL_NAMES = {
    "logistic": "Logistic Regression (from scratch)",
    "forest": "Random Forest (from scratch)",
    "ada": "AdaBoost (scikit-learn)",
    "xgb": "XGBoost (library)",
    "knn": "K-Nearest Neighbors (scikit-learn)",
}
