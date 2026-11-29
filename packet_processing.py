"""Step 1: read the five original PCAPs and write a packet-level CSV."""
import argparse
import csv
import json
from config import CAPTURE_NAMES, DATA, PCAP, PACKET_COLUMNS


def extract_packet(packet):
    """Keep only the packet fields needed for the 16 statistics."""
    from scapy.layers.inet import IP, TCP, UDP
    from scapy.layers.inet6 import IPv6

    row = dict.fromkeys(PACKET_COLUMNS)
    row["timestamp"] = str(packet.time)
    row["wire_len"] = packet.wirelen or len(packet.original)
    if IP in packet:
        ip = packet[IP]
        row.update(src_ip=ip.src, dst_ip=ip.dst, protocol=ip.proto)
    elif IPv6 in packet:
        ip = packet[IPv6]
        row.update(src_ip=ip.src, dst_ip=ip.dst, protocol=ip.nh)
    if TCP in packet:
        tcp = packet[TCP]
        row.update(protocol=6, src_port=tcp.sport, dst_port=tcp.dport,
                   tcp_flags=int(tcp.flags))
    elif UDP in packet:
        udp = packet[UDP]
        row.update(protocol=17, src_port=udp.sport, dst_port=udp.dport)
    return row


def main(pcap_dir=PCAP, data_dir=DATA):
    # Match names case-insensitively, but fail before creating output if missing.
    pcap_dir, data_dir = pcap_dir.resolve(), data_dir.resolve()
    files = {p.name.lower(): p for p in pcap_dir.glob("*") if p.is_file()}
    missing = [name for name in CAPTURE_NAMES if name.lower() not in files]
    if missing:
        raise FileNotFoundError(f"Put these PCAPs in {pcap_dir}: {', '.join(missing)}")
    from scapy.utils import PcapReader

    data_dir.mkdir(parents=True, exist_ok=True)
    output = data_dir / "packets.csv"
    partial = output.with_suffix(".csv.partial")
    captures = []
    with partial.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PACKET_COLUMNS)
        writer.writeheader()
        for name in CAPTURE_NAMES:
            path = files[name.lower()]
            count = 0
            print(f"Reading {path.name}", flush=True)
            with PcapReader(str(path)) as reader:
                for packet in reader:
                    writer.writerow(extract_packet(packet))
                    count += 1
                    if count % 500_000 == 0:
                        print(f"  {count:,} packets", flush=True)
            if not count:
                raise ValueError(f"Empty capture: {path}")
            captures.append({"file": path.name, "bytes": path.stat().st_size,
                             "packets": count})
            print(f"  Finished: {count:,} packets", flush=True)
    partial.replace(output)
    manifest = {"dataset": "CICIDS2017", "captures": captures,
                "raw_bytes": sum(c["bytes"] for c in captures),
                "packets": sum(c["packets"] for c in captures),
                "packet_csv_bytes": output.stat().st_size}
    (data_dir / "capture_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Saved {manifest['packets']:,} packets to {output}")


if __name__ == "__main__":
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pcap-dir", type=Path, default=PCAP)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    args = parser.parse_args()
    main(args.pcap_dir, args.data_dir)
