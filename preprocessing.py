"""Step 2: build five-second statistical summaries and chronological splits."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from config import DATA, FEATURES, PACKET_COLUMNS, SCHEDULE, WINDOW_SECONDS


def summarize_window(packets):
    """Each number describes traffic inside one five-second interval."""
    if packets.empty:
        return dict.fromkeys(FEATURES, 0.0)
    size = packets["wire_len"].to_numpy(dtype=float)
    tcp = packets["protocol"].eq(6)
    udp = packets["protocol"].eq(17)
    flags = packets.loc[tcp, "tcp_flags"].fillna(0).to_numpy(dtype=int)
    return {
        "packet_count": len(packets), "total_bytes": size.sum(),
        "mean_packet_size": size.mean(), "std_packet_size": size.std(),
        "min_packet_size": size.min(), "max_packet_size": size.max(),
        "tcp_count": tcp.sum(), "udp_count": udp.sum(),
        "other_count": len(packets) - tcp.sum() - udp.sum(),
        "unique_src_ips": packets["src_ip"].nunique(),
        "unique_dst_ips": packets["dst_ip"].nunique(),
        "unique_src_ports": packets["src_port"].nunique(),
        "unique_dst_ports": packets["dst_port"].nunique(),
        "syn_count": np.count_nonzero(flags & 2),
        "ack_count": np.count_nonzero(flags & 16),
        "rst_count": np.count_nonzero(flags & 4),
    }


def read_windows(path, chunksize=100_000):
    """Stream the large CSV, keeping the unfinished last window across chunks.

    A capture must be ordered by five-second window. Packets inside a window
    need not be sorted. Fail explicitly rather than silently misgroup packets.
    """
    pending = None
    previous = None
    with pd.read_csv(path, usecols=PACKET_COLUMNS, chunksize=chunksize,
                     dtype={"src_ip": "string", "dst_ip": "string"}) as reader:
        for block in reader:
            if block.empty:
                continue
            timestamps = block["timestamp"].to_numpy(dtype=float)
            if not np.isfinite(timestamps).all():
                raise ValueError("Packet timestamps must be finite Unix seconds.")
            starts = (np.floor(timestamps / WINDOW_SECONDS) * WINDOW_SECONDS).astype("int64")
            if (np.diff(starts) < 0).any() or (previous is not None and starts[0] < previous):
                raise ValueError("Packets are out of chronological window order; sort the packet CSV by timestamp first.")
            previous = starts[-1]
            block["window_start"] = starts
            if pending is not None:
                block = pd.concat([pending, block], ignore_index=True)
            last = block["window_start"].iloc[-1]
            complete = block[block["window_start"] != last]
            for start, packets in complete.groupby("window_start", sort=False):
                yield int(start), packets
            pending = block[block["window_start"] == last].copy()
    if pending is not None:
        yield int(pending["window_start"].iloc[0]), pending


def label_attacks(starts, schedule):
    """An interval is labeled 1 if it overlaps a scheduled attack."""
    labels = np.zeros(len(starts), dtype=int)
    for start, end in schedule[["start", "end"]].itertuples(index=False, name=None):
        if not np.isfinite([start, end]).all() or end <= start:
            raise ValueError("Invalid attack schedule interval")
        labels |= ((starts < end) & (starts + WINDOW_SECONDS > start)).astype(int)
    return labels


def build_intervals(packet_path, schedule_path, chunksize=100_000):
    rows = []
    for start, packets in read_windows(packet_path, chunksize):
        rows.append({"window_start": start, **summarize_window(packets)})
        if len(rows) % 1000 == 0:
            print(f"Summarized {len(rows):,} nonempty windows", flush=True)
    if not rows:
        raise ValueError("No packets found")
    table = pd.DataFrame(rows).set_index("window_start")
    # Fill gaps inside each capture day, but never overnight gaps.
    days = table.index.to_numpy() // 86400
    full_grid = []
    for day in np.unique(days):
        observed = table.index[days == day]
        full_grid.extend(range(int(observed.min()), int(observed.max()) + WINDOW_SECONDS, WINDOW_SECONDS))
    table = table.reindex(full_grid, fill_value=0).rename_axis("window_start").reset_index()
    starts = table["window_start"].to_numpy()
    table["date"] = pd.to_datetime(starts, unit="s", utc=True).strftime("%Y-%m-%d")
    schedule = pd.read_csv(schedule_path)
    table["label"] = label_attacks(starts, schedule)
    # Explicit days avoid accidentally training on a different subset.
    split_map = {"2017-07-03": "train", "2017-07-04": "train", "2017-07-05": "train",
                 "2017-07-06": "validation", "2017-07-07": "test"}
    if set(table["date"]) != set(split_map):
        raise ValueError(f"Expected all five UTC dates July 3–7, 2017; found {sorted(table['date'].unique())}")
    table["split"] = table["date"].map(split_map)
    for split, part in table.groupby("split"):
        if part["label"].nunique() != 2:
            raise ValueError(f"{split} must contain both classes; check capture times and attack schedule.")
    if not np.isfinite(table[FEATURES].to_numpy(dtype=float)).all() or (table[FEATURES] < 0).any().any():
        raise ValueError("Invalid feature values in processed dataset")
    return table[["window_start", "date", "split", "label", *FEATURES]]


def main(data_dir=DATA, schedule_path=SCHEDULE):
    data_dir.mkdir(parents=True, exist_ok=True)
    table = build_intervals(data_dir / "packets.csv", schedule_path)
    output = data_dir / "intervals.csv"
    table.to_csv(output, index=False)
    print(table.groupby("split")["label"].agg(["size", "sum"]))
    print(f"Saved {len(table):,} intervals with {len(FEATURES)} features: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--schedule", type=Path, default=SCHEDULE)
    args = parser.parse_args()
    main(args.data_dir, args.schedule)
