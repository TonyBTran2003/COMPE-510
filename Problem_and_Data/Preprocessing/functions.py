import numpy as np
import pandas as pd


def baseFeatureNames():
    # |B| = 8 + 7 + 7 + 8 + 21 = 51.
    protocols = ["total", "tcp", "udp", "other_protocol"]
    totals = [p + "_" + measure for p in protocols for measure in ["packets", "bytes"]]
    cardinalities = [
        "source_cardinality", "destination_cardinality", "source_destination_cardinality",
        "source_port_cardinality", "destination_port_cardinality",
        "source_destination_port_pair_cardinality", "unique_flow_cardinality",
    ]
    sizes = ["packet_length_" + s for s in ["min", "max", "mean", "median", "std", "p95", "p99"]]
    rates = [name + "_per_second" for name in totals]
    patterns = ["fin", "syn", "rst", "psh", "ack", "urg", "ece", "cwr", "syn_without_ack", "syn_ack"]
    flags = ["tcp_" + p + suffix for suffix in ["_count", "_proportion"] for p in patterns]
    return totals + cardinalities + sizes + rates + flags + ["tcp_syn_ack_to_syn_ratio"]


def countDistinct(packets, columns):
    # c_J = |{pi_J(p): p has complete fields J}|.
    records = packets[columns].dropna().to_records(index=False)
    return len(np.unique(records))


def baseFeatures(packets, window_seconds):
    # phi(P) = [totals, cardinalities, size statistics, rates, TCP features].
    if packets.empty:
        return np.zeros(len(baseFeatureNames()))

    length = packets["wire_len"].to_numpy()
    protocol = packets["protocol"].to_numpy()

    # Q identifies TCP, UDP, and other packets.
    tcp = protocol == 6
    udp = protocol == 17
    Q = np.column_stack((tcp, udp, ~(tcp | udp)))
    counts = np.concatenate(([len(packets)], Q.sum(axis=0)))
    byte_totals = np.concatenate(([length.sum()], length @ Q))
    totals = np.column_stack((counts, byte_totals)).ravel()

    groups = [["src_ip"], ["dst_ip"], ["src_ip", "dst_ip"],
              ["src_port"], ["dst_port"], ["src_ip", "dst_ip", "src_port", "dst_port"]]
    cardinalities = [countDistinct(packets, group) for group in groups]
    flow_fields = ["ip_version", "src_ip", "dst_ip", "protocol", "src_port", "dst_port"]
    cardinalities.append(countDistinct(packets.loc[tcp | udp], flow_fields))

    # Population standard deviation and linear quantiles.
    sizes = [length.min(), length.max(), length.mean(), np.median(length), length.std()]
    quantiles = np.quantile(length, [0.95, 0.99])
    sizes = np.concatenate((sizes, quantiles))
    rates = totals / window_seconds

    return np.concatenate((totals, cardinalities, sizes, rates, tcpFeatures(packets)))


def buildFeatureMatrix(filename, window_seconds=5, batch_size=100000, report=False):
    starts, rows = [], []
    for t, packets in readWindows(filename, window_seconds, batch_size):
        starts.append(t)
        rows.append(baseFeatures(packets, window_seconds))
        if report and len(rows) % 1000 == 0:
            print(f"Computed {len(rows):,} nonempty segments")

    starts = np.array(starts)
    days = np.floor(starts / 86400)

    # Complete the time grid within each UTC capture day.
    grids = []
    for day in np.unique(days):
        observed = starts[days == day]
        grids.append(np.arange(observed[0], observed[-1] + window_seconds, window_seconds))
    t = np.concatenate(grids)
    X = np.zeros((len(t), len(baseFeatureNames())))
    X[np.searchsorted(t, starts)] = np.vstack(rows)

    return X, t


def labelAttacks(t, window_seconds, schedule_file):
    # y_i = 1 when [t_i, t_i + Delta) overlaps a scheduled attack.
    intervals = pd.read_csv(schedule_file)[["start", "end"]].to_numpy()
    start = intervals[:, 0]
    end = intervals[:, 1]
    overlap = (t[:, None] < end) & (t[:, None] + window_seconds > start)
    return np.any(overlap, axis=1).astype(int)


def readWindows(filename, window_seconds=5, batch_size=100000):
    # Retain the final segment until its remaining packets arrive.
    columns = ["timestamp", "wire_len", "ip_version", "src_ip", "dst_ip",
               "protocol", "src_port", "dst_port", "tcp_flags"]
    pending = pd.DataFrame()
    last_window = -np.inf

    for block in pd.read_csv(filename, usecols=columns, chunksize=batch_size):
        if block.empty:
            continue
        # t_i = Delta * floor(timestamp_i / Delta).
        starts = window_seconds * np.floor(block["timestamp"].to_numpy() / window_seconds)

        packets = pd.concat([pending, block], ignore_index=True) if not pending.empty else block
        starts = window_seconds * np.floor(packets["timestamp"].to_numpy() / window_seconds)
        windows, first = np.unique(starts, return_index=True)

        for t, a, b in zip(windows[:-1], first[:-1], first[1:]):
            yield t, packets.iloc[a:b]

        last_window = windows[-1]
        pending = packets.iloc[first[-1]:].copy()

    if not pending.empty:
        yield last_window, pending


def splitData(X, y, t):
    order = np.argsort(t, kind="stable")
    X, y, t = X[order], y[order], t[order]
    day = np.floor(t / 86400)
    days = np.unique(day)

    train = day < days[-2]
    val = day == days[-2]
    test = day == days[-1]

    return X[train], y[train], X[val], y[val], X[test], y[test]


def tcpFeatures(packets):
    tcp = packets.loc[packets["protocol"] == 6]
    # Missing TCP flags use zero.
    flags = np.nan_to_num(tcp["tcp_flags"].to_numpy()).astype(int)
    masks = 2 ** np.arange(8)  # FIN, SYN, RST, PSH, ACK, URG, ECE, CWR.

    # M[i,j] = 1 when packet i matches TCP pattern j.
    M = (flags[:, None] & masks) != 0
    syn = M[:, 1]
    ack = M[:, 4]
    M = np.column_stack((M, syn & ~ack, syn & ack))
    counts = M.sum(axis=0)
    proportions = counts / max(len(tcp), 1)
    ratio = counts[9] / counts[8] if counts[8] > 0 else 0

    return np.concatenate((counts, proportions, [ratio]))
