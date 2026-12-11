"""Derive model features from the original 16 input columns; no labels used."""
import numpy as np
import pandas as pd
from config import FEATURES, WINDOW_SECONDS
from data_utils import feature_matrix

RATIO_NAMES = ['tcp_ratio', 'udp_ratio', 'syn_ratio', 'rst_ratio', 'ack_ratio',
               'src_port_diversity', 'dst_port_diversity', 'size_variability']
HISTORY_WINDOWS = (6, 12, 60)  # preceding 30, 60, 300 seconds
MODES = ('raw', 'ratios', 'log_ratios', 'temporal', 'log_temporal')


def safe_ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)


def feature_names(mode):
    if mode not in MODES:
        raise ValueError(f'Unsupported feature mode {mode!r}. Retrain and evaluate with the current feature modes.')
    names = list(FEATURES)
    if mode != 'raw':
        names += RATIO_NAMES
    if 'temporal' in mode:
        names += [f'{f}_past_{n * WINDOW_SECONDS}s_mean' for n in HISTORY_WINDOWS for f in FEATURES]
    return [f'log1p_{f}' for f in names] if mode.startswith('log_') else names


def has_history_input(table):
    return 'window_start' in table.columns


def build_features(table, mode='raw'):
    """Rows stay in input order. History uses previous contiguous rows only.

    Reset at capture-day/split boundaries or gaps. Missing history is zero;
    no lookahead or target labels are used. Timestamp is never a predictor.
    """
    feature_names(mode)
    X = feature_matrix(table)
    if mode == 'raw':
        return X
    c = dict(zip(FEATURES, X.T))
    ratios = np.column_stack([safe_ratio(c['tcp_count'], c['packet_count']),
                              safe_ratio(c['udp_count'], c['packet_count']),
                              safe_ratio(c['syn_count'], c['tcp_count']),
                              safe_ratio(c['rst_count'], c['tcp_count']),
                              safe_ratio(c['ack_count'], c['tcp_count']),
                              safe_ratio(c['unique_src_ports'], c['packet_count']),
                              safe_ratio(c['unique_dst_ports'], c['packet_count']),
                              safe_ratio(c['std_packet_size'], c['mean_packet_size'])])
    blocks = [X, ratios]
    if 'temporal' in mode:
        if not has_history_input(table):
            raise ValueError('Temporal features require chronological Unix-second window_start values.')
        t = pd.to_numeric(table['window_start'], errors='raise').to_numpy(dtype=float)
        if not np.isfinite(t).all() or np.any(np.diff(t) <= 0) or np.any(t % WINDOW_SECONDS != 0):
            raise ValueError('window_start must be unique, increasing Unix seconds aligned to five seconds.')
        day = np.floor(t / 86400)
        boundary = np.r_[True, (np.diff(t) != WINDOW_SECONDS) | (day[1:] != day[:-1])]
        for col in ('date', 'split'):
            if col in table:
                a = table[col].to_numpy()
                boundary[1:] |= a[1:] != a[:-1]
        groups = np.cumsum(boundary)
        frame = pd.DataFrame(X)
        for n in HISTORY_WINDOWS:
            # Shift before rolling: current interval is not part of its past.
            past = frame.groupby(groups, sort=False).transform(
                lambda v: v.shift(1).rolling(n, min_periods=1).mean()).fillna(0)
            blocks.append(past.to_numpy())
    result = np.column_stack(blocks)
    return np.log1p(result) if mode.startswith('log_') else result
