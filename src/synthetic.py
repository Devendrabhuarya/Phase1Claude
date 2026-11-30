"""Synthetic CICIoT2023-like data for tests and local smoke runs (no real data needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data import SampledData

FEATURES = [
    "Header_Length", "Protocol Type", "Time_To_Live", "Rate",
    "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number",
    "ack_flag_number", "ece_flag_number", "cwr_flag_number",
    "ack_count", "syn_count", "fin_count", "rst_count",
    "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP", "UDP",
    "DHCP", "ARP", "ICMP", "IGMP", "IPv", "LLC",
    "Tot sum", "Min", "Max", "AVG", "Std", "Tot size", "IAT", "Number", "Variance",
]
CLASSES = ["Benign", "DDoS", "DoS", "Recon", "Spoofing", "Mirai", "Web", "BruteForce"]
COUNTS = {"Benign": 20000, "DDoS": 5000, "DoS": 5000, "Recon": 5000,
          "Spoofing": 5000, "Mirai": 5000, "Web": 2500, "BruteForce": 1500}
#: raw label -> class (mixed spellings on purpose)
RAW_LABELS = {"BenignTraffic": "Benign", "DDoS-ICMP_Flood": "DDoS", "DDOS_SYN_FLOOD": "DDoS",
              "DoS-UDP_Flood": "DoS", "Mirai-greeth_flood": "Mirai", "Recon-PortScan": "Recon",
              "VulnerabilityScan": "Recon", "DNS_Spoofing": "Spoofing", "MITM-ArpSpoofing": "Spoofing",
              "DictionaryBruteForce": "BruteForce", "SqlInjection": "Web", "XSS": "Web"}


def class_features(k: int, n: int, rng, separation: float = 0.6) -> np.ndarray:
    X = rng.normal(loc=separation * k, scale=1.0, size=(n, len(FEATURES)))
    X[:, k] += 2.5 * separation
    return X


def synthetic_sample(seed: int = 0, counts=None) -> SampledData:
    rng = np.random.default_rng(seed)
    counts = counts or COUNTS
    X = [class_features(CLASSES.index(c), n, rng) for c, n in counts.items()]
    y = [np.full(n, CLASSES.index(c), dtype=np.int64) for c, n in counts.items()]
    return SampledData(np.concatenate(X).astype(np.float32), np.concatenate(y), list(FEATURES),
                       list(CLASSES))


def write_synthetic_csvs(out_dir: Path, n_files: int = 2, rows: int = 150, seed: int = 0) -> list:
    """Small Merged0k.csv files with inf/NaN values, duplicates and an empty label."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n_files):
        rng = np.random.default_rng(seed + i)
        parts = []
        for raw, cls in RAW_LABELS.items():
            df = pd.DataFrame(class_features(CLASSES.index(cls), rows, rng), columns=FEATURES)
            df["Label"] = raw
            parts.append(df)
        df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed + i)
        df.iloc[0, 3], df.iloc[1, 4] = np.inf, np.nan
        df = pd.concat([df, df.iloc[:5]], ignore_index=True)          # 5 exact duplicates
        df.loc[len(df)] = [0.0] * len(FEATURES) + [None]              # row with empty label
        p = out_dir / f"Merged{i + 1:02d}.csv"
        df.to_csv(p, index=False)
        paths.append(p)
    return paths
