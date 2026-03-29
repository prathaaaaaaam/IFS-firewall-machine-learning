"""
generate_synthetic.py
─────────────────────────────────────────────────────────────────────────────
Synthetic network traffic dataset generator modelled on the NSL‑KDD feature
schema (41 features + label).  Produces realistic statistical distributions
for normal traffic and four canonical attack families:

  • DoS   – Denial‑of‑Service   (e.g. neptune, smurf, teardrop)
  • Probe – Network scanning     (e.g. ipsweep, portsweep, nmap)
  • R2L   – Remote‑to‑Local      (e.g. guess_passwd, ftp_write)
  • U2R   – User‑to‑Root         (e.g. buffer_overflow, rootkit)

Usage
─────
    python data/generate_synthetic.py [--samples N] [--seed S]
"""

import argparse
import os
import numpy as np
import pandas as pd

# ── Feature definitions ────────────────────────────────────────────────────

PROTOCOLS  = ["tcp", "udp", "icmp"]
SERVICES   = ["http", "ftp", "smtp", "ssh", "dns", "ftp_data",
               "imap4", "pop3", "telnet", "private", "other"]
FLAGS      = ["SF", "S0", "REJ", "RSTO", "SH", "RSTR", "S1", "S2", "S3", "OTH"]

CONTINUOUS_FEATURES = [
    "duration", "src_bytes", "dst_bytes", "land", "wrong_fragment",
    "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]

ALL_FEATURES = ["duration", "protocol_type", "service", "flag",
                "src_bytes", "dst_bytes", "land", "wrong_fragment",
                "urgent", "hot", "num_failed_logins", "logged_in",
                "num_compromised", "root_shell", "su_attempted", "num_root",
                "num_file_creations", "num_shells", "num_access_files",
                "num_outbound_cmds", "is_host_login", "is_guest_login",
                "count", "srv_count", "serror_rate", "srv_serror_rate",
                "rerror_rate", "srv_rerror_rate", "same_srv_rate",
                "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
                "dst_host_srv_count", "dst_host_same_srv_rate",
                "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
                "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
                "dst_host_srv_serror_rate", "dst_host_rerror_rate",
                "dst_host_srv_rerror_rate", "label", "attack_type"]

# ── Per-class statistical profiles ────────────────────────────────────────

PROFILES = {
    "normal": dict(
        protocol=("tcp", 0.70), service=("http", 0.50), flag=("SF", 0.90),
        duration_mu=10,   duration_sig=20,
        src_bytes_mu=5000,  src_bytes_sig=8000,
        dst_bytes_mu=3000,  dst_bytes_sig=6000,
        serror_rate_mu=0.01, rerror_rate_mu=0.01,
        same_srv_rate_mu=0.90, logged_in=0.85,
    ),
    "DoS": dict(
        protocol=("tcp", 0.85), service=("http", 0.40), flag=("S0", 0.70),
        duration_mu=0,    duration_sig=1,
        src_bytes_mu=100,   src_bytes_sig=200,
        dst_bytes_mu=0,     dst_bytes_sig=5,
        serror_rate_mu=0.90, rerror_rate_mu=0.05,
        same_srv_rate_mu=0.99, logged_in=0.0,
    ),
    "Probe": dict(
        protocol=("icmp", 0.60), service=("other", 0.60), flag=("SF", 0.60),
        duration_mu=1,    duration_sig=2,
        src_bytes_mu=28,    src_bytes_sig=50,
        dst_bytes_mu=0,     dst_bytes_sig=10,
        serror_rate_mu=0.10, rerror_rate_mu=0.30,
        same_srv_rate_mu=0.10, logged_in=0.0,
    ),
    "R2L": dict(
        protocol=("tcp", 0.95), service=("ftp", 0.40), flag=("SF", 0.80),
        duration_mu=50,   duration_sig=100,
        src_bytes_mu=1200,  src_bytes_sig=2000,
        dst_bytes_mu=800,   dst_bytes_sig=1500,
        serror_rate_mu=0.02, rerror_rate_mu=0.15,
        same_srv_rate_mu=0.60, logged_in=0.5,
    ),
    "U2R": dict(
        protocol=("tcp", 0.99), service=("telnet", 0.60), flag=("SF", 0.85),
        duration_mu=100,  duration_sig=80,
        src_bytes_mu=2000,  src_bytes_sig=3000,
        dst_bytes_mu=1000,  dst_bytes_sig=2000,
        serror_rate_mu=0.01, rerror_rate_mu=0.01,
        same_srv_rate_mu=0.50, logged_in=0.90,
    ),
}

ATTACK_SUBTYPES = {
    "DoS":   ["neptune", "smurf", "teardrop", "pod", "back"],
    "Probe": ["ipsweep", "portsweep", "nmap", "satan"],
    "R2L":   ["guess_passwd", "ftp_write", "multihop", "imap", "warezmaster"],
    "U2R":   ["buffer_overflow", "rootkit", "loadmodule", "perl"],
}


def _clip(arr, lo=0, hi=None):
    arr = np.maximum(arr, lo)
    if hi is not None:
        arr = np.minimum(arr, hi)
    return arr


def _generate_class(n: int, cls: str, rng: np.random.Generator) -> pd.DataFrame:
    p = PROFILES[cls]

    # Categorical columns
    proto  = rng.choice(PROTOCOLS,  n, p=[0.70, 0.20, 0.10] if cls == "normal"
                                       else [0.70, 0.10, 0.20])
    srv    = rng.choice(SERVICES,   n)
    flag   = rng.choice(FLAGS,      n, p=[0.75, 0.10, 0.05, 0.03, 0.02,
                                          0.02, 0.01, 0.01, 0.005, 0.005]
                                       if cls == "normal"
                                       else [0.30, 0.40, 0.10, 0.05, 0.05,
                                             0.03, 0.02, 0.02, 0.02, 0.01])

    duration      = _clip(rng.normal(p["duration_mu"],  p["duration_sig"],  n)).astype(int)
    src_bytes     = _clip(rng.normal(p["src_bytes_mu"], p["src_bytes_sig"], n)).astype(int)
    dst_bytes     = _clip(rng.normal(p["dst_bytes_mu"], p["dst_bytes_sig"], n)).astype(int)

    land          = rng.binomial(1, 0.001, n)
    wrong_fragment= rng.poisson(0.05 if cls == "normal" else 0.5, n)
    urgent        = rng.poisson(0.001, n)
    hot           = rng.poisson(1 if cls in ("normal","R2L","U2R") else 0.1, n)
    num_failed    = rng.poisson(0.01 if cls == "normal" else 0.5, n)
    logged_in     = rng.binomial(1, p["logged_in"], n)
    num_comp      = rng.poisson(0.5 if cls == "U2R" else 0.05, n)
    root_shell    = rng.binomial(1, 0.10 if cls == "U2R" else 0.001, n)
    su_attempted  = rng.binomial(1, 0.05 if cls == "U2R" else 0.001, n)
    num_root      = rng.poisson(0.5 if cls == "U2R" else 0.01, n)
    num_file_cr   = rng.poisson(0.3 if cls == "U2R" else 0.02, n)
    num_shells    = rng.poisson(0.3 if cls == "U2R" else 0.01, n)
    num_acc_files = rng.poisson(0.2 if cls == "R2L" else 0.01, n)
    num_out_cmds  = rng.poisson(0.0, n)
    is_host_login = rng.binomial(1, 0.001, n)
    is_guest_login= rng.binomial(1, 0.01 if cls == "R2L" else 0.001, n)

    count         = _clip(rng.normal(200 if cls == "DoS" else 50, 80, n), 1, 511).astype(int)
    srv_count     = _clip(rng.normal(200 if cls == "DoS" else 30, 70, n), 1, 511).astype(int)

    serror_rate        = _clip(rng.normal(p["serror_rate_mu"],  0.10, n), 0, 1)
    srv_serror_rate    = _clip(rng.normal(p["serror_rate_mu"],  0.10, n), 0, 1)
    rerror_rate        = _clip(rng.normal(p["rerror_rate_mu"],  0.10, n), 0, 1)
    srv_rerror_rate    = _clip(rng.normal(p["rerror_rate_mu"],  0.10, n), 0, 1)
    same_srv_rate      = _clip(rng.normal(p["same_srv_rate_mu"], 0.15, n), 0, 1)
    diff_srv_rate      = _clip(1 - same_srv_rate + rng.normal(0, 0.05, n), 0, 1)
    srv_diff_host_rate = _clip(rng.normal(0.10 if cls == "Probe" else 0.02, 0.05, n), 0, 1)

    dst_host_count         = _clip(rng.normal(200, 80, n), 1, 255).astype(int)
    dst_host_srv_count     = _clip(rng.normal(150, 80, n), 1, 255).astype(int)
    dst_host_same_srv_rate = _clip(rng.normal(p["same_srv_rate_mu"], 0.15, n), 0, 1)
    dst_host_diff_srv_rate = _clip(rng.normal(0.05, 0.05, n), 0, 1)
    dst_host_same_src_rate = _clip(rng.normal(0.05 if cls == "Probe" else 0.5, 0.2, n), 0, 1)
    dst_host_srv_diff_rate = _clip(rng.normal(0.05, 0.05, n), 0, 1)
    dst_host_ser           = _clip(rng.normal(p["serror_rate_mu"], 0.10, n), 0, 1)
    dst_host_srv_ser       = _clip(rng.normal(p["serror_rate_mu"], 0.10, n), 0, 1)
    dst_host_rer           = _clip(rng.normal(p["rerror_rate_mu"], 0.10, n), 0, 1)
    dst_host_srv_rer       = _clip(rng.normal(p["rerror_rate_mu"], 0.10, n), 0, 1)

    # Labels
    if cls == "normal":
        attack_types = np.full(n, "normal", dtype=object)
        labels       = np.zeros(n, dtype=int)
    else:
        subtypes     = ATTACK_SUBTYPES[cls]
        attack_types = rng.choice(subtypes, n)
        labels       = np.ones(n, dtype=int)

    df = pd.DataFrame({
        "duration":                    duration,
        "protocol_type":               proto,
        "service":                     srv,
        "flag":                        flag,
        "src_bytes":                   src_bytes,
        "dst_bytes":                   dst_bytes,
        "land":                        land,
        "wrong_fragment":              wrong_fragment,
        "urgent":                      urgent,
        "hot":                         hot,
        "num_failed_logins":           num_failed,
        "logged_in":                   logged_in,
        "num_compromised":             num_comp,
        "root_shell":                  root_shell,
        "su_attempted":                su_attempted,
        "num_root":                    num_root,
        "num_file_creations":          num_file_cr,
        "num_shells":                  num_shells,
        "num_access_files":            num_acc_files,
        "num_outbound_cmds":           num_out_cmds,
        "is_host_login":               is_host_login,
        "is_guest_login":              is_guest_login,
        "count":                       count,
        "srv_count":                   srv_count,
        "serror_rate":                 serror_rate,
        "srv_serror_rate":             srv_serror_rate,
        "rerror_rate":                 rerror_rate,
        "srv_rerror_rate":             srv_rerror_rate,
        "same_srv_rate":               same_srv_rate,
        "diff_srv_rate":               diff_srv_rate,
        "srv_diff_host_rate":          srv_diff_host_rate,
        "dst_host_count":              dst_host_count,
        "dst_host_srv_count":          dst_host_srv_count,
        "dst_host_same_srv_rate":      dst_host_same_srv_rate,
        "dst_host_diff_srv_rate":      dst_host_diff_srv_rate,
        "dst_host_same_src_port_rate": dst_host_same_src_rate,
        "dst_host_srv_diff_host_rate": dst_host_srv_diff_rate,
        "dst_host_serror_rate":        dst_host_ser,
        "dst_host_srv_serror_rate":    dst_host_srv_ser,
        "dst_host_rerror_rate":        dst_host_rer,
        "dst_host_srv_rerror_rate":    dst_host_srv_rer,
        "label":                       labels,
        "attack_type":                 attack_types,
    })
    return df


def generate(n_samples: int = 50_000, seed: int = 42,
             out_dir: str = "data/processed") -> pd.DataFrame:
    """
    Generate `n_samples` rows with a realistic class distribution:
      60% normal, 20% DoS, 10% Probe, 6% R2L, 4% U2R
    """
    rng = np.random.default_rng(seed)

    splits = {
        "normal": int(n_samples * 0.60),
        "DoS":    int(n_samples * 0.20),
        "Probe":  int(n_samples * 0.10),
        "R2L":    int(n_samples * 0.06),
        "U2R":    n_samples - int(n_samples * 0.96),
    }

    frames = [_generate_class(n, cls, rng) for cls, n in splits.items()]
    df = pd.concat(frames, ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "network_traffic.csv")
    df.to_csv(path, index=False)
    print(f"[generate_synthetic] Saved {len(df):,} rows → {path}")
    print(f"  Class distribution:\n{df['attack_type'].value_counts().to_string()}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=50_000)
    parser.add_argument("--seed",    type=int, default=42)
    args = parser.parse_args()
    generate(args.samples, args.seed)
