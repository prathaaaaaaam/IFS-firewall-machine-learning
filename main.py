"""
main.py
-----------------------------------------------------------------------------
Entry point for the Intelligent Firewall System.

Modes
-----
  simulate   - Run the trained firewall over a test dataset and print stats
  inspect    - Classify a single manually-constructed traffic record
  demo       - Generate demo data, train (if needed), and run simulation

Usage
-----
    python main.py simulate --dataset data/processed/network_traffic.csv
    python main.py demo
    python main.py inspect --protocol tcp --service http --src_bytes 5000
"""

import sys
import os
import argparse
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from src.preprocessing import Preprocessor, load_dataset, split_dataset
from src.models        import (
    LogisticRegressionModel, RandomForestModel, SVMModel, ModelEnsemble
)
from src.firewall      import FirewallEngine

MODEL_DIR = "outputs/models"


# -- Helpers ---------------------------------------------------------------

def _load_best_model(model_dir: str):
    """Load Random Forest if available, else Logistic Regression."""
    rf_path = os.path.join(model_dir, "RandomForest.pkl")
    lr_path = os.path.join(model_dir, "LogisticRegression.pkl")

    if os.path.isfile(rf_path):
        mdl = RandomForestModel()
        mdl.load(model_dir)
        return mdl
    elif os.path.isfile(lr_path):
        mdl = LogisticRegressionModel()
        mdl.load(model_dir)
        return mdl
    else:
        raise FileNotFoundError(
            "No trained model found. Run `python train.py` first.")


def _build_single_record(**kwargs) -> pd.DataFrame:
    """
    Build a minimal traffic record for single-packet inspection.
    Unspecified features default to 0 / 'unknown'.
    """
    defaults = {
        "duration": 0, "protocol_type": "tcp", "service": "http",
        "flag": "SF", "src_bytes": 0, "dst_bytes": 0, "land": 0,
        "wrong_fragment": 0, "urgent": 0, "hot": 0,
        "num_failed_logins": 0, "logged_in": 0, "num_compromised": 0,
        "root_shell": 0, "su_attempted": 0, "num_root": 0,
        "num_file_creations": 0, "num_shells": 0, "num_access_files": 0,
        "num_outbound_cmds": 0, "is_host_login": 0, "is_guest_login": 0,
        "count": 1, "srv_count": 1, "serror_rate": 0.0,
        "srv_serror_rate": 0.0, "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
        "same_srv_rate": 1.0, "diff_srv_rate": 0.0,
        "srv_diff_host_rate": 0.0, "dst_host_count": 1,
        "dst_host_srv_count": 1, "dst_host_same_srv_rate": 1.0,
        "dst_host_diff_srv_rate": 0.0, "dst_host_same_src_port_rate": 0.5,
        "dst_host_srv_diff_host_rate": 0.0, "dst_host_serror_rate": 0.0,
        "dst_host_srv_serror_rate": 0.0, "dst_host_rerror_rate": 0.0,
        "dst_host_srv_rerror_rate": 0.0,
    }
    defaults.update(kwargs)
    return pd.DataFrame([defaults])


# -- Modes -----------------------------------------------------------------

def mode_simulate(args):
    preprocessor = Preprocessor.load(
        os.path.join(MODEL_DIR, "preprocessor.pkl"))
    model        = _load_best_model(MODEL_DIR)

    df = load_dataset(args.dataset)
    # Use a random 5,000-row sample to keep output concise
    if len(df) > 5000:
        df = df.sample(5000, random_state=42).reset_index(drop=True)

    fw = FirewallEngine(model, preprocessor)
    result_df = fw.simulate_traffic(df, verbose=True)
    fw.export_log()

    # Show sample decisions
    print(" Sample Firewall Decisions:")
    print("-" * 70)
    sample = result_df[["protocol_type", "service", "src_bytes",
                         "dst_bytes", "attack_proba", "fw_action"]].head(15)
    print(sample.to_string(index=False))
    print()


def mode_inspect(args):
    preprocessor = Preprocessor.load(
        os.path.join(MODEL_DIR, "preprocessor.pkl"))
    model        = _load_best_model(MODEL_DIR)

    record_kwargs = {}
    if args.protocol:
        record_kwargs["protocol_type"] = args.protocol
    if args.service:
        record_kwargs["service"] = args.service
    if args.src_bytes is not None:
        record_kwargs["src_bytes"] = args.src_bytes
    if args.dst_bytes is not None:
        record_kwargs["dst_bytes"] = args.dst_bytes
    if args.flag:
        record_kwargs["flag"] = args.flag
    if args.serror_rate is not None:
        record_kwargs["serror_rate"] = args.serror_rate
    if args.count is not None:
        record_kwargs["count"] = args.count

    record = _build_single_record(**record_kwargs)
    fw     = FirewallEngine(model, preprocessor)
    decisions = fw.inspect(record, source_ip=args.src_ip, dest_ip=args.dst_ip)

    d = decisions[0]
    print(f"""
┌-------------------------------------------------┐
│         Firewall Inspection Result              │
├-------------------------------------------------┤
│  Source IP     : {d.source_ip:<30} │
│  Dest IP       : {d.dest_ip:<30} │
│  Protocol      : {d.protocol:<30} │
│  P(attack)     : {d.attack_proba:<30.4f} │
│  Decision      : {d.action:<30} │
│  Note          : {d.note[:30]:<30} │
└-------------------------------------------------┘
""")


def mode_demo(args):
    from data.generate_synthetic import generate
    from train import main as train_main

    print("Running full demo (generate -> train -> simulate) …\n")

    # Generate if not present
    if not os.path.isfile("data/processed/network_traffic.csv"):
        generate(n_samples=30_000, seed=42)

    # Train (all models, suppress SVM for speed in demo)
    sys.argv = ["train.py", "--model", "all",
                "--max_samples", "15000"]
    train_main()

    # Simulate
    preprocessor = Preprocessor.load(
        os.path.join(MODEL_DIR, "preprocessor.pkl"))
    model        = _load_best_model(MODEL_DIR)
    df = load_dataset("data/processed/network_traffic.csv")
    df = df.sample(2000, random_state=42).reset_index(drop=True)
    fw = FirewallEngine(model, preprocessor)
    fw.simulate_traffic(df, verbose=True)
    fw.export_log()
    print("Demo complete. Check outputs/ for plots and reports.")


# -- CLI -------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Intelligent Firewall System – Inference & Simulation")
    sub = parser.add_subparsers(dest="mode")

    # simulate
    sim_p = sub.add_parser("simulate")
    sim_p.add_argument("--dataset", default="data/processed/network_traffic.csv")

    # inspect
    ins_p = sub.add_parser("inspect")
    ins_p.add_argument("--protocol",    default="tcp")
    ins_p.add_argument("--service",     default="http")
    ins_p.add_argument("--src_bytes",   type=int,   default=None)
    ins_p.add_argument("--dst_bytes",   type=int,   default=None)
    ins_p.add_argument("--flag",        default=None)
    ins_p.add_argument("--serror_rate", type=float, default=None)
    ins_p.add_argument("--count",       type=int,   default=None)
    ins_p.add_argument("--src_ip",      default="192.168.1.100")
    ins_p.add_argument("--dst_ip",      default="10.0.0.1")

    # demo
    sub.add_parser("demo")

    args = parser.parse_args()

    if args.mode == "simulate":
        mode_simulate(args)
    elif args.mode == "inspect":
        mode_inspect(args)
    elif args.mode == "demo":
        mode_demo(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
