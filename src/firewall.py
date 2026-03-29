"""
src/firewall.py
-----------------------------------------------------------------------------
Intelligent Firewall Engine

Wraps a trained ML model and exposes a simple packet-level decision API:

    fw = FirewallEngine(model, preprocessor)
    action = fw.inspect(packet_features)   # -> "ALLOW" | "BLOCK" | "LOG"

Decision logic
--------------
  P(attack) < LOW_THRESHOLD   -> ALLOW
  P(attack) in [LOW, HIGH)     -> LOG   (suspicious, needs review)
  P(attack) >= HIGH_THRESHOLD  -> BLOCK

All decisions are appended to an in-memory log (and optionally to disk).
"""

import os
import datetime
import pandas as pd
import numpy as np
from dataclasses import dataclass, field, asdict


# -- Thresholds ------------------------------------------------------------

LOW_THRESHOLD  = 0.30   # below -> ALLOW
HIGH_THRESHOLD = 0.60   # above -> BLOCK


# -- Data classes ----------------------------------------------------------

@dataclass
class FirewallDecision:
    timestamp:      str
    packet_id:      int
    attack_proba:   float
    action:         str          # "ALLOW" | "LOG" | "BLOCK"
    source_ip:      str  = "unknown"
    dest_ip:        str  = "unknown"
    protocol:       str  = "unknown"
    note:           str  = ""


# -- Engine ----------------------------------------------------------------

class FirewallEngine:
    """
    Intelligent firewall that uses an ML model for traffic classification.
    """

    def __init__(self, model, preprocessor,
                 low_threshold:  float = LOW_THRESHOLD,
                 high_threshold: float = HIGH_THRESHOLD,
                 log_path:       str   = "outputs/firewall.log"):
        self.model          = model
        self.preprocessor   = preprocessor
        self.low_threshold  = low_threshold
        self.high_threshold = high_threshold
        self.log_path       = log_path
        self._log: list[FirewallDecision] = []
        self._packet_counter = 0

        os.makedirs(os.path.dirname(log_path) if os.path.dirname(log_path)
                    else ".", exist_ok=True)

    # -- Single-packet inspection --------------------------------------

    def inspect(self, features: pd.DataFrame,
                source_ip: str = "?", dest_ip: str = "?") -> list[FirewallDecision]:
        """
        Inspect one or more traffic records.
        `features` is a DataFrame with the same columns as the training data
        (without 'label' / 'attack_type').

        Returns a list of FirewallDecision objects.
        """
        X = self.preprocessor.transform(features)
        probas = self.model.predict_proba(X)        # shape (n, 2)
        decisions = []

        for i, proba in enumerate(probas):
            self._packet_counter += 1
            p_attack = float(proba[1])
            action   = self._decide(p_attack)

            # Try to read categorical fields if available
            row      = features.iloc[i]
            protocol = str(row.get("protocol_type", "?"))
            src_ip   = source_ip if source_ip != "?" else str(row.get("src_ip", "?"))
            dst_ip   = dest_ip   if dest_ip   != "?" else str(row.get("dst_ip", "?"))

            decision = FirewallDecision(
                timestamp    = datetime.datetime.now().isoformat(timespec="seconds"),
                packet_id    = self._packet_counter,
                attack_proba = round(p_attack, 4),
                action       = action,
                source_ip    = src_ip,
                dest_ip      = dst_ip,
                protocol     = protocol,
                note         = self._note(p_attack),
            )
            self._log.append(decision)
            decisions.append(decision)

        self._flush_log(decisions)
        return decisions

    # -- Batch simulation ----------------------------------------------

    def simulate_traffic(self, df: pd.DataFrame,
                         verbose: bool = True) -> pd.DataFrame:
        """
        Run the firewall over an entire DataFrame of traffic records.
        Returns the DataFrame with appended columns:
          attack_proba, fw_action
        """
        has_label = "label" in df.columns
        feat_df   = df.drop(columns=["label", "attack_type"],
                            errors="ignore").copy()

        decisions = self.inspect(feat_df)
        df = df.copy()
        df["attack_proba"] = [d.attack_proba for d in decisions]
        df["fw_action"]    = [d.action       for d in decisions]

        if verbose:
            summary = df["fw_action"].value_counts()
            print(f"\n{'-'*40}")
            print(" Firewall Simulation Summary")
            print(f"{'-'*40}")
            print(f"  Total packets : {len(df):>8,}")
            for action in ["ALLOW", "LOG", "BLOCK"]:
                print(f"  {action:<14}: {summary.get(action, 0):>8,}")
            if has_label:
                # Ground-truth comparison
                blocked  = df[df["fw_action"] == "BLOCK"]
                tp       = (blocked["label"] == 1).sum()
                fp       = (blocked["label"] == 0).sum()
                allowed  = df[df["fw_action"] == "ALLOW"]
                fn       = (allowed["label"] == 1).sum()
                tn       = (allowed["label"] == 0).sum()
                print(f"{'-'*40}")
                print(f"  True Positives (attacks blocked) : {tp:>6,}")
                print(f"  False Positives (legit blocked)  : {fp:>6,}")
                print(f"  True Negatives (legit allowed)   : {tn:>6,}")
                print(f"  False Negatives (attacks slipped): {fn:>6,}")
            print(f"{'-'*40}\n")

        return df

    # -- Log export ----------------------------------------------------

    def get_log_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(d) for d in self._log])

    def export_log(self, path: str | None = None) -> str:
        path = path or self.log_path.replace(".log", "_decisions.csv")
        df   = self.get_log_dataframe()
        df.to_csv(path, index=False)
        print(f"[FirewallEngine] Decision log -> {path}")
        return path

    def get_stats(self) -> dict:
        if not self._log:
            return {}
        df = self.get_log_dataframe()
        vc = df["action"].value_counts().to_dict()
        return {
            "total":   len(df),
            "allowed": vc.get("ALLOW", 0),
            "logged":  vc.get("LOG",   0),
            "blocked": vc.get("BLOCK", 0),
            "mean_attack_proba": round(df["attack_proba"].mean(), 4),
        }

    # -- Internal helpers ----------------------------------------------

    def _decide(self, p_attack: float) -> str:
        if p_attack < self.low_threshold:
            return "ALLOW"
        elif p_attack < self.high_threshold:
            return "LOG"
        else:
            return "BLOCK"

    @staticmethod
    def _note(p: float) -> str:
        if p < 0.10:
            return "High confidence: normal traffic"
        elif p < 0.30:
            return "Normal traffic with minor anomaly"
        elif p < 0.60:
            return "Suspicious – flagged for review"
        elif p < 0.85:
            return "Likely attack – blocked"
        else:
            return "High-confidence attack – blocked"

    def _flush_log(self, decisions: list[FirewallDecision]):
        """Append new decisions to the disk log file."""
        with open(self.log_path, "a", encoding="utf-8") as f:
            for d in decisions:
                line = (f"[{d.timestamp}] PKT#{d.packet_id:06d} "
                        f"src={d.source_ip} dst={d.dest_ip} "
                        f"proto={d.protocol} "
                        f"P(attack)={d.attack_proba:.4f} "
                        f"-> {d.action} | {d.note}\n")
                f.write(line)
