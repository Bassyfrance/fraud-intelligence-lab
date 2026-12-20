"""Read only the committed aggregate evidence; no raw transactions."""
from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CHAMPION = "B4_xgboost"
PARTITIONS = {"validation": "Validation", "test": "Primary test", "stress_test": "Stress test"}
MODEL_NAMES = {"B0_dummy": "Dummy", "B1_logistic": "Logistic regression", "B2_tree": "Decision tree",
               "B3_forest": "Random forest", CHAMPION: "XGBoost"}
REPORTS = ("audit_integrity", "balance_diagnostics", "partition_distribution", "baseline_metrics",
           "ap_confidence_intervals", "exact10m_sensitivity", "global_shap_importance",
           "failure_by_amount_type", "historical_pairing_coverage")

def verified_path(rel):
    manifest = json.loads((ROOT / "app/evidence_manifest.json").read_text(encoding="utf-8"))
    if rel not in manifest:
        raise ValueError("Asset is not in the public evidence allowlist.")
    p = ROOT / rel
    if hashlib.sha256(p.read_bytes()).hexdigest() != manifest[rel]:
        raise RuntimeError("Approved evidence fingerprint mismatch: " + rel)
    return p

def read_report(name):
    if name not in REPORTS:
        raise ValueError("Unknown aggregate report.")
    return pd.read_csv(verified_path(f"reports/{name}.csv"))

def load_reports():
    return {name: read_report(name) for name in REPORTS}

def champion_row(reports, partition):
    rows = reports["baseline_metrics"]
    selected = rows.loc[(rows.model == CHAMPION) & (rows.partition == partition)]
    if len(selected) != 1:
        raise RuntimeError("Invalid champion evidence.")
    return selected.iloc[0]

def type_diagnostics(reports):
    table = reports["failure_by_amount_type"].groupby("type", as_index=False)[["n", "fraud", "tp", "fn", "fp"]].sum()
    table["recall"] = table.tp / table.fraud
    return table

def per_100k(row):
    return 100000 * (row.tp + row.fp) / row.n
