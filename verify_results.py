#!/usr/bin/env python3
"""CPU-only verification of statistical primitives, single-source ledgers, calibrated heads, and all 10 verbatim traces."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src" / "theory"))
import stats_protocol as sp  # noqa: E402


def verify_stats_primitives() -> None:
    cids = [t for t in range(12) for _ in range(8)]
    y_lock = np.zeros(96)
    y_lock[48:56] = 1.0
    y_lock[64:72] = 1.0
    d = sp.icc_and_deff(y_lock, cids)
    assert abs(d["icc"] - 1.0) < 1e-12 and abs(d["deff"] - 8.0) < 1e-12
    assert abs(sp.exact_wilcoxon_signed_rank([1.0] * 12)["p"] - 2.0 / (2 ** 12)) < 1e-12
    adj = sp.holm_bonferroni([0.00390625, 0.0048828125, 0.0654])
    assert abs(adj[0] - 3 * 0.00390625) < 1e-12 and abs(adj[1] - adj[0]) < 1e-12
    print("  [PASS] Statistical protocol primitives (ICC/DEFF, exact DP Wilcoxon, step-down Holm)")


def verify_ledgers_heads_and_traces() -> None:
    ledger = json.loads((ROOT / "data" / "ledger_v11_1.json").read_text(encoding="utf-8"))
    rem = json.loads((ROOT / "data" / "rem_finite_n_diag.json").read_text(encoding="utf-8"))
    traces = json.loads((ROOT / "data" / "traces_v11_1.json").read_text(encoding="utf-8"))

    p0a = ledger["table1_and_sec3"]["p0a_iso_4models"]["pooled_g12"]["arms"]
    assert round(p0a["High"]["acc_pct"], 1) == 81.0
    assert round(p0a["Uniform Row Padding"]["acc_pct"], 1) == 96.9
    assert round(p0a["Balanced Row Repetition"]["acc_pct"], 1) == 90.4

    p0b = ledger["sec5_and_table2"]["p0b_surgery_n97"]["pooled"]
    assert round(p0b["arms"]["K+V"]["pct"], 1) == 86.6
    assert round(p0b["arms"]["ReRead-Full"]["pct"], 1) == 91.8

    for m in ("Qwen3-8B", "Qwen3-14B", "Qwen3-32B", "Magistral-24B"):
        hp = ROOT / "data" / "heads" / f"{m}.heads.json"
        hdata = json.loads(hp.read_text(encoding="utf-8"))
        assert len(hdata["heads"]) == 9, f"Expected 9 calibrated heads in {hp}"

    assert isinstance(rem, dict) and len(rem) > 0
    assert isinstance(traces, list) and len(traces) == 10
    assert any("w2v2_hold_10" in str(t.get("item_key", "")) for t in traces)
    print(f"  [PASS] Master ledger, REM ledger, 4x9 calibrated heads, and all {len(traces)} verbatim traces verified")


if __name__ == "__main__":
    print("=== Verifying Think Long, Read Once Core Artifacts ===")
    verify_stats_primitives()
    verify_ledgers_heads_and_traces()
    print("ALL CHECKS PASSED.")
