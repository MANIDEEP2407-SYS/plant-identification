"""Phase 3: fill the abstract placeholders from results/results.json.

Reads paper/abstract.md, substitutes `<<KEY>>` placeholders with values
derived from results/results.json, and writes paper/abstract_filled.md.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import pandas as pd


def _ci(lo: float, hi: float) -> str:
    return f"[{lo:.3f}, {hi:.3f}]"


def _fmt_pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _find(results: list[dict], model: str, condition: str = "full") -> dict:
    for r in results:
        if r["model"] == model and r["condition"] == condition:
            return r
    raise KeyError(f"({model}, {condition}) not in results.json")


def _n_from_manifest(manifest: str) -> tuple[int, int]:
    try:
        df = pd.read_parquet(manifest) if manifest.endswith(".parquet") \
            else pd.read_csv(manifest)
    except Exception:
        return (-1, -1)
    both = df["overhead_path"].notna() & df["street_path"].notna()
    return int(both.sum()), int(df["species_label"].nunique())


def main(results_path: str, abstract_path: str, out_path: str, manifest: str):
    with open(results_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    results = payload["results"]
    labels = payload["labels"]
    N, K = _n_from_manifest(manifest)

    aer = _find(results, "aerial_only")
    stt = _find(results, "street_only")
    fus = _find(results, "fusion_concat")
    fus_dp_full = _find(results, "fusion_concat_dropped", "full")
    fus_no_oh = _find(results, "fusion_concat_dropped", "no_overhead")
    fus_no_st = _find(results, "fusion_concat_dropped", "no_street")

    delta_no_street = fus_dp_full["macro_f1"] - fus_no_st["macro_f1"]
    delta_no_overhead = fus_dp_full["macro_f1"] - fus_no_oh["macro_f1"]

    # Match rate across the full inventory (not just test): both-views / total.
    match_rate_str = "n/a"
    try:
        df = pd.read_parquet(manifest) if manifest.endswith(".parquet") \
            else pd.read_csv(manifest)
        both = (df["overhead_path"].notna() & df["street_path"].notna()).sum()
        total = len(df)
        match_rate_str = f"{100 * both / max(1, total):.1f}%"
    except Exception:
        pass

    sub = {
        "N_TOTAL": N if N >= 0 else "N/A",
        "K_SPECIES": K if K >= 0 else len(labels),
        "F1_AERIAL": f"{aer['macro_f1']:.3f}",
        "CI_AERIAL": _ci(*aer["macro_f1_ci"]),
        "TOP1_AERIAL": f"{aer['top1']:.3f}",
        "F1_STREET": f"{stt['macro_f1']:.3f}",
        "CI_STREET": _ci(*stt["macro_f1_ci"]),
        "F1_FUSION": f"{fus['macro_f1']:.3f}",
        "CI_FUSION": _ci(*fus["macro_f1_ci"]),
        "F1_FUSION_DP": f"{fus_dp_full['macro_f1']:.3f}",
        "CI_FUSION_DP": _ci(*fus_dp_full["macro_f1_ci"]),
        "TOP1_FUSION_DP": f"{fus_dp_full['top1']:.3f}",
        "F1_NO_STREET": f"{fus_no_st['macro_f1']:.3f}",
        "F1_NO_OVERHEAD": f"{fus_no_oh['macro_f1']:.3f}",
        "DELTA_NO_STREET": f"{delta_no_street:+.3f}",
        "DELTA_NO_OVERHEAD": f"{delta_no_overhead:+.3f}",
        "SELECTIVE_TOP1": f"{fus_dp_full['selective'].get('cov_0.60', 0.0):.3f}",
        "SELECTIVE_COV": "60%",
        "MATCH_RATE": match_rate_str,
    }

    with open(abstract_path, "r", encoding="utf-8") as f:
        text = f.read()

    def _sub(m: re.Match) -> str:
        key = m.group(1)
        return str(sub.get(key, m.group(0)))

    filled = re.sub(r"<<([A-Z0-9_]+)>>", _sub, text)
    # Approximate word count on the body only (strip markdown header).
    body = re.sub(r"^#.*$", "", filled, flags=re.MULTILINE)
    body = re.sub(r"\*\*[^*]+\*\*", "", body)
    words = len([w for w in re.split(r"\s+", body) if w and w[0].isalpha()])
    filled = filled.replace("<<WORD_COUNT>>", str(words))

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(filled)
    print(f"Wrote {out_path} ({words} words).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/results.json")
    ap.add_argument("--abstract", default="paper/abstract.md")
    ap.add_argument("--out", default="paper/abstract_filled.md")
    ap.add_argument("--manifest", default="data/processed/manifest.parquet")
    args = ap.parse_args()
    main(args.results, args.abstract, args.out, args.manifest)
