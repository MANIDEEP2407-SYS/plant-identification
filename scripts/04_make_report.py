"""Phase 4 (optional): write a human-readable results report.

The abstract itself must have no figures. For a supplementary appendix and
for internal verification, we emit a Markdown report with:
  - Dataset summary (per-city, per-species counts, split sizes)
  - Full metrics table for every (model, condition)
  - Per-class precision/recall/F1
  - Confusion matrices (ASCII)
  - Selective-prediction accuracies at a few coverages
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import pandas as pd


def _manifest_summary(manifest: str) -> list[str]:
    out: list[str] = []
    try:
        df = pd.read_parquet(manifest) if manifest.endswith(".parquet") \
            else pd.read_csv(manifest)
    except Exception as e:
        return [f"(manifest unavailable: {e})"]
    out.append(f"- Total trees: **{len(df)}**")
    out.append(f"- Overhead crops: {df['overhead_path'].notna().sum()}")
    out.append(f"- Street crops: {df['street_path'].notna().sum()}")
    both = (df['overhead_path'].notna() & df['street_path'].notna()).sum()
    out.append(f"- Both views: **{both}**")
    out.append("")
    out.append("### Per (city, species) counts")
    out.append("")
    pivot = df.groupby(["city", "species_label"]).size().unstack(fill_value=0)
    out.append("```")
    out.append(pivot.to_string())
    out.append("```")
    out.append("")
    out.append("### Split sizes (both-views subset)")
    both_df = df[df["overhead_path"].notna() & df["street_path"].notna()]
    if len(both_df):
        pivot2 = both_df.groupby(["split", "species_label"]).size().unstack(fill_value=0)
        out.append("```")
        out.append(pivot2.to_string())
        out.append("```")
    else:
        out.append("(no both-view samples)")
    return out


def _result_block(r: dict) -> list[str]:
    out: list[str] = []
    out.append(f"### {r['model']} / {r['condition']} (n={r['n']})")
    out.append("")
    out.append(f"- top-1 = **{r['top1']:.3f}**  95% CI {r['top1_ci']}")
    out.append(f"- macro F1 = **{r['macro_f1']:.3f}**  95% CI {r['macro_f1_ci']}")
    out.append("")
    out.append("Per-class:")
    out.append("")
    out.append("| class | precision | recall | F1 | support |")
    out.append("|---|---|---|---|---|")
    for cls, m in r["per_class"].items():
        out.append(f"| {cls} | {m['precision']:.3f} | {m['recall']:.3f} | "
                   f"{m['f1']:.3f} | {m['support']} |")
    out.append("")
    out.append("Selective accuracy:")
    for cov, acc in r["selective"].items():
        out.append(f"- {cov}: {acc:.3f}")
    out.append("")
    out.append("Confusion matrix (rows = true, cols = predicted):")
    out.append("```")
    header = "       " + " ".join(f"{c[:4]:>6s}" for c in r["per_class"].keys())
    out.append(header)
    for i, (cls, _) in enumerate(r["per_class"].items()):
        row = " ".join(f"{v:>6d}" for v in r["confusion"][i])
        out.append(f"{cls[:4]:>6s} {row}")
    out.append("```")
    out.append("")
    return out


def main(results_path: str, manifest: str, out_path: str) -> None:
    with open(results_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    lines: list[str] = []
    lines.append("# GeoTree — Supplementary Results Report")
    lines.append("")
    lines.append("## Dataset")
    lines.extend(_manifest_summary(manifest))
    lines.append("")
    lines.append("## Classes")
    lines.append(", ".join(payload["labels"]))
    lines.append("")
    lines.append("## Results")
    for r in payload["results"]:
        lines.extend(_result_block(r))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/results.json")
    ap.add_argument("--manifest", default="data/processed/manifest.parquet")
    ap.add_argument("--out", default="paper/supplement.md")
    args = ap.parse_args()
    main(args.results, args.manifest, args.out)
