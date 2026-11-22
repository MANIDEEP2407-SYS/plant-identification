"""Pilot 2 — pair-mismatch labelling kit.

Sample N trees that have both views, write:

  pilot/mismatch_labels.csv       (tree_id, species_label, pair_correct='')
  pilot/mismatch_viewer.html      side-by-side viewer of aerial + street

The user opens the HTML, inspects each pair, and fills the CSV with
pair_correct in {0, 1} (1 = the street-level image actually shows the
labelled tree, 0 = it shows a different tree, is heavily occluded, or
has no tree). The resulting CSV feeds `scripts/05_train_matchaware.py
--pair-labels` for oracle-gate evaluation and auxiliary gate supervision.

No API calls; purely a data-sampling + rendering utility.
"""
from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import pandas as pd

from src.utils import ensure_dir, get_logger, load_config

logger = get_logger("pilot_mismatch_label")


HTML_HEAD = """<!doctype html>
<meta charset=utf-8>
<title>GeoTree — pair mismatch labelling</title>
<style>
body {font-family:system-ui,sans-serif; margin:1rem; background:#111; color:#eee;}
.pair {display:grid; grid-template-columns:1fr 1fr; gap:12px;
       border-bottom:1px solid #333; padding:1rem 0; align-items:center;}
.pair img {max-width:100%; max-height:360px; border:1px solid #333;}
.meta {grid-column:1/-1; font-family:monospace; font-size:12px; color:#ccc;}
.n {font-weight:700; color:#9cf;}
</style>
<h1>Pair mismatch labelling</h1>
<p>For each pair below, decide whether the <b>street-level image</b> actually
shows the tree whose species is given (the aerial crop is centred on the
tree's lat/lon from the inventory). Then edit <code>mismatch_labels.csv</code>:
set <code>pair_correct=1</code> for a good match, <code>0</code> otherwise.</p>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest_strict.parquet")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out-dir", default="pilot")
    args = ap.parse_args()

    cfg = load_config("config.yaml")  # ensures paths exist
    df = pd.read_parquet(args.manifest)
    both = df["overhead_path"].notna() & df["street_path"].notna()
    df = df[both].reset_index(drop=True)
    sample = df.sample(n=min(args.n, len(df)), random_state=args.seed).reset_index(drop=True)

    out_dir = ensure_dir(args.out_dir)

    # CSV skeleton
    csv_path = Path(out_dir) / "mismatch_labels.csv"
    sample[["tree_id", "city", "species_label", "overhead_path", "street_path"]].assign(
        pair_correct=""
    ).to_csv(csv_path, index=False)
    logger.info("Wrote %s with %d rows (fill pair_correct in {0,1}).", csv_path, len(sample))

    # HTML viewer
    html_path = Path(out_dir) / "mismatch_viewer.html"
    rows = [HTML_HEAD]
    for i, r in enumerate(sample.itertuples(index=False), start=1):
        # Paths are stored relative; HTML must point at them from pilot/ dir.
        oh = Path("..") / r.overhead_path.replace("\\", "/")
        st = Path("..") / r.street_path.replace("\\", "/")
        rows.append(
            f'<div class="pair"><div><img src="{html.escape(str(oh))}" alt="aerial"></div>'
            f'<div><img src="{html.escape(str(st))}" alt="street"></div>'
            f'<div class="meta"><span class="n">#{i:03d}</span> '
            f'tree_id={html.escape(r.tree_id)} '
            f'city={html.escape(r.city)} '
            f'species={html.escape(r.species_label)}</div></div>'
        )
    html_path.write_text("".join(rows), encoding="utf-8")
    logger.info("Wrote %s — open in a browser.", html_path)


if __name__ == "__main__":
    main()
