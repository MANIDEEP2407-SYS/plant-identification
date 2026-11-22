# GeoTree Extension — Research Plan

Pre-implementation analysis for two parallel contributions:
- **Track A**: Match-aware probabilistic fusion.
- **Track B**: Cross-season / multi-temporal multi-view fusion.

Audience: CVPR / ICCV / NeurIPS D&B / ISPRS JPRS.

---

## 1. Gap-and-contribution map

### 1.1 What prior work has established

**Urban tree species classification from remote + street imagery.**
- Wegner et al., *Cataloging Public Objects Using Aerial and Street-Level Images – Urban Trees*, CVPR 2016. Pasadena, 40 species, hand-crafted + CNN features over aerial + Google Street View, late fusion. Shows multi-view > single-view but all pairs weighted equally.
- Branson et al., *From Google Maps to a Fine-Grained Catalog of Street Trees*, ISPRS JPRS 2018. NYC genera, Faster-RCNN localization + CNN classifier, pairs aerial and street. No per-pair match-quality modeling.
- Beery et al., *The Auto Arborist Dataset*, CVPR 2022. 2.6M trees, 23 cities, 344 genera. Reports in-city ~60% and cross-city ~30–35% top-1. Uses concatenated or late fusion of aerial + panorama features; **no per-sample match-confidence gating** and **no explicit multi-temporal modeling** (one aerial, one panorama).
- Laumer et al. (ETH/ISPRS 2020–2023 line) on genus/species from street-level alone with CNN/ViT backbones.

**Match / cross-view confidence in general.**
- Image-matching uncertainty is well studied in SfM / visual localization (e.g., SuperGlue confidence scores, Barnes-Mannor-Sattler on retrieval confidence). None applied to tree-pair fusion.
- Learned gating / mixture-of-experts fusion is standard in multimodal ML (e.g., Arevalo et al. GMU 2017; Perez-Rua et al. MFAS 2019). The *novelty* is not the gate — it is the **geometry-aware confidence features (camera–tree distance, bearing-vs-heading, CLIP prompt score)** feeding the gate for a tree-matching problem under real municipal-inventory noise.
- CLIP-conditioned gating has been used for OOD detection and multimodal routing but not, to our knowledge, for cross-view object re-identification confidence in a species-classification pipeline.

**Multi-temporal remote sensing for vegetation / species.**
- Satellite phenology for crop and species mapping is a mature area: SITS-Former (Yuan & Lin 2020), TSViT (Tarasiou 2023), PASTIS (Garnot & Landrieu 2021) — all **Sentinel-2 or Landsat only**, no sub-metre aerial, no street-level, mostly pixel/parcel labels not individual trees.
- Katal et al. 2022 / Hartling et al. 2019 used WorldView multi-temporal for urban tree species, aerial only.
- Multi-temporal street-level imagery for ecology is almost unexplored. One relevant precedent: Ringland et al. 2021 used Mapillary time series for roadside object change detection, not species.

### 1.2 Where the two tracks are genuinely open

| Component | Novel? | Why |
|---|---|---|
| Per-pair match-confidence features (dist, bearing, CLIP prompt, pano flag) combined for tree fusion | **Yes** | No prior urban-tree paper models cross-view matching noise explicitly; Auto Arborist and Wegner implicitly assume correct pairing. |
| Oracle-gate upper bound vs learned gate for cross-view fusion | **Yes in this task** | The decomposition "how much of the fusion gap is matching noise vs representation" has not been reported for trees. |
| Multi-temporal **street-level** fusion for species | **Yes** | Not done at scale; Mapillary temporal density is the enabling asset. |
| Joint aerial-NAIP + Sentinel-2 + street-level time series on individual trees | **Yes** | Mixing 0.6 m NAIP, 10 m S2, and street in one model for per-tree classification is novel. |
| Temporal transformer over per-tree frames | Mild. Architecture is standard; the data regime (sparse, irregular, mixed-resolution per tree) is the contribution. |
| Phenology-attribution breakdown (per-species per-season gain) | **Yes** as reported analysis | Few papers decompose temporal gains by phenological season. |

### 1.3 Overlap risks and verdict

- **Track A** has no direct precedent in urban-tree literature. The main competing framing is generic multimodal gating, which is far enough from this application that a tier-1 venue will accept the problem framing if ablations are rigorous. **No pivot needed.**
- **Track B** overlaps conceptually with crop-SITS and with multi-temporal urban-tree work (Hartling, Katal), but the combination of (a) individual trees, (b) multi-view (aerial + street), (c) mixed-resolution satellite, (d) irregular Mapillary temporal sampling has not been reported together. **No pivot needed**, but the paper must *lead* with the multi-view multi-temporal angle, not single-view temporal — that half is partially covered.

**Recommendation: both tracks are open. Proceed.**

---

## 2. Experimental protocol

### 2.1 Shared setup

- **Species / cities.** 15 species present in NYC + SF + third city. Add **Washington DC** (CC0, large well-curated inventory, overlaps NYC street-tree palette) over Melbourne (southern-hemisphere phenology complicates seasonal alignment for a first paper). Target ≥5,000 paired trees after per-(city, species) caps.
- **Splits.**
  - Within-city: geohash-6 block splits, 70/10/20 train/val/test.
  - Cross-city: train NYC+SF, test DC (and the reverse as a robustness check: train NYC+DC, test SF).
- **Backbone.** DINOv2 ViT-B/14 frozen (current best). One ablation with ViT-S/14 for compute comparison; one optional end-to-end fine-tuning ablation on GPU.
- **Metrics.** Top-1, Top-5, macro-F1, per-species P/R, confusion matrix, risk–coverage. 95% bootstrap CIs (1,000 resamples). Paired bootstrap p-values on per-sample correctness for every head-to-head claim. Selective-prediction accuracy at 50 / 70 / 90% coverage.
- **Reporting.** All numbers reported with CI. Negative results reported.

### 2.2 Track A — Match-aware fusion

**Independent variables.**
1. Fusion architecture ∈ {concat, modality-dropout concat, hard-gate, soft-gate MLP, cross-attention}.
2. Match-confidence feature set ∈ {geometric only, geometric + CLIP, geometric + CLIP + detector}.
3. Confidence supervision ∈ {implicit (task loss only), explicit (regression on ~200 human-labelled pair-correctness labels)}.

**Baselines.**
- B0 aerial-only logistic head.
- B1 street-only logistic head.
- B2 concat fusion (current GeoTree).
- B3 modality-dropout fusion (current best).
- B4 **oracle gate** using human-labelled pair-correctness on the test subset → upper bound.

**Primary comparisons.**
- Soft-gate vs B3 on within-city splits (expected Δ macro-F1 ≈ +2 to +5 pts).
- Soft-gate vs B3 on cross-city (expected larger Δ, +4 to +8 pts, because match noise rises in the held-out city).
- Soft-gate vs B4 oracle (quantifies headroom).

**Ablations.**
- Each feature removed one at a time (distance, bearing, CLIP, detector) — Shapley-style attribution of confidence signal.
- Hard-gate at swept τ ∈ {0.3, 0.5, 0.7}.
- Supervise `c` vs not supervise `c`.
- Bucketed-by-c-quartile per-pair fusion gain plot.

**Auxiliary metric.** AUROC of predicted `c` against human-labelled pair correctness on the 200-pair validation subset.

**Expected effect sizes.** If matching noise ≈ 20–30% (plausible from Mapillary bbox-pick-best), oracle gating should recover 5–10 macro-F1 points over B3; a well-learned gate 40–70% of that gap, i.e., +2 to +7 pts. Below +2 pts the claim is weak — see failure modes.

### 2.3 Track B — Multi-temporal fusion

**Independent variables.**
1. Temporal encoder ∈ {mean pool, max pool, attention pool, 2-layer transformer with sinusoidal time embedding}.
2. Modalities ∈ {NAIP only, NAIP + S2 monthly, street only (K frames), NAIP + street, full}.
3. K street frames ∈ {1, 2, 4, 8}.
4. S2 window ∈ {12, 24, 36 months}.

**Baselines.**
- C0 single-time single-view (B0, B1, B3 from Track A).
- C1 single-time multi-view (= B3, current GeoTree best).
- C2 time-pool-only, single modality (NAIP series only; street series only).
- C3 Random-K street images with mean pool (controls for data-quantity confound).

**Primary comparisons.**
- Attention-pool multi-view multi-temporal vs C1. Expected +3 to +8 macro-F1 pts.
- Transformer vs attention-pool — expected modest gain (+0.5 to +2 pts) given dataset size.
- Phenology breakdown: expect strongest gains for species with distinctive flowering/fruit (e.g., *Prunus*, *Lagerstroemia*, *Pyrus*, *Ginkgo* in fall colour).

**Ablations.**
- Remove time embedding (set to zero) — isolates set-pooling effect from temporal structure.
- Drop S2 (keep NAIP + street series) — isolates sub-metre vs coarse resolution contribution.
- Equalise frame budget: single-time models given K-concatenated identical frames to rule out capacity confound.

**Auxiliary metric.** Per-species per-season accuracy heatmap.

### 2.4 Cross-track comparison

Report final table with: B0 / B1 / B3 / Track-A-best / Track-B-best / **Track-A+B combined (soft-gate on temporally-pooled features)**. The combined model is the headline contribution and must be run on the same splits as both tracks.

### 2.5 Comparison to Auto Arborist

Same-genera subset where possible; frozen-backbone number. Report alongside Auto Arborist's in-city and cross-city top-1 with explicit training-size disclosure (ours ~5k paired, theirs 2.6M). Framing: axis of contribution (match-awareness + multi-temporality) not absolute SOTA.

---

## 3. Failure modes and preregistered pivots

### Track A

| Failure | Signal | Pivot |
|---|---|---|
| Match-confidence AUROC ≤ 0.6 on human labels | CLIP+geom carries no signal above noise | Switch to **detector-driven** confidence (fine-tune YOLOv8 on tree boxes) as the primary feature; report CLIP+geom as negative result. |
| Learned gate ≤ B3 but oracle gate ≫ B3 | Signal exists but we can't learn it from ~5k pairs | Use **explicit supervision** on expanded human-labelled set (500–1000 pairs); add self-training with high-confidence pseudolabels. |
| Oracle gate ≈ B3 | Match noise is not the bottleneck | Reframe paper around the *negative* finding ("fusion ceiling is representation, not matching") and merge Track A results into Track B as an ablation. |
| Mapillary pose metadata unreliable for geometric features | Noise swamps the signal | Replace camera-heading-based bearing with CLIP-prompt score alone + distance. |

### Track B

| Failure | Signal | Pivot |
|---|---|---|
| Mapillary temporal coverage <2 frames for majority of trees | Can't form a time series | Fall back to NAIP + S2 time series only (satellite-only temporal track); street stays single-time. Still a contribution vs C1. |
| S2 adds nothing above NAIP series | Resolution dominates | Drop S2 from headline; keep as ablation. |
| Attention pool ≈ mean pool | Transformer overkill at this scale | Lead with mean/max pool as efficient-recipe contribution. |
| Phenology breakdown shows no seasonal structure | Possibly due to Mapillary summer-biased sampling | Report capture-month distribution; frame as "data-sampling bias limits phenology leverage" and recommend seasonal-balanced resampling. |
| Species confound with city | 15 species not evenly distributed across 3 cities | Mandatory per-species per-city subsampling; drop species present in <2 cities from headline. |

### Shared

- Noisy municipal labels: estimate label noise with a 300-pair expert spot-check; report accuracy under estimated noise ceiling.
- CC-license hygiene: run license audit script before every release; every Mapillary image attribution preserved.
- Reproducibility: all splits deterministic from seed in `config.yaml`; publish per-tree id lists.

---

## 4. Go / no-go recommendation

- **Track A — GO.** Novel in this subfield, clean ablation structure, oracle upper bound makes the paper safe even on partial success, pivots are concrete.
- **Track B — GO, with scoping.** Novel on the multi-view multi-temporal axis, but headline must be *multi-view* multi-temporal (temporal alone is partially covered). Mandatory early check: Mapillary temporal density on a 200-tree pilot. If <40% of trees have ≥2 street frames, pivot immediately to satellite-only temporal + single-time street.

**Headline paper claim** (after both tracks complete): *"Match-awareness and multi-temporal multi-view fusion each independently improve fine-grained urban tree species classification over strong frozen-DINOv2 baselines, and compose; we quantify how much of the multi-view-fusion gap is matching noise vs representation, closing most of the oracle headroom."*

---

## 5. Immediate next step (pre-coding)

Before any new module is written:
1. 1-day pilot: query Mapillary temporal density for 300 random NYC trees → decide Track B scope.
2. 1-day pilot: hand-label 100 (aerial, street) pairs for match correctness → verify base rate of mismatch (needed to size oracle gap).
3. Confirm DC inventory download + species intersection size.

Only after the three pilots return numbers consistent with the assumptions in §2.5 and §3 does implementation begin on `src/models/matchaware.py` and `src/data/*_timeseries.py`.

---

## 6. Pilot results (executed 2026-10-13)

### Pilot 1 — Mapillary temporal density
Sample: 300 NYC+SF trees from `manifest_strict.parquet`.
- Fraction with ≥2 distinct Mapillary capture dates: **0.213**
- Fraction with ≥4 distinct dates: **0.070**
- Histogram (distinct dates → trees): `{0:155, 1:81, 2:26, 3:17, 4:10, 5:7, 6:1, 7:1, 8:1, 9:1}`

**Verdict: PIVOT (below the preregistered 0.40 threshold).**

Track B is re-scoped to the pivot defined in §3:
- Satellite-only temporal track (NAIP series + Sentinel-2 monthly) stays.
- Street-level **stays single-time** (one best-pick frame per tree, same as the current GeoTree manifest).
- Multi-view multi-temporal fusion becomes (NAIP-series, S2-series, single-street) rather than (NAIP-series, S2-series, street-series).
- `scripts/06_train_multitemporal.py` already supports this via the empty-`sl_ts` fallback; `C2_street_temporal` is dropped from the paper table.
- The headline framing shifts to: *"satellite temporal signal composes with cross-view fusion, even when street-level is single-time."*

Output file: [pilot/temporal_density.json](pilot/temporal_density.json).

### Pilot 2 — Pair-mismatch labelling kit
Delivered. 100-pair sample at [pilot/mismatch_labels.csv](pilot/mismatch_labels.csv); viewer at [pilot/mismatch_viewer.html](pilot/mismatch_viewer.html). Labels pending the user; Track A oracle gate and auxiliary gate loss are unblocked once that CSV returns.

### Pilot 3 — DC inventory
Working endpoint confirmed:
`https://opendata.arcgis.com/api/v3/datasets/f6c3c04113944f23a7993f2e603abaf2_23/downloads/data?format=csv&spatialRefId=4326`
- Total trees: 223,105 raw; **205,007** after the DC bbox filter.
- Columns: `SCI_NM`, `CMMN_NM`, `X` (lon, UTF-8 BOM — handled by `encoding='utf-8-sig'`), `Y` (lat).
- After `filter_target_species` (prefix match): **47,833 rows across all 10 target species**:
  `acer rubrum 12127 · zelkova serrata 6805 · platanus x acerifolia 6581 · ginkgo biloba 5158 · lagerstroemia indica 4782 · ulmus parvifolia 4139 · gleditsia triacanthos 3317 · liquidambar styraciflua 2934 · pyrus calleryana 1023 · magnolia grandiflora 967`.

**Verdict: GO.** The two species the earlier exact-match probe said were missing (`gleditsia triacanthos`, `pyrus calleryana`) are in fact present under variety names and are picked up by the loader's prefix match. The 10-species list in `config.yaml` stands unchanged.

**Wired.** `config.yaml` now lists DC as a third city; `src/data/inventories.py:_load_city` reads with `encoding='utf-8-sig'` to strip the BOM on the `X` column.

Output file: [pilot/dc_species_counts.json](pilot/dc_species_counts.json).

---

## 7. First 3-city results (frozen DINOv2-B, 80 epochs, 2026-10-13)

**Dataset after 3-city build + strict refilter:** 1,740 trees total, **593 with both views**. By city: DC 198, NYC 87, SF 308. Within split: n_train=425 / n_val=49 / n_test=119. Cross-DC split: n_train=349 / n_val=46 / n_test=198 (all DC).

Track B ran in **fallback mode** (no overhead-timeseries manifest built yet; `s2` and `naip-series` collapse to the single-time image), so the "temporal" variants here are capacity-only ablations, not the real test. Oracle gate skipped (no human pair labels yet). Numbers are infrastructure validation, not the paper story.

### Within-city (NYC+SF+DC, geohash-6 blocks)
| model | top-1 | 95% CI | macro-F1 | p vs baseline_dropout |
|---|---|---|---|---|
| baseline_aerial | 0.134 | [0.076, 0.193] | 0.132 | 0.552 |
| baseline_street | **0.168** | [0.109, 0.227] | **0.172** | 0.908 |
| baseline_concat | 0.160 | [0.092, 0.227] | 0.139 | 1.000 |
| baseline_dropout | 0.160 | [0.092, 0.227] | 0.148 | — |
| soft_gate | 0.134 | [0.076, 0.202] | 0.120 | 0.496 |
| hard_gate | 0.134 | [0.076, 0.193] | 0.136 | 0.560 |
| cross_attn | 0.143 | [0.084, 0.210] | 0.132 | 0.750 |
| B_mean / B_attn / B_txf | 0.14 / 0.13 / 0.12 | — | — | ns |
| Combined_softgate_temporal | 0.160 | [0.092, 0.227] | 0.159 | 1.000 |

### Cross-city (train NYC+SF, test DC)
| model | top-1 | 95% CI | macro-F1 | p vs baseline_dropout |
|---|---|---|---|---|
| baseline_aerial | 0.071 | [0.035, 0.111] | 0.061 | 0.132 |
| baseline_street | **0.121** | [0.076, 0.167] | 0.102 | 0.742 |
| baseline_dropout | 0.111 | [0.066, 0.157] | 0.097 | — |
| soft_gate | 0.111 | [0.066, 0.157] | 0.099 | 1.000 |
| hard_gate | 0.101 | [0.061, 0.146] | 0.093 | 0.816 |
| cross_attn | 0.071 | [0.040, 0.106] | 0.057 | 0.168 |
| C2_street_temporal | **0.136** | [0.091, 0.187] | 0.117 | 0.390 |
| B_attn | 0.111 | [0.071, 0.157] | 0.098 | 1.000 |
| Combined_softgate_temporal | 0.091 | [0.056, 0.131] | 0.078 | 0.480 |

### What this tells us
- At 10 classes with ~45 both-view train samples per class, every head sits in the 0.07–0.17 band, with wide bootstrap CIs. **No track beats the baseline at p < 0.05.**
- Chance is 0.10; `cross_attn` on cross-city (0.071) is at or below chance, suggesting it over-regularises on this tiny train set.
- The cross-DC drop (within 0.16 → cross 0.11 for baseline_dropout) confirms the city-shift effect reported by Auto Arborist in direction; the absolute magnitude is noisy at this n.
- Fallback-temporal variants (B_*) match C1 within noise, as expected when the "sequence" is a single frame.

### What's required for the paper table to be interpretable
1. **Build the overhead timeseries manifest** (`src/data/overhead_timeseries.py` with real NAIP + S2 fetches). This is the only way Track B's temporal claim is testable.
2. **Fill `pilot/mismatch_labels.csv`** (100 pairs) → oracle gate + aux-match-loss paths. Track A can't show its headroom story without these.
3. **Relax the per-species-per-city cap** from 60 to ≥200. At 60, there are ~45 train trees per class per city after splits — too few to separate 10 species at p < 0.05 regardless of head.
4. Consider dropping Track A's `cross_attn` from the paper if it keeps underperforming its own learned-gate siblings — it costs attention weights that the data can't support.
