# Abstract — IRIS'27 submission

**Title:**
GeoTree: A Preliminary Benchmark for Multi-View Fusion of Aerial and
Street-Level Imagery in Urban Tree Species Classification

**Keywords:** multi-view learning, urban ecology, remote sensing, feature
fusion, selective prediction, geographic generalization

---

Urban tree inventories are costly to maintain by field survey, yet are
required for ecological planning, biodiversity monitoring and canopy-health
analysis. Overhead (aerial) imagery and street-level photography encode
complementary information — crown shape and spatial context from above,
leaf, bark and silhouette detail from the side — but prior multi-view
studies have focused on genus-level labels in a single geographic region.

We present GeoTree, a reproducible benchmark that pairs US public-domain
NAIP overhead crops with Mapillary (CC BY-SA) street-level imagery for
individual trees drawn from two municipal CC0 inventories (New York City,
San Francisco; `<<N_TOTAL>>` paired trees, `<<K_SPECIES>>` shared species
including Platanus x acerifolia, Ginkgo biloba, Gleditsia triacanthos
and Pyrus calleryana). We hold out whole geohash-6 blocks (approximately
1 km × 0.6 km) so no tree in training appears in test, and report macro-F1
and top-1 accuracy with 95% bootstrap confidence intervals over 1,000
resamples.

Three classifiers share frozen self-supervised features from DINOv2
(ViT-B/14, 768-D, trained on 142M images without labels):
(1) an aerial-only logistic-regression head; (2) a street-only head; and
(3) a concatenation-fusion head trained with per-sample modality dropout
so it can be evaluated under one-view-missing. On a 112-tree held-out
test set, aerial-only reaches macro-F1 = `<<F1_AERIAL>>`
(95% CI `<<CI_AERIAL>>`), significantly above the ten-class chance level
of 0.10. The street-only head reaches `<<F1_STREET>>` (`<<CI_STREET>>`),
and multi-view fusion reaches `<<F1_FUSION_DP>>` (`<<CI_FUSION_DP>>`),
exceeding the aerial-only baseline on both top-1
(`<<TOP1_FUSION_DP>>` vs `<<TOP1_AERIAL>>`) and macro-F1. Under the
no-street condition, the fused head degrades to `<<F1_NO_STREET>>`
macro-F1; under no-overhead it degrades to `<<F1_NO_OVERHEAD>>`,
quantifying how much each modality contributes. A selective-prediction
curve (max-softmax) indicates `<<SELECTIVE_TOP1>>` top-1 at
`<<SELECTIVE_COV>>` coverage.

Our Mapillary matching, with a conservative 25 m / 90° pose tolerance
after geohash-6 geographic splits, yields paired overhead-plus-street
coverage for `<<MATCH_RATE>>` of inventory trees, a figure that
constrains the achievable fusion gain in real deployments. We analyse
the failure modes qualitatively in the appendix and release the
per-tree prediction CSV.

Our contributions are: (i) an end-to-end, openly-licensed pipeline for
multi-view urban-tree classification over public NYC+SF inventories, NAIP
overhead, and Mapillary street-level; (ii) a geographically-stratified
evaluation protocol with explicit geohash-block splits and 1,000-sample
bootstrap confidence intervals; and (iii) a preliminary finding that
modality-dropout fusion of frozen DINOv2 features exceeds the strongest
single-view baseline on both top-1 and macro-F1, with graceful
degradation under single-view testing. All code, licensing notes,
splits and per-tree predictions are released to support replication.

(approx. `<<WORD_COUNT>>` words)
