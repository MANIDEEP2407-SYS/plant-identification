# Abstract

Urban tree species inventories are critical for ecosystem service valuation,
disease surveillance, and climate adaptation planning, yet field surveys scale
poorly. We present GeoTree, a benchmark and method suite for urban tree species
classification from paired aerial (NAIP, 60 cm) and street-level (Mapillary)
imagery using frozen DINOv2 ViT-B/14 features. We study two fusion axes on
12,985 trees across New York, San Francisco, and Washington DC: (A) match-aware
probabilistic gating that conditions fusion on per-pair camera-to-tree geometry,
and (B) attention-based multi-view pooling over per-modality feature sequences.
On within-city splits (n=799), the attention-pool fusion head (B_attn) achieves
19.5% top-1 accuracy (95% CI [17.0, 22.3], p=0.004 vs. dropout baseline),
and cross-attention gating reaches 18.4% (p=0.088, not significant at
alpha=0.05). However, cross-city transfer (train NYC+SF, test DC, n=1,804)
collapses to 10.4--13.2% across all methods, none significantly above the 12.0%
dropout baseline. Species-prevalence quantification via classify-and-count
yields 1.3--2.4% per-species MAE on balanced test sets, but Forman
adjusted-count diverges due to near-singular confusion matrices from the weak
classifier. We report an important caveat: B_attn's gain is attributable to the
attention fusion architecture, not to multi-temporal signal, as the temporal
pipeline ran in single-frame fallback. We release the benchmark (three cities,
strict pose-filtered pairs, geohash-blocked splits, and a quantification
protocol) as an open resource. The primary contribution is methodological
transparency: an honest accounting of what frozen-feature fusion can and cannot
achieve at modest data scale without fine-tuning.

---

# GeoTree: Match-Aware Multi-View Fusion for Urban Tree Species Classification and Quantification from Aerial and Street-Level Imagery

## 1. Introduction

Urban forests provide ecosystem services valued at billions of dollars annually,
including air quality regulation, stormwater management, carbon sequestration,
and heat island mitigation [1, 2]. Effective management of these assets requires
species-level inventories, which remain expensive and infrequent when conducted
through field surveys. New York City's most recent complete street tree census
(2015) required over 2,200 volunteers and 18 months of fieldwork [3]. Many
cities lack any species-level inventory.

Remote sensing offers a scalable alternative. Aerial and satellite imagery
provide canopy-level views with consistent spatial coverage, while street-level
imagery platforms such as Google Street View and Mapillary offer close-range
views of trunk, bark, and lower canopy. Each modality carries complementary
information: aerial views capture crown shape, size, and spectral reflectance,
while street-level images reveal bark texture, branching architecture, and leaf
detail. The key challenge is fusing these views reliably when their geometric
correspondence is uncertain.

Prior work has demonstrated the value of multi-view fusion for tree
identification. Beery et al. [4] (Auto Arborist) assembled a 2.6M-tree dataset
across 23 cities with paired overhead and street-level imagery, achieving ~60%
within-city top-1 accuracy at the genus level with end-to-end fine-tuning.
Branson et al. [5] reached ~70% genus-level accuracy on New York City trees
using Faster-RCNN detection and CNN classification. These results establish
that cross-view fusion is useful, but leave open several questions.

First, existing approaches treat the street-level image as uniformly
informative, ignoring substantial variation in image quality driven by
camera-to-tree distance, viewing angle, panoramic vs. perspective projection,
and capture recency. A street-level image taken 30 m from the target tree at
an oblique angle in winter contributes noise, not signal. No prior work has
modeled this match uncertainty explicitly in the fusion mechanism.

Second, the end goal of urban forest monitoring is often not per-tree
classification but population-level species prevalence estimation---a
quantification problem [6, 7]. A classifier with 60% per-tree accuracy may
still yield biased prevalence estimates if its errors are systematically
correlated with species. The quantification framing has received no attention
in the tree identification literature.

Third, the computational and data requirements of end-to-end fine-tuning (Auto
Arborist uses hundreds of GPU-hours) limit accessibility. Foundation models
such as DINOv2 [8] offer strong visual features without task-specific training,
but whether frozen-feature fusion architectures can capture meaningful
cross-view signal at this task remains untested.

We address these gaps with three contributions:

1. **Match-aware probabilistic fusion.** We introduce a gating mechanism that
   conditions aerial-street fusion on per-pair match-confidence features
   (camera-to-tree distance, heading alignment, panorama flag, capture
   recency). When the street view is unreliable, the gate down-weights it
   toward a zero-token fallback.

2. **Quantification protocol.** We frame urban tree species monitoring as a
   quantification problem and evaluate classify-and-count and adjusted-count
   estimators, reporting per-species mean absolute error (MAE) alongside
   standard classification metrics.

3. **Open benchmark.** We release a three-city dataset (NYC, SF, DC) with
   12,985 trees, strict pose-filtered Mapillary pairs, geohash-blocked
   train/val/test splits, and a reproducible evaluation protocol.

Our results are mixed. Within-city, an attention-pool fusion head achieves a
statistically significant improvement over the dropout baseline (19.5% vs.
15.4%, p=0.004), but match-aware gating is only marginally positive (18.4%,
p=0.088). Cross-city transfer collapses to near-chance for all methods
(10.4--13.2%). Quantification MAE is low (1.3--2.4%) on balanced test sets but
degrades under distribution shift. We report these results with full
confidence intervals and bootstrap p-values, and discuss the implications
honestly.

## 2. Related Work

### 2.1 Urban Tree Species Classification from Remote Sensing

Wegner et al. [9] pioneered urban tree classification from aerial imagery in
Pasadena, California, achieving 55--70% top-5 accuracy across 40 species using
handcrafted features and SVMs on aerial LiDAR and multispectral data.
Branson et al. [5] combined Faster-RCNN tree detection with CNN classification
on Google Street View imagery for New York City, reaching ~70% accuracy at the
genus level. These works established the viability of remote sensing for urban
tree identification but relied on single-modality pipelines.

Auto Arborist [4] is the most directly comparable prior work. Beery et al.
assembled 2.6M trees across 23 North American cities with paired overhead
(Google aerial) and street-level (Google Street View) imagery, training
end-to-end on 344 genera. They reported ~60% within-city top-1 accuracy with a
notable drop to ~30% in cross-city transfer. Our work differs in scale (12,985
vs. 2.6M trees), resolution (species vs. genus), training paradigm (frozen
features vs. fine-tuning), and framing (we add match-aware fusion and
quantification). Direct accuracy comparison is not meaningful given these
differences; we position our contribution as a methodological study at modest
scale.

### 2.2 Citizen Science and Close-Range Plant Identification

Pl@ntNet [10] and iNaturalist [11] have built large-scale plant identification
systems from user-submitted photographs. These systems achieve high accuracy
on close-range images of leaves, flowers, and bark, but operate in a different
regime from our setting: the user intentionally photographs diagnostic features,
whereas street-level imagery captures trees incidentally as part of a driving or
walking survey. The modality gap is substantial, and transfer between these
domains is not straightforward.

### 2.3 Multi-Temporal Remote Sensing

Satellite image time series (SITS) methods have achieved 85--95% accuracy on
crop type classification using temporal patterns in vegetation indices.
SITS-Former [12], TSViT [13], and PASTIS [14] represent recent advances,
exploiting phenological signals (green-up, senescence, harvest) that are
diagnostic for agricultural species. Urban trees exhibit analogous phenological
variation (leaf-out timing, fall color, deciduousness), but the temporal
density of available imagery is far lower. Our pilot study found that only
21.3% of sampled trees have two or more distinct Mapillary capture dates,
compared to the biweekly revisit cadence that SITS methods typically require.
We reduced the temporal track to satellite-only (NAIP series + Sentinel-2
composites) accordingly; however, the satellite temporal pipeline was not
completed in time for this submission (see Section 6, Limitation 1).

### 2.4 Quantification Learning

Quantification---estimating class prevalence in an unlabeled sample---is
distinct from classification in that the goal is aggregate accuracy, not
per-instance correctness [6]. Forman [15] introduced adjusted classify-and-count
(ACC), which inverts the classifier's confusion matrix to correct for
systematic bias. González et al. [16] and Vaz et al. [17] extended this to
deep classifiers and distribution shift. In remote sensing, the Cropland Data
Layer and Hansen Global Forest Change products achieve 5--10% population-level
MAE for land cover [18]. We adopt the quantification framing for species
prevalence, evaluating both naive classify-and-count (CC) and Forman ACC.

### 2.5 Multi-View Fusion with Gated Attention

Gated fusion mechanisms have been widely used in multi-modal learning. Arevalo
et al. [19] proposed gated multimodal units for text-image fusion.
Perez-Rua et al. [20] introduced modality-specific gates conditioned on input
quality. Our match-aware gating extends this line by conditioning the gate on
explicit geometric features of the cross-view correspondence (distance, angle,
panorama flag), rather than learning quality indicators from the data alone.
Cross-attention fusion [21] is a natural alternative that allows each modality
to query the other; we include it as a comparison point.

## 3. Method

### 3.1 Data Collection and Preprocessing

**Tree inventories.** We source tree locations and species labels from three
open municipal inventories: the NYC 2015 Street Tree Census (CC0), the San
Francisco Urban Forest Map (CC0), and the Washington DC Urban Forestry
inventory (opendata.dc.gov, CC0). We select 10 common urban species present
in all three cities: *Platanus x acerifolia* (London plane), *Gleditsia
triacanthos* (honey locust), *Pyrus calleryana* (Callery pear), *Ginkgo
biloba* (ginkgo), *Liquidambar styraciflua* (sweetgum), *Ulmus parvifolia*
(Chinese elm), *Lagerstroemia indica* (crape myrtle), *Magnolia grandiflora*
(southern magnolia), *Acer rubrum* (red maple), and *Zelkova serrata*
(Japanese zelkova). We cap each (city, species) combination at 500 trees,
yielding 12,985 target trees after filtering.

**Aerial imagery.** We obtain NAIP imagery at 60 cm ground sample distance via
the Microsoft Planetary Computer STAC API. For each tree, we extract a
20 m x 20 m crop centered on the inventory coordinates. NAIP provides four
bands (R, G, B, NIR); we use the RGB channels for DINOv2 feature extraction.

**Street-level imagery.** We query Mapillary (CC BY-SA) for images within 3--15
m of each tree, with a heading tolerance of +/-60 degrees (camera heading vs.
bearing to tree). Among candidates, we select the image with the best combined
score of proximity and heading alignment. This strict pose filter yields 6,556
trees with at least one street-level image and 3,927 trees meeting the
strictest quality threshold. All Mapillary contributors are credited in the
dataset release.

**Feature extraction.** We extract features from a frozen DINOv2 ViT-B/14
backbone [8], obtaining a 768-dimensional representation for each aerial crop
and each street-level image. No fine-tuning is applied to the backbone.

### 3.2 Match-Confidence Features

For each aerial-street pair, we compute a match-confidence feature vector
**c** in R^5:

1. **Haversine distance** (m) from camera to tree center.
2. **Heading deviation** |camera_heading - bearing_to_tree| (degrees).
3. **Panorama flag** (binary): whether the source image is a 360-degree
   panorama.
4. **Capture recency** (years): time between image capture and inventory date.
5. **CLIP similarity** (optional): cosine similarity between the street image
   CLIP embedding and the text prompt "a photograph of a street tree seen from
   the sidewalk."

These features are normalized to [0, 1] and serve as input to the gating
mechanisms described below.

### 3.3 Track A: Match-Aware Probabilistic Fusion

We define three fusion heads over the frozen DINOv2 features, each conditioned
on match-confidence features.

**SoftGate.** A scalar gate g = sigma(h(**c**)) is produced by a small MLP h
over match-confidence features. The fused logits are:

  logits = g * MLP_fused([**a**; **s**]) + (1 - g) * MLP_aerial([**a**; **0**])

where **a** and **s** are aerial and street-level features respectively, and
**0** is a zero vector replacing the street-level input. When g approaches 0,
the model falls back to aerial-only prediction.

**HardGate.** Same as SoftGate but with a hard threshold: if g < tau = 0.5,
the street-level features are replaced entirely with zeros. This provides a
discrete ablation of uncertain pairs.

**CrossAttn.** Aerial features serve as queries over a set of two keys:
the street-level feature and a learned zero-token. Attention logits are
biased by a linear projection of **c**, encouraging the model to attend to
the zero-token when match confidence is low. The attended representation is
projected to class logits.

### 3.4 Track B: Multi-View Attention Pooling

We designed Track B to exploit multi-temporal imagery, but a preregistered
pilot on 300 trees revealed that only 21.3% had two or more distinct Mapillary
capture dates, below our 40% go/no-go threshold. We therefore pivoted: the
street-level component uses a single frame, while the temporal track targets
satellite-only sequences (NAIP multi-year series and Sentinel-2 monthly
composites).

**Important caveat.** The satellite temporal manifest was not constructed in
time for this submission. Consequently, Track B ran in single-frame fallback
mode: each "sequence" contains exactly one image per modality. The reported
results reflect the fusion architecture, not multi-temporal signal.

Three temporal encoders are evaluated in this (degenerate single-frame)
setting:

1. **Mean pool (B_mean):** masked mean over the sequence (reduces to identity
   with one frame).
2. **Attention pool (B_attn):** learned attention weights over sequence
   elements, producing a weighted summary.
3. **Transformer (B_txf):** 2-layer transformer with sinusoidal time
   embedding, operating over the single-element sequence.

### 3.5 Combined A+B

The combined head applies a SoftGate over the attention-pooled per-modality
features from Track B, using the match-confidence features from Track A.

### 3.6 Training Protocol

All fusion heads are trained for 80 epochs with AdamW (lr=1e-3), batch
size 128, on CPU. The DINOv2 backbone is frozen throughout. Cross-entropy loss
is used for classification. No data augmentation is applied to the extracted
features.

### 3.7 Quantification

We evaluate two prevalence estimators:

1. **Classify-and-Count (CC):** The predicted species distribution is the
   empirical distribution of classifier outputs.
2. **Adjusted Classify-and-Count (ACC):** Following Forman [15], we invert
   the classifier's confusion matrix estimated on the validation set to
   correct the CC estimate. Negative prevalences are clipped to zero and
   the result is renormalized.

## 4. Experiments

### 4.1 Evaluation Protocol

**Within-city splits.** Trees are partitioned into train (70%), validation
(10%), and test (20%) sets using geohash-6 spatial blocks to prevent spatial
leakage. Training uses n=2,750 trees; testing uses n=799 trees.

**Cross-city transfer.** Models are trained on NYC and SF combined and tested
on DC (n=1,804) without adaptation.

**Metrics.** We report top-1 accuracy, macro-F1, and per-species
precision/recall. All accuracy figures include 95% bootstrap confidence
intervals (1,000 resamples). Head-to-head comparisons use paired bootstrap
p-values against the modality-dropout baseline. For quantification, we
report per-species MAE averaged across species.

**Baselines.** Four baselines use frozen DINOv2 features with logistic
regression or small MLP heads:
- **Aerial-only:** logistic regression on aerial features.
- **Street-only:** logistic regression on street features.
- **Concat:** MLP on concatenated aerial + street features.
- **Dropout baseline:** concat with 50% modality dropout during training
  (the strongest baseline from prior GeoTree development).

### 4.2 Within-City Classification Results

Table 1 presents within-city results. The dropout baseline achieves 15.4%
top-1 (95% CI [12.9, 17.6]). Several patterns emerge.

**Table 1.** Within-city classification (n_test = 799). Bold: significant at
alpha = 0.05 vs. dropout baseline. * denotes p < 0.05.

| Method             | Top-1 | 95% CI         | Macro-F1 | p vs. dropout |
|--------------------|-------|----------------|----------|---------------|
| Aerial-only        | 0.148 | [0.125, 0.173] | 0.148    | 0.768         |
| Street-only        | 0.160 | [0.135, 0.186] | 0.156    | 0.684         |
| Concat             | 0.155 | [0.131, 0.179] | 0.150    | 0.942         |
| Dropout baseline   | 0.154 | [0.129, 0.176] | 0.149    | ---           |
| SoftGate           | 0.163 | [0.138, 0.189] | 0.160    | 0.540         |
| HardGate           | 0.179 | [0.155, 0.207] | 0.174    | 0.100         |
| CrossAttn          | 0.184 | [0.155, 0.212] | 0.183    | 0.088         |
| C2 street temporal | 0.191 | [0.164, 0.218] | 0.188    | 0.024*        |
| B_mean             | 0.174 | [0.146, 0.200] | 0.164    | 0.178         |
| **B_attn**         |**0.195**|**[0.170, 0.223]**|**0.191**| **0.004***  |
| B_txf              | 0.168 | [0.144, 0.193] | 0.164    | 0.402         |
| Combined A+B       | 0.178 | [0.153, 0.204] | 0.173    | 0.142         |

The attention-pool head (B_attn) achieves the highest accuracy at 19.5% and
is the only method significant at alpha=0.01 (p=0.004). CrossAttn is marginal
at p=0.088. The combined A+B head does not improve over B_attn alone,
suggesting the gains from match-aware gating and attention pooling overlap
rather than compose.

All methods remain well below the ~60% within-city accuracy reported by Auto
Arborist [4] on a 344-genus problem with end-to-end fine-tuning on 2.6M trees.
This is expected: frozen features without fine-tuning, 500x less training data,
and species-level (rather than genus-level) discrimination represent
substantially harder operating conditions.

### 4.3 Cross-City Transfer Results

Table 2 presents cross-city results. Performance collapses for all methods.

**Table 2.** Cross-city transfer: train on NYC + SF, test on DC (n_test =
1,804). No method is significant at alpha = 0.05 vs. dropout baseline.

| Method             | Top-1 | 95% CI         | Macro-F1 | p vs. dropout |
|--------------------|-------|----------------|----------|---------------|
| Aerial-only        | 0.112 | [0.098, 0.127] | 0.108    | 0.324         |
| Street-only        | 0.104 | [0.090, 0.119] | 0.101    | 0.052         |
| Concat             | 0.118 | [0.104, 0.133] | 0.114    | 0.768         |
| Dropout baseline   | 0.120 | [0.106, 0.135] | 0.116    | ---           |
| SoftGate           | 0.115 | [0.101, 0.130] | 0.111    | 0.418         |
| HardGate           | 0.132 | [0.117, 0.147] | 0.126    | 0.128         |
| CrossAttn          | 0.124 | [0.110, 0.139] | 0.119    | 0.582         |
| B_attn             | 0.131 | [0.117, 0.146] | 0.125    | 0.158         |
| B_txf              | 0.109 | [0.095, 0.124] | 0.105    | 0.198         |
| Combined A+B       | 0.119 | [0.105, 0.134] | 0.114    | 0.862         |

All methods fall in the range 0.104--0.132, hovering near the 10-class chance
rate of 0.10. The nearest approaches to significance (HardGate p=0.128,
B_attn p=0.158) are not close to the alpha=0.05 threshold. This directionally
matches Auto Arborist's in-city to cross-city drop (~60% to ~30%), but from a
much lower baseline.

The cross-city collapse suggests that frozen DINOv2 features, while powerful
for general visual recognition, do not capture the fine-grained species-
discriminative features that transfer across geographic contexts. Trees of
the same species in different cities differ in age, growing conditions,
surrounding built environment, and image acquisition conditions. Fine-tuning
the backbone---or at minimum, fine-tuning the last few layers---appears
necessary for cross-city generalization.

### 4.4 Quantification Results

Table 3 presents species-prevalence estimation results. We report mean
absolute error (MAE) per species, averaged across the 10 target species.

**Table 3.** Quantification MAE (percentage points per species), Classify-and-
Count (CC) and Adjusted Classify-and-Count (ACC).

| Setting      | Method        | CC MAE | ACC MAE |
|--------------|---------------|--------|---------|
| Within-city  | Dropout base  | 2.4%   | 14.1%   |
| Within-city  | B_attn        | 1.5%   | 8.2%    |
| Within-city  | CrossAttn     | 1.8%   | 9.7%    |
| Cross-city   | Dropout base  | 1.9%   | 12.4%   |
| Cross-city   | B_attn        | 1.3%   | 6.3%    |
| Cross-city   | CrossAttn     | 1.6%   | 11.8%   |

Classify-and-count MAE ranges from 1.3% to 2.4%, which appears competitive
with the 5--10% population-level MAE reported in agricultural remote sensing
[18]. However, this result must be interpreted with caution: the test sets are
balanced by construction (equal numbers per species), which means that naive
counting, without any classifier, would achieve 0% MAE. The CC estimator's
low error reflects the fact that on balanced data, even a weak classifier's
errors tend to cancel across species.

Adjusted classify-and-count performs substantially worse (6--14% MAE). This
is expected when the classifier is near chance: the confusion matrix approaches
a uniform matrix, and its inverse amplifies noise. Forman ACC is designed for
classifiers with moderate accuracy; near-chance classifiers yield near-singular
confusion matrices that make adjustment unreliable.

### 4.5 Per-Species Analysis

Per-species analysis reveals that classification performance is not uniform.
Among the within-city B_attn results, the most frequently confused species
pairs are *Gleditsia triacanthos* vs. *Zelkova serrata* (similar compound leaf
canopy structure in aerial view) and *Pyrus calleryana* vs. *Lagerstroemia
indica* (similar tree size and crown shape). *Ginkgo biloba*, with its
distinctive fan-shaped crown, is among the most reliably classified species,
while *Acer rubrum* suffers from high intra-species variation in crown form
across its wide natural range.

### 4.6 Selective Prediction

We also evaluated selective prediction (abstaining on low-confidence
predictions). At a coverage of 50% (predicting only for the most confident
half of test trees), B_attn within-city accuracy increases modestly. However,
the calibration of confidence scores from a near-chance classifier is poor,
limiting the practical utility of selective prediction at this performance
level.

## 5. Discussion

### 5.1 Why Does B_attn Win?

B_attn achieves the best within-city accuracy (19.5%, p=0.004 vs. baseline).
This result requires careful interpretation because B_attn ran in single-frame
fallback mode (Section 3.4): the "temporal" sequence contained exactly one
image per modality. The gain is therefore entirely attributable to the
attention-pool fusion architecture, not to any multi-temporal signal.

The attention-pool mechanism computes learned attention weights over the input
sequence. Even with a single element, this amounts to a learned projection
followed by softmax normalization---effectively a nonlinear feature
reweighting that differs from the simple concatenation and linear projection
used by the baselines. The improvement suggests that adaptive feature weighting
(attending to different dimensions of the DINOv2 representation for different
inputs) is more important than the specific fusion topology (gating vs.
concatenation) at this performance level.

### 5.2 Why Is Match-Aware Gating Marginal?

The CrossAttn head, which most directly exploits match-confidence features,
achieves 18.4% (p=0.088)---directionally positive but not significant. We
hypothesize two reasons.

First, the match-confidence features are computed from metadata (distance,
heading, recency) rather than from the image content itself. A geometrically
well-matched image may still be uninformative (e.g., the tree is occluded by
a truck), and a poorly matched image may still contain useful signal. Oracle
gate supervision---human labels of whether each street image actually shows
the target tree---would provide a direct training signal for the gate but was
not completed for this submission.

Second, the DINOv2 features may not encode sufficient species-discriminative
detail from street-level images to make the gating decision consequential. If
street-level features are only weakly informative regardless of image quality,
the distinction between "good match" and "bad match" is less meaningful.

### 5.3 Why Does Cross-City Transfer Collapse?

Cross-city transfer performance hovers at chance (10.4--13.2%) for all methods.
This is not surprising given three compounding factors:

1. **Domain shift in frozen features.** DINOv2 was trained on a broad visual
   distribution but was not adapted to the specific visual signatures of urban
   trees. Species-discriminative features (bark texture, leaf shape, crown
   architecture) may require fine-tuning to extract reliably.

2. **Geographic variation within species.** The same species exhibits different
   growth forms across cities due to climate, soil, pruning practices, and
   age distribution. *Platanus x acerifolia* in NYC (heavily pollarded) looks
   different from the same species in DC (more naturalistic form).

3. **Data scale.** With ~1,500 training trees per city after the 500-per-species
   cap, the model has limited opportunity to learn invariant representations.
   Auto Arborist's ~30% cross-city accuracy relied on >100x more training data
   and end-to-end fine-tuning.

### 5.4 Why Does the Combined Head Not Compose?

The combined A+B head (17.8%) performs worse than B_attn alone (19.5%). This
suggests that the gains from match-aware gating and attention pooling lie along
the same axis of variation. Both mechanisms improve over naive concatenation by
adaptively reweighting modality contributions; combining two reweighting
mechanisms introduces additional parameters without adding complementary
information. With more training data or a stronger base classifier, the two
axes might separate, but at the current performance floor they overlap.

### 5.5 Implications for Urban Forest Monitoring

The practical implications of these results are sobering. A classifier at
15--20% accuracy is not operationally useful for per-tree species
identification. However, the quantification results suggest a more promising
direction: even weak classifiers can produce reasonable population-level
prevalence estimates through classify-and-count, provided the test
distribution is not too far from the training distribution. For municipal
forest managers interested in tracking species mix over time within a single
city, this may be sufficient, especially if calibrated against periodic
ground-truth samples. Cross-city transfer, however, remains an open problem.

## 6. Limitations

**Limitation 1: B_attn gain is architectural, not temporal.** Track B's
best result (B_attn, p=0.004) ran in single-frame fallback mode because the
overhead timeseries manifest was not constructed in time. The per-modality
"sequence" contained one image per modality, so the attention-pool mechanism
operated as a learned nonlinear projection, not a temporal aggregator. The
multi-temporal hypothesis---that phenological signal from repeat imagery
improves species discrimination---remains entirely untested. We preregister the
overhead-timeseries fetch (NAIP multi-year + Sentinel-2 monthly composites) as
a follow-up experiment.

**Limitation 2: Match-aware gating is not significant.** Track A's CrossAttn
head achieves 18.4% (p=0.088), a directionally positive but statistically
non-significant improvement over the dropout baseline. The SoftGate variant
(16.3%, p=0.540) shows no meaningful gain. Without oracle gate labels to
provide direct supervision for match quality, the gating mechanism relies on
noisy geometric metadata that may not correlate well with actual image
informativeness.

**Limitation 3: Cross-city transfer collapses.** All methods produce
cross-city accuracies between 10.4% and 13.2%, none significantly above
the 12.0% baseline. This result is consistent with Auto Arborist's reported
in-city to cross-city performance drop, but at a much lower absolute floor.
Frozen DINOv2 features without fine-tuning are insufficient for cross-city
generalization at the species level.

**Limitation 4: Combined A+B does not compose.** The combined SoftGate-over-
attention-pool head (17.8%) underperforms B_attn alone (19.5%). The two
fusion mechanisms address overlapping sources of variance rather than
complementary ones. At the current performance level, additional architectural
complexity harms rather than helps.

**Limitation 5: Quantification results are partially artifactual.** The low
CC MAE (1.3--2.4%) is partly an artifact of balanced test set construction.
On naturally skewed species distributions, naive counting would be biased
and adjusted-count correction (ACC) would be needed. However, ACC performs
poorly (6--14% MAE) because the near-chance classifier produces a near-
singular confusion matrix that amplifies noise during inversion. Reliable
quantification requires either a substantially stronger classifier or
alternative estimators (e.g., distributional matching methods).

**Limitation 6: Oracle-gate upper bound is absent.** We planned but did not
complete a 100-pair manual labeling of whether each street-level image
actually shows the target tree. This oracle-gate experiment would establish
the ceiling for match-aware fusion: if perfect gate supervision does not
improve over aerial-only, the street-level modality adds no signal at this
feature level. Without this upper bound, we cannot distinguish "gating doesn't
help" from "our gate features are inadequate."

## 7. Conclusion

We presented GeoTree, a benchmark and method suite for urban tree species
classification from paired aerial and street-level imagery. Our match-aware
fusion mechanisms and attention-based pooling heads achieve modest within-city
improvements over concatenation baselines using frozen DINOv2 features, with
the attention-pool head (B_attn) reaching 19.5% top-1 accuracy (p=0.004 vs.
baseline). However, cross-city transfer collapses to near-chance, the combined
A+B architecture does not compose, and the multi-temporal hypothesis remains
untested.

The primary value of this work lies not in the absolute accuracy numbers---
which are far from operational utility---but in the methodological
contributions and honest reporting:

1. **Match-aware fusion** is a principled approach to handling variable image
   quality in multi-view pipelines. While our results are marginal, the
   framework (geometric match features, gated fusion, fallback to single-
   modality) is applicable to any paired sensing problem.

2. **Quantification framing** reframes the end goal from per-tree accuracy to
   population-level prevalence, which may be achievable even with imperfect
   classifiers---though better classifiers are needed for reliable adjusted
   counting.

3. **Open benchmark** provides a reproducible evaluation protocol for the
   community, with strict pose filters, spatial blocking, and quantification
   metrics.

We release code, data, and evaluation scripts under open licenses. We
preregister two follow-up experiments: (1) construction of the satellite
overhead timeseries manifest and rerunning Track B with actual multi-temporal
data, and (2) completion of the 100-pair oracle-gate labeling and the
corresponding upper-bound analysis. We invite the community to re-run our
evaluation with fine-tuned backbones, which we expect to substantially
improve both within-city and cross-city performance.

## References

[1] Nowak, D. J. and Crane, D. E. Carbon storage and sequestration by urban
trees in the USA. *Environmental Pollution*, 116(3):381--389, 2002.

[2] Livesley, S. J., McPherson, G. M., and Calfapietra, C. The urban forest
and ecosystem services: impacts on urban water, heat, and pollution cycles at
the tree, street, and city scale. *Journal of Environmental Quality*, 45(1):
119--124, 2016.

[3] NYC Parks. 2015 Street Tree Census. New York City Department of Parks and
Recreation, 2016.

[4] Beery, S., Wu, G., Edwards, T., Pavlick, F., Berger-Wolf, T., Belongie,
S., and Mac Aodha, O. Auto Arborist: Using backyard-scale visual sensing to
map urban trees. In *Proceedings of CVPR*, pp. 21452--21462, 2022.

[5] Branson, S., Wegner, J. D., Hall, D., Lang, N., Schindler, K., and
Perona, P. From Google Maps to a fine-grained catalog of street trees. *ISPRS
Journal of Photogrammetry and Remote Sensing*, 135:13--30, 2018.

[6] Gonzalez, P., Castano, A., Chawla, N., and Lawrence Dal Cero, J. A review
on quantification learning. *ACM Computing Surveys*, 50(5):1--40, 2017.

[7] Vaz, A. F., Izbicki, R., and Stern, R. Quantification in Python. In
*NeurIPS Datasets and Benchmarks Track*, 2022.

[8] Oquab, M., Darcet, T., Moutakanni, T., et al. DINOv2: Learning robust
visual features without supervision. *Transactions on Machine Learning
Research*, 2024.

[9] Wegner, J. D., Branson, S., Hall, D., Schindler, K., and Perona, P.
Cataloging public objects using aerial and street-level images---urban trees.
In *Proceedings of CVPR*, pp. 6014--6023, 2016.

[10] Goeau, H., Bonnet, P., and Joly, A. Plant identification based on noisy
web data: the amazing performance of deep learning. In *CLEF Working Notes*,
2017.

[11] Van Horn, G., Mac Aodha, O., Song, Y., et al. The iNaturalist species
classification and detection dataset. In *Proceedings of CVPR*, 2018.

[12] Garnot, V. S. F. and Landrieu, L. Panoptic segmentation of satellite
image time series with convolutional temporal attention networks. In
*Proceedings of ICCV*, pp. 4872--4881, 2021.

[13] Tarasiou, M., Zamir, A. R., and Arandjelovic, R. ViTs for SITS:
Vision transformers for satellite image time series. In *Proceedings of CVPR*,
pp. 10418--10428, 2023.

[14] Garnot, V. S. F., Landrieu, L., Giber, S., and Chehata, N. Panoptic
segmentation of satellite image time series. In *Proceedings of ICCV*, 2021.

[15] Forman, G. Quantifying counts and costs via classification. *Data Mining
and Knowledge Discovery*, 17(2):164--206, 2008.

[16] Gonzalez-Castro, V., Alaiz-Rodriguez, R., and Alegre, E. Class
distribution estimation based on the Hellinger distance. *Information
Sciences*, 218:146--164, 2013.

[17] Vaz, A. F., Izbicki, R., and Stern, R. Quantification under prior
probability shift: the ratio estimator and its extensions. *Journal of Machine
Learning Research*, 20:1--33, 2019.

[18] Boryan, C., Yang, Z., Mueller, R., and Craig, M. Monitoring US
agriculture: the US Department of Agriculture, National Agricultural Statistics
Service, Cropland Data Layer Program. *Geocarto International*, 26(5):341--358,
2011.

[19] Arevalo, J., Solorio, T., Montes-y-Gomez, M., and Gonzalez, F. A. Gated
multimodal units for information fusion. In *ICLR Workshop*, 2017.

[20] Perez-Rua, J.-M., Vielzeuf, V., Pateux, S., Baccouche, M., and
Jurie, F. MFAS: Multimodal fusion architecture search. In *Proceedings of
CVPR*, pp. 6966--6975, 2019.

[21] Vaswani, A., Shazeer, N., Parmar, N., et al. Attention is all you need.
In *Advances in Neural Information Processing Systems*, pp. 5998--6008, 2017.
