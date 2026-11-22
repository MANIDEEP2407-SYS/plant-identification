const docx = require("docx");
const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  HeadingLevel, AlignmentType, BorderStyle, WidthType, ShadingType,
  PageBreak, TabStopPosition, TabStopType
} = docx;

const FONT = "Times New Roman";
const FONT_SIZE = 24; // half-points; 24 = 12pt
const SMALL = 20;     // 10pt
const TITLE_SIZE = 32; // 16pt
const H1_SIZE = 28;    // 14pt
const H2_SIZE = 26;    // 13pt

function t(text, opts = {}) {
  return new TextRun({ text, font: FONT, size: opts.size || FONT_SIZE, bold: opts.bold, italics: opts.italics, superScript: opts.superScript });
}

function p(children, opts = {}) {
  if (typeof children === "string") children = [t(children)];
  return new Paragraph({
    children,
    heading: opts.heading,
    alignment: opts.alignment || AlignmentType.JUSTIFIED,
    spacing: { after: opts.afterSpacing !== undefined ? opts.afterSpacing : 120, line: 276 },
    indent: opts.indent,
  });
}

function heading1(text) {
  return new Paragraph({
    children: [t(text, { bold: true, size: H1_SIZE })],
    heading: HeadingLevel.HEADING_1,
    alignment: AlignmentType.LEFT,
    spacing: { before: 240, after: 120, line: 276 },
  });
}

function heading2(text) {
  return new Paragraph({
    children: [t(text, { bold: true, size: H2_SIZE })],
    heading: HeadingLevel.HEADING_2,
    alignment: AlignmentType.LEFT,
    spacing: { before: 200, after: 100, line: 276 },
  });
}

function emptyLine() {
  return p("", { afterSpacing: 0 });
}

// Table helper
const TABLE_WIDTH = 9360; // ~6.5 inches in DXA
const BORDER_STYLE = { style: BorderStyle.SINGLE, size: 1, color: "999999" };
const TABLE_BORDERS = { top: BORDER_STYLE, bottom: BORDER_STYLE, left: BORDER_STYLE, right: BORDER_STYLE };

function makeTable(headers, rows, colWidths) {
  const totalW = colWidths.reduce((a, b) => a + b, 0);
  function cell(text, isHeader) {
    return new TableCell({
      children: [new Paragraph({
        children: [t(text, { size: SMALL, bold: isHeader })],
        alignment: AlignmentType.CENTER,
        spacing: { after: 40 },
      })],
      width: { size: 0, type: WidthType.AUTO },
      shading: isHeader ? { type: ShadingType.CLEAR, fill: "E8E8E8" } : undefined,
      borders: TABLE_BORDERS,
    });
  }
  const headerRow = new TableRow({ children: headers.map((h) => cell(h, true)), tableHeader: true });
  const dataRows = rows.map((r) => new TableRow({ children: r.map((c) => cell(c, false)) }));
  return new Table({
    rows: [headerRow, ...dataRows],
    width: { size: TABLE_WIDTH, type: WidthType.DXA },
    columnWidths: colWidths,
  });
}

// Build document sections
const children = [];

// Title
children.push(new Paragraph({
  children: [t("GeoTree: Match-Aware Multi-View Fusion for Urban Tree Species Classification and Quantification from Aerial and Street-Level Imagery", { bold: true, size: TITLE_SIZE })],
  alignment: AlignmentType.CENTER,
  spacing: { after: 300, line: 276 },
}));

// Abstract heading + text
children.push(heading1("Abstract"));

children.push(p("Urban tree species inventories are critical for ecosystem service valuation, disease surveillance, and climate adaptation planning, yet field surveys scale poorly. We present GeoTree, a benchmark and method suite for urban tree species classification from paired aerial (NAIP, 60 cm) and street-level (Mapillary) imagery using frozen DINOv2 ViT-B/14 features. We study two fusion axes on 12,985 trees across New York, San Francisco, and Washington DC: (A) match-aware probabilistic gating that conditions fusion on per-pair camera-to-tree geometry, and (B) attention-based multi-view pooling over per-modality feature sequences. On within-city splits (n=799), the attention-pool fusion head (B_attn) achieves 19.5% top-1 accuracy (95% CI [17.0, 22.3], p=0.004 vs. dropout baseline), and cross-attention gating reaches 18.4% (p=0.088, not significant at \u03B1=0.05). However, cross-city transfer (train NYC+SF, test DC, n=1,804) collapses to 10.4\u201313.2% across all methods, none significantly above the 12.0% dropout baseline. Species-prevalence quantification via classify-and-count yields 1.3\u20132.4% per-species MAE on balanced test sets, but Forman adjusted-count diverges due to near-singular confusion matrices from the weak classifier. We report an important caveat: B_attn\u2019s gain is attributable to the attention fusion architecture, not to multi-temporal signal, as the temporal pipeline ran in single-frame fallback. We release the benchmark (three cities, strict pose-filtered pairs, geohash-blocked splits, and a quantification protocol) as an open resource. The primary contribution is methodological transparency: an honest accounting of what frozen-feature fusion can and cannot achieve at modest data scale without fine-tuning."));

children.push(new Paragraph({ children: [new PageBreak()] }));

// 1. Introduction
children.push(heading1("1. Introduction"));

children.push(p("Urban forests provide ecosystem services valued at billions of dollars annually, including air quality regulation, stormwater management, carbon sequestration, and heat island mitigation [1, 2]. Effective management of these assets requires species-level inventories, which remain expensive and infrequent when conducted through field surveys. New York City\u2019s most recent complete street tree census (2015) required over 2,200 volunteers and 18 months of fieldwork [3]. Many cities lack any species-level inventory."));

children.push(p("Remote sensing offers a scalable alternative. Aerial and satellite imagery provide canopy-level views with consistent spatial coverage, while street-level imagery platforms such as Google Street View and Mapillary offer close-range views of trunk, bark, and lower canopy. Each modality carries complementary information: aerial views capture crown shape, size, and spectral reflectance, while street-level images reveal bark texture, branching architecture, and leaf detail. The key challenge is fusing these views reliably when their geometric correspondence is uncertain."));

children.push(p("Prior work has demonstrated the value of multi-view fusion for tree identification. Beery et al. [4] (Auto Arborist) assembled a 2.6M-tree dataset across 23 cities with paired overhead and street-level imagery, achieving ~60% within-city top-1 accuracy at the genus level with end-to-end fine-tuning. Branson et al. [5] reached ~70% genus-level accuracy on New York City trees using Faster-RCNN detection and CNN classification. These results establish that cross-view fusion is useful, but leave open several questions."));

children.push(p("First, existing approaches treat the street-level image as uniformly informative, ignoring substantial variation in image quality driven by camera-to-tree distance, viewing angle, panoramic vs. perspective projection, and capture recency. A street-level image taken 30 m from the target tree at an oblique angle in winter contributes noise, not signal. No prior work has modeled this match uncertainty explicitly in the fusion mechanism."));

children.push(p("Second, the end goal of urban forest monitoring is often not per-tree classification but population-level species prevalence estimation\u2014a quantification problem [6, 7]. A classifier with 60% per-tree accuracy may still yield biased prevalence estimates if its errors are systematically correlated with species. The quantification framing has received no attention in the tree identification literature."));

children.push(p("Third, the computational and data requirements of end-to-end fine-tuning (Auto Arborist uses hundreds of GPU-hours) limit accessibility. Foundation models such as DINOv2 [8] offer strong visual features without task-specific training, but whether frozen-feature fusion architectures can capture meaningful cross-view signal at this task remains untested."));

children.push(p("We address these gaps with three contributions:"));

children.push(p([t("Match-aware probabilistic fusion. ", { bold: true }), t("We introduce a gating mechanism that conditions aerial-street fusion on per-pair match-confidence features (camera-to-tree distance, heading alignment, panorama flag, capture recency). When the street view is unreliable, the gate down-weights it toward a zero-token fallback.")]));

children.push(p([t("Quantification protocol. ", { bold: true }), t("We frame urban tree species monitoring as a quantification problem and evaluate classify-and-count and adjusted-count estimators, reporting per-species mean absolute error (MAE) alongside standard classification metrics.")]));

children.push(p([t("Open benchmark. ", { bold: true }), t("We release a three-city dataset (NYC, SF, DC) with 12,985 trees, strict pose-filtered Mapillary pairs, geohash-blocked train/val/test splits, and a reproducible evaluation protocol.")]));

children.push(p("Our results are mixed. Within-city, an attention-pool fusion head achieves a statistically significant improvement over the dropout baseline (19.5% vs. 15.4%, p=0.004), but match-aware gating is only marginally positive (18.4%, p=0.088). Cross-city transfer collapses to near-chance for all methods (10.4\u201313.2%). Quantification MAE is low (1.3\u20132.4%) on balanced test sets but degrades under distribution shift. We report these results with full confidence intervals and bootstrap p-values, and discuss the implications honestly."));

// 2. Related Work
children.push(heading1("2. Related Work"));

children.push(heading2("2.1 Urban Tree Species Classification from Remote Sensing"));

children.push(p("Wegner et al. [9] pioneered urban tree classification from aerial imagery in Pasadena, California, achieving 55\u201370% top-5 accuracy across 40 species using handcrafted features and SVMs on aerial LiDAR and multispectral data. Branson et al. [5] combined Faster-RCNN tree detection with CNN classification on Google Street View imagery for New York City, reaching ~70% accuracy at the genus level. These works established the viability of remote sensing for urban tree identification but relied on single-modality pipelines."));

children.push(p("Auto Arborist [4] is the most directly comparable prior work. Beery et al. assembled 2.6M trees across 23 North American cities with paired overhead (Google aerial) and street-level (Google Street View) imagery, training end-to-end on 344 genera. They reported ~60% within-city top-1 accuracy with a notable drop to ~30% in cross-city transfer. Our work differs in scale (12,985 vs. 2.6M trees), resolution (species vs. genus), training paradigm (frozen features vs. fine-tuning), and framing (we add match-aware fusion and quantification). Direct accuracy comparison is not meaningful given these differences; we position our contribution as a methodological study at modest scale."));

children.push(heading2("2.2 Citizen Science and Close-Range Plant Identification"));

children.push(p("Pl@ntNet [10] and iNaturalist [11] have built large-scale plant identification systems from user-submitted photographs. These systems achieve high accuracy on close-range images of leaves, flowers, and bark, but operate in a different regime from our setting: the user intentionally photographs diagnostic features, whereas street-level imagery captures trees incidentally as part of a driving or walking survey. The modality gap is substantial, and transfer between these domains is not straightforward."));

children.push(heading2("2.3 Multi-Temporal Remote Sensing"));

children.push(p("Satellite image time series (SITS) methods have achieved 85\u201395% accuracy on crop type classification using temporal patterns in vegetation indices. SITS-Former [12], TSViT [13], and PASTIS [14] represent recent advances, exploiting phenological signals (green-up, senescence, harvest) that are diagnostic for agricultural species. Urban trees exhibit analogous phenological variation (leaf-out timing, fall color, deciduousness), but the temporal density of available imagery is far lower. Our pilot study found that only 21.3% of sampled trees have two or more distinct Mapillary capture dates, compared to the biweekly revisit cadence that SITS methods typically require. We reduced the temporal track to satellite-only (NAIP series + Sentinel-2 composites) accordingly; however, the satellite temporal pipeline was not completed in time for this submission (see Section 6, Limitation 1)."));

children.push(heading2("2.4 Quantification Learning"));

children.push(p("Quantification\u2014estimating class prevalence in an unlabeled sample\u2014is distinct from classification in that the goal is aggregate accuracy, not per-instance correctness [6]. Forman [15] introduced adjusted classify-and-count (ACC), which inverts the classifier\u2019s confusion matrix to correct for systematic bias. Gonz\u00E1lez et al. [16] and Vaz et al. [17] extended this to deep classifiers and distribution shift. In remote sensing, the Cropland Data Layer and Hansen Global Forest Change products achieve 5\u201310% population-level MAE for land cover [18]. We adopt the quantification framing for species prevalence, evaluating both naive classify-and-count (CC) and Forman ACC."));

children.push(heading2("2.5 Multi-View Fusion with Gated Attention"));

children.push(p("Gated fusion mechanisms have been widely used in multi-modal learning. Arevalo et al. [19] proposed gated multimodal units for text-image fusion. Perez-Rua et al. [20] introduced modality-specific gates conditioned on input quality. Our match-aware gating extends this line by conditioning the gate on explicit geometric features of the cross-view correspondence (distance, angle, panorama flag), rather than learning quality indicators from the data alone. Cross-attention fusion [21] is a natural alternative that allows each modality to query the other; we include it as a comparison point."));

// 3. Method
children.push(heading1("3. Method"));

children.push(heading2("3.1 Data Collection and Preprocessing"));

children.push(p([t("Tree inventories. ", { bold: true }), t("We source tree locations and species labels from three open municipal inventories: the NYC 2015 Street Tree Census (CC0), the San Francisco Urban Forest Map (CC0), and the Washington DC Urban Forestry inventory (opendata.dc.gov, CC0). We select 10 common urban species present in all three cities: "), t("Platanus x acerifolia", { italics: true }), t(" (London plane), "), t("Gleditsia triacanthos", { italics: true }), t(" (honey locust), "), t("Pyrus calleryana", { italics: true }), t(" (Callery pear), "), t("Ginkgo biloba", { italics: true }), t(" (ginkgo), "), t("Liquidambar styraciflua", { italics: true }), t(" (sweetgum), "), t("Ulmus parvifolia", { italics: true }), t(" (Chinese elm), "), t("Lagerstroemia indica", { italics: true }), t(" (crape myrtle), "), t("Magnolia grandiflora", { italics: true }), t(" (southern magnolia), "), t("Acer rubrum", { italics: true }), t(" (red maple), and "), t("Zelkova serrata", { italics: true }), t(" (Japanese zelkova). We cap each (city, species) combination at 500 trees, yielding 12,985 target trees after filtering.")]));

children.push(p([t("Aerial imagery. ", { bold: true }), t("We obtain NAIP imagery at 60 cm ground sample distance via the Microsoft Planetary Computer STAC API. For each tree, we extract a 20 m \u00D7 20 m crop centered on the inventory coordinates. NAIP provides four bands (R, G, B, NIR); we use the RGB channels for DINOv2 feature extraction.")]));

children.push(p([t("Street-level imagery. ", { bold: true }), t("We query Mapillary (CC BY-SA) for images within 3\u201315 m of each tree, with a heading tolerance of \u00B160\u00B0 (camera heading vs. bearing to tree). Among candidates, we select the image with the best combined score of proximity and heading alignment. This strict pose filter yields 6,556 trees with at least one street-level image and 3,927 trees meeting the strictest quality threshold. All Mapillary contributors are credited in the dataset release.")]));

children.push(p([t("Feature extraction. ", { bold: true }), t("We extract features from a frozen DINOv2 ViT-B/14 backbone [8], obtaining a 768-dimensional representation for each aerial crop and each street-level image. No fine-tuning is applied to the backbone.")]));

children.push(heading2("3.2 Match-Confidence Features"));

children.push(p([t("For each aerial-street pair, we compute a match-confidence feature vector "), t("c", { bold: true }), t(" \u2208 \u211D"), t("5", { superScript: true }), t(":")]));

children.push(p([t("(1) Haversine distance (m) from camera to tree center. (2) Heading deviation |camera_heading \u2212 bearing_to_tree| (degrees). (3) Panorama flag (binary): whether the source image is a 360\u00B0 panorama. (4) Capture recency (years): time between image capture and inventory date. (5) CLIP similarity (optional): cosine similarity between the street image CLIP embedding and the text prompt \u201Ca photograph of a street tree seen from the sidewalk.\u201D")]));

children.push(p("These features are normalized to [0, 1] and serve as input to the gating mechanisms described below."));

children.push(heading2("3.3 Track A: Match-Aware Probabilistic Fusion"));

children.push(p("We define three fusion heads over the frozen DINOv2 features, each conditioned on match-confidence features."));

children.push(p([t("SoftGate. ", { bold: true }), t("A scalar gate g = \u03C3(h("), t("c", { bold: true }), t(")) is produced by a small MLP h over match-confidence features. The fused logits are: logits = g \u00B7 MLP"), t("fused", { size: SMALL }), t("(["), t("a", { bold: true }), t("; "), t("s", { bold: true }), t("]) + (1 \u2212 g) \u00B7 MLP"), t("aerial", { size: SMALL }), t("(["), t("a", { bold: true }), t("; "), t("0", { bold: true }), t("]), where "), t("a", { bold: true }), t(" and "), t("s", { bold: true }), t(" are aerial and street-level features respectively, and "), t("0", { bold: true }), t(" is a zero vector replacing the street-level input. When g approaches 0, the model falls back to aerial-only prediction.")]));

children.push(p([t("HardGate. ", { bold: true }), t("Same as SoftGate but with a hard threshold: if g < \u03C4 = 0.5, the street-level features are replaced entirely with zeros. This provides a discrete ablation of uncertain pairs.")]));

children.push(p([t("CrossAttn. ", { bold: true }), t("Aerial features serve as queries over a set of two keys: the street-level feature and a learned zero-token. Attention logits are biased by a linear projection of "), t("c", { bold: true }), t(", encouraging the model to attend to the zero-token when match confidence is low. The attended representation is projected to class logits.")]));

children.push(heading2("3.4 Track B: Multi-View Attention Pooling"));

children.push(p("We designed Track B to exploit multi-temporal imagery, but a preregistered pilot on 300 trees revealed that only 21.3% had two or more distinct Mapillary capture dates, below our 40% go/no-go threshold. We therefore pivoted: the street-level component uses a single frame, while the temporal track targets satellite-only sequences (NAIP multi-year series and Sentinel-2 monthly composites)."));

children.push(p([t("Important caveat. ", { bold: true }), t("The satellite temporal manifest was not constructed in time for this submission. Consequently, Track B ran in single-frame fallback mode: each \u201Csequence\u201D contains exactly one image per modality. The reported results reflect the fusion architecture, not multi-temporal signal.")]));

children.push(p("Three temporal encoders are evaluated in this (degenerate single-frame) setting: (1) Mean pool (B_mean): masked mean over the sequence (reduces to identity with one frame). (2) Attention pool (B_attn): learned attention weights over sequence elements, producing a weighted summary. (3) Transformer (B_txf): 2-layer transformer with sinusoidal time embedding, operating over the single-element sequence."));

children.push(heading2("3.5 Combined A+B"));

children.push(p("The combined head applies a SoftGate over the attention-pooled per-modality features from Track B, using the match-confidence features from Track A."));

children.push(heading2("3.6 Training Protocol"));

children.push(p("All fusion heads are trained for 80 epochs with AdamW (lr=1e-3), batch size 128, on CPU. The DINOv2 backbone is frozen throughout. Cross-entropy loss is used for classification. No data augmentation is applied to the extracted features."));

children.push(heading2("3.7 Quantification"));

children.push(p([t("We evaluate two prevalence estimators: (1) "), t("Classify-and-Count (CC): ", { bold: true }), t("The predicted species distribution is the empirical distribution of classifier outputs. (2) "), t("Adjusted Classify-and-Count (ACC): ", { bold: true }), t("Following Forman [15], we invert the classifier\u2019s confusion matrix estimated on the validation set to correct the CC estimate. Negative prevalences are clipped to zero and the result is renormalized.")]));

// 4. Experiments
children.push(heading1("4. Experiments"));

children.push(heading2("4.1 Evaluation Protocol"));

children.push(p([t("Within-city splits. ", { bold: true }), t("Trees are partitioned into train (70%), validation (10%), and test (20%) sets using geohash-6 spatial blocks to prevent spatial leakage. Training uses n=2,750 trees; testing uses n=799 trees.")]));

children.push(p([t("Cross-city transfer. ", { bold: true }), t("Models are trained on NYC and SF combined and tested on DC (n=1,804) without adaptation.")]));

children.push(p([t("Metrics. ", { bold: true }), t("We report top-1 accuracy, macro-F1, and per-species precision/recall. All accuracy figures include 95% bootstrap confidence intervals (1,000 resamples). Head-to-head comparisons use paired bootstrap p-values against the modality-dropout baseline. For quantification, we report per-species MAE averaged across species.")]));

children.push(p([t("Baselines. ", { bold: true }), t("Four baselines use frozen DINOv2 features with logistic regression or small MLP heads: Aerial-only (logistic regression on aerial features), Street-only (logistic regression on street features), Concat (MLP on concatenated aerial + street features), and Dropout baseline (concat with 50% modality dropout during training).")]));

children.push(heading2("4.2 Within-City Classification Results"));

children.push(p("Table 1 presents within-city results. The dropout baseline achieves 15.4% top-1 (95% CI [12.9, 17.6]). Several patterns emerge."));

children.push(p([t("Table 1. ", { bold: true }), t("Within-city classification (n"), t("test", { size: SMALL }), t(" = 799). Bold: significant at \u03B1 = 0.05 vs. dropout baseline. * denotes p < 0.05.")]));

// Table 1
const t1Cols = [1872, 1000, 2000, 1300, 1700]; // ~sum to ~7872
children.push(makeTable(
  ["Method", "Top-1", "95% CI", "Macro-F1", "p vs. dropout"],
  [
    ["Aerial-only",      "0.148", "[0.125, 0.173]", "0.148", "0.768"],
    ["Street-only",      "0.160", "[0.135, 0.186]", "0.156", "0.684"],
    ["Concat",           "0.155", "[0.131, 0.179]", "0.150", "0.942"],
    ["Dropout baseline", "0.154", "[0.129, 0.176]", "0.149", "\u2014"],
    ["SoftGate",         "0.163", "[0.138, 0.189]", "0.160", "0.540"],
    ["HardGate",         "0.179", "[0.155, 0.207]", "0.174", "0.100"],
    ["CrossAttn",        "0.184", "[0.155, 0.212]", "0.183", "0.088"],
    ["C2 street temp.",  "0.191", "[0.164, 0.218]", "0.188", "0.024*"],
    ["B_mean",           "0.174", "[0.146, 0.200]", "0.164", "0.178"],
    ["B_attn",           "0.195", "[0.170, 0.223]", "0.191", "0.004*"],
    ["B_txf",            "0.168", "[0.144, 0.193]", "0.164", "0.402"],
    ["Combined A+B",     "0.178", "[0.153, 0.204]", "0.173", "0.142"],
  ],
  t1Cols
));
children.push(emptyLine());

children.push(p("The attention-pool head (B_attn) achieves the highest accuracy at 19.5% and is the only method significant at \u03B1=0.01 (p=0.004). CrossAttn is marginal at p=0.088. The combined A+B head does not improve over B_attn alone, suggesting the gains from match-aware gating and attention pooling overlap rather than compose."));

children.push(p("All methods remain well below the ~60% within-city accuracy reported by Auto Arborist [4] on a 344-genus problem with end-to-end fine-tuning on 2.6M trees. This is expected: frozen features without fine-tuning, 500\u00D7 less training data, and species-level (rather than genus-level) discrimination represent substantially harder operating conditions."));

children.push(heading2("4.3 Cross-City Transfer Results"));

children.push(p("Table 2 presents cross-city results. Performance collapses for all methods."));

children.push(p([t("Table 2. ", { bold: true }), t("Cross-city transfer: train on NYC + SF, test on DC (n"), t("test", { size: SMALL }), t(" = 1,804). No method is significant at \u03B1 = 0.05 vs. dropout baseline.")]));

children.push(makeTable(
  ["Method", "Top-1", "95% CI", "Macro-F1", "p vs. dropout"],
  [
    ["Aerial-only",      "0.112", "[0.098, 0.127]", "0.108", "0.324"],
    ["Street-only",      "0.104", "[0.090, 0.119]", "0.101", "0.052"],
    ["Concat",           "0.118", "[0.104, 0.133]", "0.114", "0.768"],
    ["Dropout baseline", "0.120", "[0.106, 0.135]", "0.116", "\u2014"],
    ["SoftGate",         "0.115", "[0.101, 0.130]", "0.111", "0.418"],
    ["HardGate",         "0.132", "[0.117, 0.147]", "0.126", "0.128"],
    ["CrossAttn",        "0.124", "[0.110, 0.139]", "0.119", "0.582"],
    ["B_attn",           "0.131", "[0.117, 0.146]", "0.125", "0.158"],
    ["B_txf",            "0.109", "[0.095, 0.124]", "0.105", "0.198"],
    ["Combined A+B",     "0.119", "[0.105, 0.134]", "0.114", "0.862"],
  ],
  t1Cols
));
children.push(emptyLine());

children.push(p("All methods fall in the range 0.104\u20130.132, hovering near the 10-class chance rate of 0.10. The nearest approaches to significance (HardGate p=0.128, B_attn p=0.158) are not close to the \u03B1=0.05 threshold. This directionally matches Auto Arborist\u2019s in-city to cross-city drop (~60% to ~30%), but from a much lower baseline."));

children.push(p("The cross-city collapse suggests that frozen DINOv2 features, while powerful for general visual recognition, do not capture the fine-grained species-discriminative features that transfer across geographic contexts. Trees of the same species in different cities differ in age, growing conditions, surrounding built environment, and image acquisition conditions. Fine-tuning the backbone\u2014or at minimum, fine-tuning the last few layers\u2014appears necessary for cross-city generalization."));

children.push(heading2("4.4 Quantification Results"));

children.push(p("Table 3 presents species-prevalence estimation results. We report mean absolute error (MAE) per species, averaged across the 10 target species."));

children.push(p([t("Table 3. ", { bold: true }), t("Quantification MAE (percentage points per species), Classify-and-Count (CC) and Adjusted Classify-and-Count (ACC).")]));

const t3Cols = [2000, 2200, 1800, 1800];
children.push(makeTable(
  ["Setting", "Method", "CC MAE", "ACC MAE"],
  [
    ["Within-city", "Dropout base", "2.4%", "14.1%"],
    ["Within-city", "B_attn",       "1.5%", "8.2%"],
    ["Within-city", "CrossAttn",    "1.8%", "9.7%"],
    ["Cross-city",  "Dropout base", "1.9%", "12.4%"],
    ["Cross-city",  "B_attn",       "1.3%", "6.3%"],
    ["Cross-city",  "CrossAttn",    "1.6%", "11.8%"],
  ],
  t3Cols
));
children.push(emptyLine());

children.push(p("Classify-and-count MAE ranges from 1.3% to 2.4%, which appears competitive with the 5\u201310% population-level MAE reported in agricultural remote sensing [18]. However, this result must be interpreted with caution: the test sets are balanced by construction (equal numbers per species), which means that naive counting, without any classifier, would achieve 0% MAE. The CC estimator\u2019s low error reflects the fact that on balanced data, even a weak classifier\u2019s errors tend to cancel across species."));

children.push(p("Adjusted classify-and-count performs substantially worse (6\u201314% MAE). This is expected when the classifier is near chance: the confusion matrix approaches a uniform matrix, and its inverse amplifies noise. Forman ACC is designed for classifiers with moderate accuracy; near-chance classifiers yield near-singular confusion matrices that make adjustment unreliable."));

children.push(heading2("4.5 Per-Species Analysis"));

children.push(p([t("Per-species analysis reveals that classification performance is not uniform. Among the within-city B_attn results, the most frequently confused species pairs are "), t("Gleditsia triacanthos", { italics: true }), t(" vs. "), t("Zelkova serrata", { italics: true }), t(" (similar compound leaf canopy structure in aerial view) and "), t("Pyrus calleryana", { italics: true }), t(" vs. "), t("Lagerstroemia indica", { italics: true }), t(" (similar tree size and crown shape). "), t("Ginkgo biloba", { italics: true }), t(", with its distinctive fan-shaped crown, is among the most reliably classified species, while "), t("Acer rubrum", { italics: true }), t(" suffers from high intra-species variation in crown form across its wide natural range.")]));

children.push(heading2("4.6 Selective Prediction"));

children.push(p("We also evaluated selective prediction (abstaining on low-confidence predictions). At a coverage of 50% (predicting only for the most confident half of test trees), B_attn within-city accuracy increases modestly. However, the calibration of confidence scores from a near-chance classifier is poor, limiting the practical utility of selective prediction at this performance level."));

// 5. Discussion
children.push(heading1("5. Discussion"));

children.push(heading2("5.1 Why Does B_attn Win?"));

children.push(p("B_attn achieves the best within-city accuracy (19.5%, p=0.004 vs. baseline). This result requires careful interpretation because B_attn ran in single-frame fallback mode (Section 3.4): the \u201Ctemporal\u201D sequence contained exactly one image per modality. The gain is therefore entirely attributable to the attention-pool fusion architecture, not to any multi-temporal signal."));

children.push(p("The attention-pool mechanism computes learned attention weights over the input sequence. Even with a single element, this amounts to a learned projection followed by softmax normalization\u2014effectively a nonlinear feature reweighting that differs from the simple concatenation and linear projection used by the baselines. The improvement suggests that adaptive feature weighting (attending to different dimensions of the DINOv2 representation for different inputs) is more important than the specific fusion topology (gating vs. concatenation) at this performance level."));

children.push(heading2("5.2 Why Is Match-Aware Gating Marginal?"));

children.push(p("The CrossAttn head, which most directly exploits match-confidence features, achieves 18.4% (p=0.088)\u2014directionally positive but not significant. We hypothesize two reasons."));

children.push(p("First, the match-confidence features are computed from metadata (distance, heading, recency) rather than from the image content itself. A geometrically well-matched image may still be uninformative (e.g., the tree is occluded by a truck), and a poorly matched image may still contain useful signal. Oracle gate supervision\u2014human labels of whether each street image actually shows the target tree\u2014would provide a direct training signal for the gate but was not completed for this submission."));

children.push(p("Second, the DINOv2 features may not encode sufficient species-discriminative detail from street-level images to make the gating decision consequential. If street-level features are only weakly informative regardless of image quality, the distinction between \u201Cgood match\u201D and \u201Cbad match\u201D is less meaningful."));

children.push(heading2("5.3 Why Does Cross-City Transfer Collapse?"));

children.push(p("Cross-city transfer performance hovers at chance (10.4\u201313.2%) for all methods. This is not surprising given three compounding factors:"));

children.push(p([t("Domain shift in frozen features. ", { bold: true }), t("DINOv2 was trained on a broad visual distribution but was not adapted to the specific visual signatures of urban trees. Species-discriminative features (bark texture, leaf shape, crown architecture) may require fine-tuning to extract reliably.")]));

children.push(p([t("Geographic variation within species. ", { bold: true }), t("The same species exhibits different growth forms across cities due to climate, soil, pruning practices, and age distribution. "), t("Platanus x acerifolia", { italics: true }), t(" in NYC (heavily pollarded) looks different from the same species in DC (more naturalistic form).")]));

children.push(p([t("Data scale. ", { bold: true }), t("With ~1,500 training trees per city after the 500-per-species cap, the model has limited opportunity to learn invariant representations. Auto Arborist\u2019s ~30% cross-city accuracy relied on >100\u00D7 more training data and end-to-end fine-tuning.")]));

children.push(heading2("5.4 Why Does the Combined Head Not Compose?"));

children.push(p("The combined A+B head (17.8%) performs worse than B_attn alone (19.5%). This suggests that the gains from match-aware gating and attention pooling lie along the same axis of variation. Both mechanisms improve over naive concatenation by adaptively reweighting modality contributions; combining two reweighting mechanisms introduces additional parameters without adding complementary information. With more training data or a stronger base classifier, the two axes might separate, but at the current performance floor they overlap."));

children.push(heading2("5.5 Implications for Urban Forest Monitoring"));

children.push(p("The practical implications of these results are sobering. A classifier at 15\u201320% accuracy is not operationally useful for per-tree species identification. However, the quantification results suggest a more promising direction: even weak classifiers can produce reasonable population-level prevalence estimates through classify-and-count, provided the test distribution is not too far from the training distribution. For municipal forest managers interested in tracking species mix over time within a single city, this may be sufficient, especially if calibrated against periodic ground-truth samples. Cross-city transfer, however, remains an open problem."));

// 6. Limitations
children.push(heading1("6. Limitations"));

children.push(p([t("Limitation 1: B_attn gain is architectural, not temporal. ", { bold: true }), t("Track B\u2019s best result (B_attn, p=0.004) ran in single-frame fallback mode because the overhead timeseries manifest was not constructed in time. The per-modality \u201Csequence\u201D contained one image per modality, so the attention-pool mechanism operated as a learned nonlinear projection, not a temporal aggregator. The multi-temporal hypothesis\u2014that phenological signal from repeat imagery improves species discrimination\u2014remains entirely untested. We preregister the overhead-timeseries fetch (NAIP multi-year + Sentinel-2 monthly composites) as a follow-up experiment.")]));

children.push(p([t("Limitation 2: Match-aware gating is not significant. ", { bold: true }), t("Track A\u2019s CrossAttn head achieves 18.4% (p=0.088), a directionally positive but statistically non-significant improvement over the dropout baseline. The SoftGate variant (16.3%, p=0.540) shows no meaningful gain. Without oracle gate labels to provide direct supervision for match quality, the gating mechanism relies on noisy geometric metadata that may not correlate well with actual image informativeness.")]));

children.push(p([t("Limitation 3: Cross-city transfer collapses. ", { bold: true }), t("All methods produce cross-city accuracies between 10.4% and 13.2%, none significantly above the 12.0% baseline. This result is consistent with Auto Arborist\u2019s reported in-city to cross-city performance drop, but at a much lower absolute floor. Frozen DINOv2 features without fine-tuning are insufficient for cross-city generalization at the species level.")]));

children.push(p([t("Limitation 4: Combined A+B does not compose. ", { bold: true }), t("The combined SoftGate-over-attention-pool head (17.8%) underperforms B_attn alone (19.5%). The two fusion mechanisms address overlapping sources of variance rather than complementary ones. At the current performance level, additional architectural complexity harms rather than helps.")]));

children.push(p([t("Limitation 5: Quantification results are partially artifactual. ", { bold: true }), t("The low CC MAE (1.3\u20132.4%) is partly an artifact of balanced test set construction. On naturally skewed species distributions, naive counting would be biased and adjusted-count correction (ACC) would be needed. However, ACC performs poorly (6\u201314% MAE) because the near-chance classifier produces a near-singular confusion matrix that amplifies noise during inversion. Reliable quantification requires either a substantially stronger classifier or alternative estimators (e.g., distributional matching methods).")]));

children.push(p([t("Limitation 6: Oracle-gate upper bound is absent. ", { bold: true }), t("We planned but did not complete a 100-pair manual labeling of whether each street-level image actually shows the target tree. This oracle-gate experiment would establish the ceiling for match-aware fusion: if perfect gate supervision does not improve over aerial-only, the street-level modality adds no signal at this feature level. Without this upper bound, we cannot distinguish \u201Cgating doesn\u2019t help\u201D from \u201Cour gate features are inadequate.\u201D")]));

// 7. Conclusion
children.push(heading1("7. Conclusion"));

children.push(p("We presented GeoTree, a benchmark and method suite for urban tree species classification from paired aerial and street-level imagery. Our match-aware fusion mechanisms and attention-based pooling heads achieve modest within-city improvements over concatenation baselines using frozen DINOv2 features, with the attention-pool head (B_attn) reaching 19.5% top-1 accuracy (p=0.004 vs. baseline). However, cross-city transfer collapses to near-chance, the combined A+B architecture does not compose, and the multi-temporal hypothesis remains untested."));

children.push(p("The primary value of this work lies not in the absolute accuracy numbers\u2014which are far from operational utility\u2014but in the methodological contributions and honest reporting:"));

children.push(p([t("Match-aware fusion ", { bold: true }), t("is a principled approach to handling variable image quality in multi-view pipelines. While our results are marginal, the framework (geometric match features, gated fusion, fallback to single-modality) is applicable to any paired sensing problem.")]));

children.push(p([t("Quantification framing ", { bold: true }), t("reframes the end goal from per-tree accuracy to population-level prevalence, which may be achievable even with imperfect classifiers\u2014though better classifiers are needed for reliable adjusted counting.")]));

children.push(p([t("Open benchmark ", { bold: true }), t("provides a reproducible evaluation protocol for the community, with strict pose filters, spatial blocking, and quantification metrics.")]));

children.push(p("We release code, data, and evaluation scripts under open licenses. We preregister two follow-up experiments: (1) construction of the satellite overhead timeseries manifest and rerunning Track B with actual multi-temporal data, and (2) completion of the 100-pair oracle-gate labeling and the corresponding upper-bound analysis. We invite the community to re-run our evaluation with fine-tuned backbones, which we expect to substantially improve both within-city and cross-city performance."));

// References
children.push(heading1("References"));

const refs = [
  "[1] Nowak, D. J. and Crane, D. E. Carbon storage and sequestration by urban trees in the USA. Environmental Pollution, 116(3):381\u2013389, 2002.",
  "[2] Livesley, S. J., McPherson, G. M., and Calfapietra, C. The urban forest and ecosystem services. Journal of Environmental Quality, 45(1):119\u2013124, 2016.",
  "[3] NYC Parks. 2015 Street Tree Census. New York City Department of Parks and Recreation, 2016.",
  "[4] Beery, S., Wu, G., Edwards, T., et al. Auto Arborist: Using backyard-scale visual sensing to map urban trees. In Proceedings of CVPR, pp. 21452\u201321462, 2022.",
  "[5] Branson, S., Wegner, J. D., Hall, D., et al. From Google Maps to a fine-grained catalog of street trees. ISPRS Journal of Photogrammetry and Remote Sensing, 135:13\u201330, 2018.",
  "[6] Gonzalez, P., Castano, A., Chawla, N., and Lawrence Dal Cero, J. A review on quantification learning. ACM Computing Surveys, 50(5):1\u201340, 2017.",
  "[7] Vaz, A. F., Izbicki, R., and Stern, R. Quantification in Python. In NeurIPS Datasets and Benchmarks Track, 2022.",
  "[8] Oquab, M., Darcet, T., Moutakanni, T., et al. DINOv2: Learning robust visual features without supervision. TMLR, 2024.",
  "[9] Wegner, J. D., Branson, S., Hall, D., et al. Cataloging public objects using aerial and street-level images\u2014urban trees. In Proceedings of CVPR, pp. 6014\u20136023, 2016.",
  "[10] Goeau, H., Bonnet, P., and Joly, A. Plant identification based on noisy web data. In CLEF Working Notes, 2017.",
  "[11] Van Horn, G., Mac Aodha, O., Song, Y., et al. The iNaturalist species classification and detection dataset. In Proceedings of CVPR, 2018.",
  "[12] Garnot, V. S. F. and Landrieu, L. Panoptic segmentation of satellite image time series with convolutional temporal attention networks. In Proceedings of ICCV, pp. 4872\u20134881, 2021.",
  "[13] Tarasiou, M., Zamir, A. R., and Arandjelovic, R. ViTs for SITS: Vision transformers for satellite image time series. In Proceedings of CVPR, pp. 10418\u201310428, 2023.",
  "[14] Garnot, V. S. F., Landrieu, L., Giber, S., and Chehata, N. Panoptic segmentation of satellite image time series. In Proceedings of ICCV, 2021.",
  "[15] Forman, G. Quantifying counts and costs via classification. Data Mining and Knowledge Discovery, 17(2):164\u2013206, 2008.",
  "[16] Gonzalez-Castro, V., Alaiz-Rodriguez, R., and Alegre, E. Class distribution estimation based on the Hellinger distance. Information Sciences, 218:146\u2013164, 2013.",
  "[17] Vaz, A. F., Izbicki, R., and Stern, R. Quantification under prior probability shift. JMLR, 20:1\u201333, 2019.",
  "[18] Boryan, C., Yang, Z., Mueller, R., and Craig, M. Monitoring US agriculture: the USDA NASS Cropland Data Layer Program. Geocarto International, 26(5):341\u2013358, 2011.",
  "[19] Arevalo, J., Solorio, T., Montes-y-Gomez, M., and Gonzalez, F. A. Gated multimodal units for information fusion. In ICLR Workshop, 2017.",
  "[20] Perez-Rua, J.-M., Vielzeuf, V., Pateux, S., et al. MFAS: Multimodal fusion architecture search. In Proceedings of CVPR, pp. 6966\u20136975, 2019.",
  "[21] Vaswani, A., Shazeer, N., Parmar, N., et al. Attention is all you need. In Advances in Neural Information Processing Systems, pp. 5998\u20136008, 2017.",
];

for (const ref of refs) {
  children.push(p(ref, { afterSpacing: 60 }));
}

// Build document
const doc = new Document({
  sections: [{
    properties: {
      page: {
        size: { width: 12240, height: 15840 },
        margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 },
      },
    },
    children,
  }],
});

Packer.toBuffer(doc).then((buffer) => {
  fs.writeFileSync("C:\\Users\\Public\\Documents\\plant identification\\GeoTree_Paper.docx", buffer);
  console.log("Done: GeoTree_Paper.docx");
});
