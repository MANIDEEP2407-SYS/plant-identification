/*
 * generate_iris_paper.js
 * Builds the IRIS 2027 final paper in Springer proceedings (LNEE) layout.
 *
 * Layout targets taken from the IRIS 2027 author guidelines:
 *   - trim 15.5 x 23.5 cm, text area 12.2 x 19.3 cm
 *   - Times, 10 pt body; title 14 pt bold centred; level-1 heading 12 pt bold;
 *     level-2 heading 10 pt bold; level-3 run-in bold; level-4 run-in italic
 *   - only the first two heading levels are numbered
 *   - table captions above the table, 9 pt; figure captions below
 *   - equations centred, numbered (1), (2) ... at the right margin
 *   - no page numbers, no running heads (Springer adds them)
 *   - references: Basic style, numbering "Content Only", cited as [1]
 */

const docx = require("docx");
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  AlignmentType, BorderStyle, WidthType, HeadingLevel,
  TabStopPosition, TabStopType, Math: OMath, MathRun,
} = docx;

/* ---------- metrics ---------- */
const FONT = "Times New Roman";
const CM = 566.93;                 // twips per cm
const PAGE_W = Math.round(15.5 * CM);
const PAGE_H = Math.round(23.5 * CM);
const MARGIN_X = Math.round(1.65 * CM);
const MARGIN_Y = Math.round(2.1 * CM);
const TEXT_W = PAGE_W - 2 * MARGIN_X;

const BODY = 20;   // half-points -> 10 pt
const SMALL = 18;  // 9 pt
const H1 = 24;     // 12 pt
const TITLE = 28;  // 14 pt
const AUTHOR = 22; // 11 pt

/* ---------- inline helpers ---------- */
const t = (text, o = {}) => new TextRun({
  text, font: FONT, size: o.size || BODY, bold: o.bold, italics: o.italics,
  superScript: o.sup, subScript: o.sub,
});

function para(children, o = {}) {
  if (typeof children === "string") children = [t(children, { size: o.size })];
  return new Paragraph({
    children,
    alignment: o.align || AlignmentType.JUSTIFIED,
    spacing: { before: o.before || 0, after: o.after === undefined ? 0 : o.after, line: 240, lineRule: "auto" },
    indent: o.indent,
    keepNext: o.keepNext,
  });
}

// Springer body text: first paragraph of a section flush left, the rest indented.
let firstInSection = true;
function body(children, o = {}) {
  const indent = firstInSection ? undefined : { firstLine: Math.round(0.4 * CM) };
  firstInSection = false;
  return para(children, { ...o, indent: o.indent || indent });
}

function h1(number, text) {
  firstInSection = true;
  return new Paragraph({
    children: [t(`${number} ${text}`, { bold: true, size: H1 })],
    heading: HeadingLevel.HEADING_1,
    alignment: AlignmentType.LEFT,
    spacing: { before: 360, after: 160, line: 240 },
    keepNext: true,
  });
}

function h2(number, text) {
  firstInSection = true;
  return new Paragraph({
    children: [t(`${number} ${text}`, { bold: true, size: BODY })],
    heading: HeadingLevel.HEADING_2,
    alignment: AlignmentType.LEFT,
    spacing: { before: 240, after: 100, line: 240 },
    keepNext: true,
  });
}

// level-3 heading: run-in, bold, text follows on the same line
function runIn(headingText, rest, o = {}) {
  firstInSection = false;
  return para([t(headingText + " ", { bold: !o.italic, italics: o.italic }), t(rest)],
    { after: o.after === undefined ? 120 : o.after, indent: { firstLine: Math.round(0.4 * CM) } });
}

function bullet(children, o = {}) {
  if (typeof children === "string") children = [t(children)];
  return new Paragraph({
    children, alignment: AlignmentType.JUSTIFIED,
    bullet: { level: 0 },
    spacing: { after: o.after === undefined ? 40 : o.after, line: 240 },
  });
}

function numbered(n, children) {
  if (typeof children === "string") children = [t(children)];
  return new Paragraph({
    children: [t(`${n}. `), ...children],
    alignment: AlignmentType.JUSTIFIED,
    indent: { left: Math.round(0.6 * CM), hanging: Math.round(0.6 * CM) },
    spacing: { after: 60, line: 240 },
  });
}

/* ---------- equations: centred, number at the right margin ---------- */
const msub = (base, sub) => new docx.MathSubScript({ children: [new MathRun(base)], subScript: [new MathRun(sub)] });
const msup = (base, sup) => new docx.MathSuperScript({ children: [new MathRun(base)], superScript: [new MathRun(sup)] });

function equation(mathChildren, number) {
  return new Paragraph({
    children: [
      new OMath({ children: mathChildren.map((m) => (typeof m === "string" ? new MathRun(m) : m)) }),
      new TextRun({ text: "\t" }),
      t(`(${number})`),
    ],
    alignment: AlignmentType.CENTER,
    spacing: { before: 140, after: 140, line: 240 },
    tabStops: [{ type: TabStopType.RIGHT, position: TEXT_W }],
  });
}

/* ---------- tables: caption above, 9 pt, no vertical rules ---------- */
const RULE = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const NONE = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };

function tableCaption(label, text) {
  return para([t(`${label} `, { bold: true, size: SMALL }), t(text, { size: SMALL })],
    { before: 240, after: 80, keepNext: true, align: AlignmentType.JUSTIFIED });
}

function dataTable(headers, rows, widths, aligns) {
  const colW = widths.map((w) => Math.round((w / widths.reduce((a, b) => a + b, 0)) * TEXT_W));
  const cell = (text, i, kind) => new TableCell({
    children: [new Paragraph({
      children: [t(text, { size: SMALL, bold: kind === "head" || /^\*\*/.test(text) })],
      alignment: (aligns && aligns[i] === "l") ? AlignmentType.LEFT : AlignmentType.CENTER,
      spacing: { before: 30, after: 30, line: 220 },
    })],
    width: { size: colW[i], type: WidthType.DXA },
    borders: {
      top: kind === "head" ? RULE : NONE,
      bottom: kind === "head" ? RULE : (kind === "last" ? RULE : NONE),
      left: NONE, right: NONE,
    },
    margins: { left: 60, right: 60 },
  });
  const trs = [new TableRow({
    tableHeader: true,
    children: headers.map((h, i) => cell(h, i, "head")),
  })];
  rows.forEach((r, ri) => {
    const kind = ri === rows.length - 1 ? "last" : "body";
    trs.push(new TableRow({ children: r.map((c, i) => cell(c.replace(/^\*\*|\*\*$/g, ""), i, kind)) }));
  });
  return new Table({
    rows: trs,
    width: { size: TEXT_W, type: WidthType.DXA },
    columnWidths: colW,
    borders: { top: RULE, bottom: RULE, left: NONE, right: NONE, insideHorizontal: NONE, insideVertical: NONE },
  });
}

/* ---------- references ---------- */
function reference(n, text) {
  return new Paragraph({
    children: [t(`${n}. `, { size: SMALL }), t(text, { size: SMALL })],
    alignment: AlignmentType.JUSTIFIED,
    indent: { left: Math.round(0.55 * CM), hanging: Math.round(0.55 * CM) },
    spacing: { after: 20, line: 220 },
  });
}

/* =========================================================================
   FRONT MATTER
   ========================================================================= */
const AUTHORS = "Akula Manideep Reddy, Kankatala Ganesh Giridhar, Dusanapudi Ganesh Bala Sahit, and Bagavathi C";
const AFFIL = "Department of Computer Science and Engineering, Amrita School of Computing, Amrita Vishwa Vidyapeetham, Coimbatore, India";
const EMAIL = "c_bagavathi@cb.amrita.edu";

const children = [];

children.push(para([t("GeoTree: Match-Aware Multi-View Fusion for Urban Tree Species Classification and Quantification", { bold: true, size: TITLE })],
  { align: AlignmentType.CENTER, after: 240 }));

// Author line. Single shared affiliation, so no superscript numbers are needed;
// the envelope marks the one corresponding author (guidelines 4.3).
children.push(para([
  t("Akula Manideep Reddy, Kankatala Ganesh Giridhar,", { size: AUTHOR }),
], { align: AlignmentType.CENTER, after: 0 }));
children.push(para([
  t("Dusanapudi Ganesh Bala Sahit, and Bagavathi C", { size: AUTHOR }),
  t(" (✉)", { size: AUTHOR }),
], { align: AlignmentType.CENTER, after: 100 }));

children.push(para([t(AFFIL, { size: SMALL })],
  { align: AlignmentType.CENTER, after: 60 }));
children.push(para([t("cb.sc.u4cse24462@cb.students.amrita.edu, cb.sc.u4cse24519@cb.students.amrita.edu,", { size: SMALL })],
  { align: AlignmentType.CENTER, after: 0 }));
children.push(para([t("cb.sc.u4cse24410@cb.students.amrita.edu, " + EMAIL, { size: SMALL })],
  { align: AlignmentType.CENTER, after: 300 }));

/* Abstract (9 pt, indented block, per the Springer template) */
const ABS_INDENT = { left: Math.round(0.8 * CM), right: Math.round(0.8 * CM) };
children.push(para([
  t("Abstract. ", { bold: true, size: SMALL }),
  t("Urban tree species inventories support ecosystem service valuation, disease surveillance, and climate adaptation planning, yet field censuses scale poorly. We present GeoTree, a benchmark and method suite for urban tree species classification from paired aerial (NAIP, 60 cm) and street-level (Mapillary) imagery built on frozen DINOv2 ViT-B/14 features. Over 12,985 trees in New York City, San Francisco, and Washington, DC we study two fusion axes: match-aware probabilistic gating, which conditions fusion on per-pair camera-to-tree geometry, and attention-based multi-view pooling. Within city (n = 799), attention pooling reaches 19.5% top-1 accuracy (95% CI [17.0, 22.3]; p = 0.004 against a modality-dropout baseline), while cross-attention gating reaches 18.4% (p = 0.088). Cross-city transfer (test on Washington, DC; n = 1,804) collapses to 10.4-13.2%, with no method significantly above the 12.0% baseline. Classify-and-count quantification yields 1.3-2.4% per-species mean absolute error on balanced test sets, whereas adjusted counting diverges because the weak classifier produces a near-singular confusion matrix. One caveat is stated prominently: the attention-pooling gain follows from the fusion architecture and not from multi-temporal signal, because the temporal pipeline ran in single-frame fallback. We release the benchmark, splits, and evaluation protocol, and the primary contribution is an honest account of what frozen-feature fusion can and cannot achieve at modest data scale without fine-tuning.",
    { size: SMALL }),
], { indent: ABS_INDENT, after: 140 }));

children.push(para([
  t("Keywords: ", { bold: true, size: SMALL }),
  t("Multi-view fusion · Urban forestry · Remote sensing · Species classification · Quantification learning · Geographic generalization", { size: SMALL }),
], { indent: ABS_INDENT, after: 200 }));

/* =========================================================================
   1 INTRODUCTION
   ========================================================================= */
children.push(h1(1, "Introduction"));

children.push(body("Urban forests deliver ecosystem services valued in the billions of dollars each year, including air quality regulation, stormwater management, carbon sequestration, and heat island mitigation [1, 2]. Managing these assets requires species-level inventories, which remain expensive and infrequent when they are produced by field survey. The most recent complete street tree census of New York City (2015) drew on more than 2,200 volunteers over 18 months of fieldwork [3], and many cities hold no species-level inventory at all.", { after: 120 }));

children.push(body("Remote sensing offers a scalable alternative. Aerial imagery provides canopy-level views with consistent coverage, while street-level platforms such as Mapillary offer close-range views of trunk, bark, and lower canopy. The modalities are complementary: aerial views capture crown shape, size, and spectral reflectance, and street-level images reveal bark texture, branching architecture, and leaf detail. The central difficulty is fusing them reliably when their geometric correspondence is uncertain.", { after: 120 }));

children.push(body("Prior work has demonstrated the value of multi-view fusion for tree identification. Beery et al. [4] assembled 2.6 million trees across 23 cities with paired overhead and street-level imagery, reaching approximately 60% within-city top-1 accuracy at the genus level with end-to-end fine-tuning. Branson et al. [5] reported approximately 70% genus-level accuracy on New York City trees using detection followed by convolutional classification. These results establish that cross-view fusion is useful, but they leave three questions open.", { after: 120 }));

children.push(body("First, existing approaches treat the street-level image as uniformly informative and ignore variation in image quality driven by camera-to-tree distance, viewing angle, projection type, and capture recency. An image taken 30 m from the target tree at an oblique angle in winter contributes noise rather than signal, and no prior work models this match uncertainty inside the fusion mechanism. Second, the goal of monitoring is often not per-tree classification but population-level prevalence estimation, which is a quantification problem [6, 7]; a classifier with 60% per-tree accuracy may still yield biased prevalence estimates when its errors correlate with species. Third, the cost of end-to-end fine-tuning limits accessibility, and whether frozen features from a foundation model such as DINOv2 [8] carry usable cross-view signal on this task is untested.", { after: 120 }));

children.push(body("We address these gaps with three contributions.", { after: 60 }));
children.push(numbered(1, [t("Match-aware probabilistic fusion. ", { bold: true }), t("A gating mechanism conditions aerial and street-level fusion on per-pair match-confidence features, namely camera-to-tree distance, heading alignment, panorama flag, and capture recency. When the street view is unreliable, the gate falls back toward a zero-token aerial-only path.")]));
children.push(numbered(2, [t("Quantification protocol. ", { bold: true }), t("We frame species monitoring as a quantification problem and evaluate classify-and-count and adjusted-count estimators, reporting per-species mean absolute error alongside standard classification metrics.")]));
children.push(numbered(3, [t("Open benchmark. ", { bold: true }), t("We release a three-city dataset of 12,985 trees with strict pose-filtered Mapillary pairs, geohash-blocked splits, and a reproducible evaluation protocol.")]));

children.push(body("Our results are mixed, and we report them with full confidence intervals and bootstrap p-values. Attention pooling improves significantly over the dropout baseline within a city (19.5% against 15.4%, p = 0.004), match-aware gating is only marginally positive (18.4%, p = 0.088), transfer collapses to near chance for every method, and quantification error is low but partly artifactual.", { before: 100, after: 0 }));

/* =========================================================================
   2 RELATED WORK
   ========================================================================= */
children.push(h1(2, "Related Work"));

children.push(h2("2.1", "Urban Tree Species Classification from Remote Sensing"));
children.push(body("Wegner et al. [9] classified urban trees in Pasadena, California, from aerial imagery and LiDAR, reaching 55-70% top-5 accuracy over 40 species with handcrafted features. Branson et al. [5] combined detection with convolutional classification on street-level imagery of New York City and reported approximately 70% accuracy at the genus level. Both pipelines are single-modality.", { after: 120 }));
children.push(body("Auto Arborist [4] is the closest prior work. It covers 2.6 million trees in 23 North American cities with paired overhead and street-level imagery and 344 genera, trained end to end, reporting approximately 60% within-city top-1 accuracy and a drop to approximately 30% under cross-city transfer. Our study differs in scale (12,985 against 2.6 million trees), label resolution (species rather than genus), training paradigm (frozen features rather than fine-tuning), and framing (match-aware fusion and quantification). A direct accuracy comparison is therefore not meaningful, and we position this work as a methodological study at modest scale.", { after: 0 }));

children.push(h2("2.2", "Citizen Science and Multi-temporal Remote Sensing"));
children.push(body("Pl@ntNet [10] and iNaturalist [11] identify plants from user-submitted photographs with high accuracy on close-range views of leaves, flowers, and bark. That regime differs from ours: the contributor deliberately photographs diagnostic organs, whereas survey imagery captures trees incidentally.", { after: 120 }));
children.push(body("Satellite image time series methods reach 85-95% accuracy on crop type classification by exploiting phenological patterns [12, 13]. Urban trees show analogous variation in leaf-out timing and fall color, but the temporal density of available imagery is far lower. A pilot on 300 trees found that only 21.3% have two or more distinct Mapillary capture dates, well below the biweekly revisit cadence such methods assume, which motivated the design decision described in Sect. 4.2.", { after: 0 }));

children.push(h2("2.3", "Quantification Learning and Gated Fusion"));
children.push(body("Quantification estimates class prevalence in an unlabeled sample and differs from classification in that aggregate rather than per-instance accuracy is the objective [6]. Forman [14] introduced adjusted classify-and-count, which inverts the confusion matrix to correct systematic bias, and later work extended the idea to deep classifiers and to distribution shift [7, 15]. In remote sensing, operational land cover products achieve 5-10% population-level mean absolute error [16]. Gated fusion is likewise well established: gated multimodal units combine text and image streams [17], and modality-specific gates can be conditioned on input quality [18]. Our gate conditions instead on explicit geometry of the cross-view correspondence, and we include cross-attention fusion [19] as a comparison point.", { after: 0 }));

/* =========================================================================
   3 DATA
   ========================================================================= */
children.push(h1(3, "Benchmark Construction"));

children.push(runIn("Tree inventories.", "Tree locations and species labels come from three open municipal inventories released under CC0: the New York City 2015 Street Tree Census, the San Francisco Urban Forest Map, and the Washington, DC urban forestry inventory. We retain ten common species present in all three cities: Platanus x acerifolia, Gleditsia triacanthos, Pyrus calleryana, Ginkgo biloba, Liquidambar styraciflua, Ulmus parvifolia, Lagerstroemia indica, Magnolia grandiflora, Acer rubrum, and Zelkova serrata. Each city-species pair is capped at 500 trees, yielding 12,985 target trees after filtering."));

children.push(runIn("Aerial imagery.", "NAIP imagery at 60 cm ground sample distance is obtained through the Microsoft Planetary Computer STAC API. For each tree we extract a 20 m by 20 m crop centered on the inventory coordinates. NAIP supplies four bands; we use the three visible bands for feature extraction."));

children.push(runIn("Street-level imagery.", "We query Mapillary for images 3-15 m from each tree with a heading tolerance of 60 degrees between camera heading and bearing to the tree, and keep the candidate with the best combined proximity and alignment score. This strict pose filter yields 6,556 trees with at least one street-level image and 3,927 trees that meet the strictest quality threshold."));

children.push(runIn("Features.", "A frozen DINOv2 ViT-B/14 backbone [8] produces a 768-dimensional representation for each aerial crop and each street-level image. It is never fine-tuned, so every method below differs only in the fusion head.", { after: 0 }));

/* =========================================================================
   4 METHOD
   ========================================================================= */
children.push(h1(4, "Method"));

children.push(h2("4.1", "Match-Aware Probabilistic Fusion"));
children.push(body("For each aerial-street pair we compute a match-confidence vector c in R^5 whose entries are the haversine camera-to-tree distance in meters, the absolute heading deviation in degrees, a binary panorama flag, capture recency in years relative to the inventory date, and an optional CLIP similarity between the street image and the prompt “a photograph of a street tree seen from the sidewalk.” All entries are normalized to the unit interval.", { after: 120 }));

children.push(body("Let a and s denote the aerial and street-level feature vectors. The soft gate produces a scalar from a small multilayer perceptron h over the match-confidence features,", { after: 0 }));
children.push(equation(["g = σ(h(c))"], 1));
children.push(body("and the fused logits interpolate between a two-view head and an aerial-only head in which the street slot is replaced by zeros,", { after: 0, indent: { firstLine: 0 } }));
children.push(equation(["z = g · ", msub("f", "fused"), "([a; s]) + (1 − g) · ", msub("f", "aerial"), "([a; 0])."], 2));
children.push(body("As g approaches zero the model reverts to aerial-only prediction. The hard-gate variant thresholds the same quantity, replacing the street features entirely with zeros when g < τ = 0.5, which gives a discrete ablation of uncertain pairs. The cross-attention variant treats the aerial feature as a query over two keys, the street feature and a learned zero token, with attention logits biased by a linear projection of c, so that low match confidence directs attention to the zero token.", { indent: { firstLine: 0 } }));

children.push(h2("4.2", "Multi-view Attention Pooling"));
children.push(body("Track B was designed to exploit multi-temporal imagery. The pilot described in Sect. 2.2 showed that only 21.3% of trees carry two or more distinct street-level capture dates, below our preregistered 40% go/no-go threshold, so we moved the temporal component to satellite sequences (multi-year NAIP and monthly Sentinel-2 composites) and kept a single street-level frame.", { after: 120 }));
children.push(runIn("Caveat.", "The satellite temporal manifest was not constructed in time for this submission. Track B therefore ran in single-frame fallback, with exactly one image per modality in each nominal sequence. The reported results reflect the fusion architecture and carry no multi-temporal signal. We state this here rather than only in the limitations because it governs the interpretation of our strongest result."));
children.push(body("Three encoders are evaluated in that degenerate setting: a masked mean pool, which reduces to the identity on one frame; an attention pool, which learns weights over sequence elements and returns a weighted summary; and a two-layer transformer with sinusoidal time embedding. A combined head applies the soft gate of Sect. 4.1 over the attention-pooled per-modality features.", { indent: { firstLine: 0 } }));

children.push(h2("4.3", "Training Protocol and Quantification"));
children.push(body("All heads are trained for 80 epochs with AdamW at a learning rate of 1e-3 and batch size 128 on CPU, under cross-entropy loss, with the backbone frozen and no augmentation of the extracted features. For prevalence estimation we evaluate two estimators. Classify-and-count takes the empirical distribution of predicted labels as the prevalence estimate. Adjusted classify-and-count follows Forman [14]: with confusion matrix M estimated on the validation split and observed count vector q, the adjusted estimate is", { after: 0 }));
children.push(equation(["p̂ = ", msup("M", "−1"), "q,"], 3));
children.push(body("after which negative entries are clipped to zero and the vector is renormalized.", { indent: { firstLine: 0 }, after: 0 }));

/* =========================================================================
   5 EXPERIMENTS
   ========================================================================= */
children.push(h1(5, "Experiments and Results"));

children.push(h2("5.1", "Evaluation Protocol"));
children.push(body("Within-city splits partition trees into training (70%), validation (10%), and test (20%) sets using geohash-6 spatial blocks, which prevents leakage between a tree and its neighbors; training uses 2,750 trees and testing uses 799. The cross-city protocol trains on New York City and San Francisco and tests on Washington, DC (1,804 trees) with no adaptation. We report top-1 accuracy and macro-averaged F1 with 95% bootstrap confidence intervals over 1,000 resamples, and paired bootstrap p-values against the modality-dropout baseline. Four baselines share the frozen features: aerial-only and street-only logistic regression, a multilayer perceptron on concatenated features, and the same concatenation trained with 50% modality dropout, which was the strongest baseline in earlier development and is the reference throughout.", { after: 0 }));

children.push(h2("5.2", "Within-City Classification"));
children.push(tableCaption("Table 1.", "Within-city classification results (n = 799). Confidence intervals are 95% bootstrap intervals over 1,000 resamples and p-values are paired bootstrap values against the dropout baseline. An asterisk marks significance at the 0.05 level"));
children.push(dataTable(
  ["Method", "Top-1", "95% CI", "Macro-F1", "p vs. dropout"],
  [
    ["Aerial-only", "0.148", "[0.125, 0.173]", "0.148", "0.768"],
    ["Street-only", "0.160", "[0.135, 0.186]", "0.156", "0.684"],
    ["Concatenation", "0.155", "[0.131, 0.179]", "0.150", "0.942"],
    ["Dropout baseline", "0.154", "[0.129, 0.176]", "0.149", "–"],
    ["SoftGate", "0.163", "[0.138, 0.189]", "0.160", "0.540"],
    ["HardGate", "0.179", "[0.155, 0.207]", "0.174", "0.100"],
    ["CrossAttn", "0.184", "[0.155, 0.212]", "0.183", "0.088"],
    ["Mean pool", "0.174", "[0.146, 0.200]", "0.164", "0.178"],
    ["**Attention pool**", "**0.195**", "**[0.170, 0.223]**", "**0.191**", "**0.004***"],
    ["Transformer", "0.168", "[0.144, 0.193]", "0.164", "0.402"],
    ["Combined gate over pool", "0.178", "[0.153, 0.204]", "0.173", "0.142"],
  ],
  [30, 12, 22, 16, 20], ["l", "c", "c", "c", "c"],
));
children.push(para("", { after: 120 }));
children.push(body("Table 1 reports within-city results. The attention-pool head is the strongest method at 19.5% top-1 and the only one significant at the 0.01 level (p = 0.004). Cross-attention gating is marginal (18.4%, p = 0.088), and the combined head does not improve on attention pooling alone, which suggests the two mechanisms overlap rather than compose. Every method remains far below the approximately 60% reported by Auto Arborist [4]; that gap is expected, because frozen features, roughly 500 times less training data, and species-level rather than genus-level labels are all harder conditions.", { after: 0 }));

children.push(h2("5.3", "Cross-City Transfer"));
children.push(tableCaption("Table 2.", "Cross-city transfer: training on New York City and San Francisco, testing on Washington, DC (n = 1,804). No method is significant at the 0.05 level against the dropout baseline"));
children.push(dataTable(
  ["Method", "Top-1", "95% CI", "Macro-F1", "p vs. dropout"],
  [
    ["Aerial-only", "0.112", "[0.098, 0.127]", "0.108", "0.324"],
    ["Street-only", "0.104", "[0.090, 0.119]", "0.101", "0.052"],
    ["Concatenation", "0.118", "[0.104, 0.133]", "0.114", "0.768"],
    ["Dropout baseline", "0.120", "[0.106, 0.135]", "0.116", "–"],
    ["SoftGate", "0.115", "[0.101, 0.130]", "0.111", "0.418"],
    ["HardGate", "0.132", "[0.117, 0.147]", "0.126", "0.128"],
    ["CrossAttn", "0.124", "[0.110, 0.139]", "0.119", "0.582"],
    ["Attention pool", "0.131", "[0.117, 0.146]", "0.125", "0.158"],
    ["Transformer", "0.109", "[0.095, 0.124]", "0.105", "0.198"],
    ["Combined gate over pool", "0.119", "[0.105, 0.134]", "0.114", "0.862"],
  ],
  [30, 12, 22, 16, 20], ["l", "c", "c", "c", "c"],
));
children.push(para("", { after: 120 }));
children.push(body("Performance collapses under transfer. All methods fall between 10.4% and 13.2%, close to the ten-class chance rate of 10.0%, and the nearest approaches to significance (hard gating at p = 0.128, attention pooling at p = 0.158) are far from the 0.05 threshold. The direction matches the drop reported for Auto Arborist, but from a much lower floor.", { after: 0 }));

children.push(h2("5.4", "Species-Prevalence Quantification"));
children.push(tableCaption("Table 3.", "Quantification error in percentage points per species, averaged over the ten target species, for classify-and-count (CC) and adjusted classify-and-count (ACC)"));
children.push(dataTable(
  ["Setting", "Method", "CC MAE", "ACC MAE"],
  [
    ["Within-city", "Dropout baseline", "2.4", "14.1"],
    ["Within-city", "Attention pool", "1.5", "8.2"],
    ["Within-city", "CrossAttn", "1.8", "9.7"],
    ["Cross-city", "Dropout baseline", "1.9", "12.4"],
    ["Cross-city", "Attention pool", "1.3", "6.3"],
    ["Cross-city", "CrossAttn", "1.6", "11.8"],
  ],
  [24, 30, 18, 18], ["l", "l", "c", "c"],
));
children.push(para("", { after: 120 }));
children.push(body("Classify-and-count error ranges from 1.3 to 2.4 percentage points, which appears competitive with the 5-10% population-level error reported for operational land cover products [16]. That reading would be wrong. Our test sets are balanced by construction, so a constant estimator that ignores the imagery would achieve zero error; the low figure reflects error cancellation across species rather than estimation skill. Adjusted counting is far worse (6.3-14.1 points), as expected when the classifier is near chance: the confusion matrix approaches a uniform matrix, and inverting it amplifies noise. Forman adjustment presumes moderate accuracy, which our classifiers lack.", { after: 0 }));

children.push(h2("5.5", "Per-Species Behavior and Selective Prediction"));
children.push(body("Performance is not uniform across species. Under the attention-pool head, the most frequently confused pairs are Gleditsia triacanthos with Zelkova serrata, which present similar compound-leaf canopy structure from above, and Pyrus calleryana with Lagerstroemia indica, which are similar in size and crown shape. Ginkgo biloba, whose fan-shaped crown is distinctive, is among the most reliably recognized species, whereas Acer rubrum varies widely in crown form. Selective prediction at 50% coverage raises within-city accuracy modestly, but confidence from a near-chance classifier is poorly calibrated.", { after: 0 }));

/* =========================================================================
   6 DISCUSSION
   ========================================================================= */
children.push(h1(6, "Discussion"));

children.push(h2("6.1", "Interpreting the Attention-Pooling Gain"));
children.push(body("Attention pooling is our only statistically significant result, and it must be read with the caveat of Sect. 4.2 in view: the sequence contained one image per modality, so the mechanism cannot have exploited phenology. With a single element, attention pooling amounts to a learned projection followed by softmax normalization, a nonlinear feature reweighting that the concatenation baselines do not perform. The gain therefore indicates that adaptive weighting of feature dimensions matters more at this performance level than the fusion topology. The multi-temporal hypothesis remains untested.", { after: 0 }));

children.push(h2("6.2", "Why Match-Aware Gating Is Marginal"));
children.push(body("Cross-attention gating, the head that uses match confidence most directly, reaches 18.4% at p = 0.088: positive in direction but not significant. Two explanations are plausible. The match-confidence features are metadata rather than image content, so a geometrically well-matched view may still be uninformative when the tree is occluded by a vehicle, while a poorly matched view may still carry signal. Alternatively, if frozen features extract only weak species-discriminative detail from street-level images, the distinction between a good and a bad match is of limited consequence. Separating the two requires oracle gate labels.", { after: 0 }));

children.push(h2("6.3", "Why Cross-City Transfer Collapses"));
children.push(body("Three factors compound. First, DINOv2 was trained on a broad visual distribution and never adapted to urban trees, so the bark, leaf, and crown cues that distinguish species may not survive in frozen features. Second, the same species takes different growth forms across cities because of climate, soil, pruning practice, and age structure; heavily pollarded Platanus x acerifolia in New York City does not resemble the more naturalistic form common in Washington, DC. Third, with roughly 1,500 training trees per city after the per-species cap, there is little opportunity to learn invariances, whereas the approximately 30% cross-city accuracy of Auto Arborist rested on far more data and on end-to-end fine-tuning. Fine-tuning at least the final blocks appears necessary.", { after: 0 }));

children.push(h2("6.4", "Implications for Urban Forest Monitoring"));
children.push(body("A classifier at 15-20% accuracy is not operationally useful for per-tree identification, and we do not claim otherwise. The quantification framing is more promising in principle: a weak classifier can still support prevalence tracking when the test distribution stays close to the training distribution, which may suffice for a municipality monitoring its species mix against periodic ground-truth samples. Our own figures do not yet demonstrate this, because they were measured on balanced test sets.", { after: 0 }));

/* =========================================================================
   7 LIMITATIONS
   ========================================================================= */
children.push(h1(7, "Limitations"));

children.push(body("The following limitations bound every claim above.", { after: 80 }));
children.push(numbered(1, [t("Architectural, not temporal. ", { bold: true }), t("The best result ran in single-frame fallback because the overhead time-series manifest was not built in time. The multi-temporal hypothesis is untested, and we preregister the NAIP and Sentinel-2 fetch as a follow-up experiment.")]));
children.push(numbered(2, [t("Gating is not significant. ", { bold: true }), t("Cross-attention gating reaches p = 0.088 and soft gating shows no gain at all (16.3%, p = 0.540). Without oracle supervision for match quality, the gate relies on noisy geometric metadata.")]));
children.push(numbered(3, [t("Transfer collapses. ", { bold: true }), t("Cross-city accuracies of 10.4-13.2% are consistent in direction with prior reports of a within-city to cross-city drop, but the absolute floor is much lower. Frozen features are insufficient at species level.")]));
children.push(numbered(4, [t("The combined head does not compose. ", { bold: true }), t("Gating over attention pooling (17.8%) underperforms attention pooling alone (19.5%); the two mechanisms address overlapping variance, and the extra parameters cost more than they return.")]));
children.push(numbered(5, [t("Quantification is partly artifactual. ", { bold: true }), t("Low classify-and-count error follows from balanced test sets, and adjusted counting fails because the near-chance confusion matrix is near-singular. Reliable quantification needs a stronger classifier or distribution-matching estimators.")]));
children.push(numbered(6, [t("No oracle-gate upper bound. ", { bold: true }), t("Manual labeling of 100 pairs for whether the street-level image shows the target tree was planned but not completed. That bound would separate “gating does not help” from “our gate features are inadequate.”")]));

/* =========================================================================
   8 CONCLUSION
   ========================================================================= */
children.push(h1(8, "Conclusion"));

children.push(body("We presented GeoTree, a benchmark and method suite for urban tree species classification from paired aerial and street-level imagery with frozen DINOv2 features. Attention-based multi-view pooling improves significantly on a modality-dropout baseline within a city (19.5% against 15.4%, p = 0.004), match-aware gating is marginal (18.4%, p = 0.088), cross-city transfer collapses to near chance, the combined architecture does not compose, and the multi-temporal hypothesis remains untested.", { after: 120 }));

children.push(body("The value of the work lies less in the absolute accuracies than in three transferable elements: a principled treatment of variable image quality through geometric match features and graceful fallback to a single modality, applicable to any paired sensing problem; a quantification framing that moves the target from per-tree accuracy to population-level prevalence; and an open benchmark with strict pose filters, spatial blocking, and a quantification protocol. We preregister two follow-up experiments: construction of the satellite time-series manifest with a rerun of the temporal track, and completion of the oracle-gate labeling with the corresponding upper-bound analysis. We invite replication with fine-tuned backbones, which we expect to improve both within-city and cross-city performance substantially.", { after: 160 }));

/* Acknowledgments: run-in heading, not a numbered section */
children.push(para([
  t("Acknowledgments. ", { bold: true }),
  t("Tree inventory data are published under CC0 by the New York City Department of Parks and Recreation, the San Francisco Department of Public Works, and the District of Columbia. Aerial imagery is from the USDA National Agriculture Imagery Program and is in the public domain. Street-level imagery is © Mapillary contributors and is used under CC BY-SA 4.0. This research received no external funding."),
], { before: 200, after: 120 }));

children.push(para([
  t("Disclosure of Interests. ", { bold: true }),
  t("The authors declare that they have no competing interests relevant to the content of this paper."),
], { after: 120 }));

children.push(para([
  t("Data and Code Availability. ", { bold: true }),
  t("Benchmark manifests, split definitions, head weights, and evaluation scripts are available at [repository URL]."),
], { after: 200 }));

/* =========================================================================
   REFERENCES  (Basic style, numbering: Content Only)
   ========================================================================= */
children.push(new Paragraph({
  children: [t("References", { bold: true, size: H1 })],
  heading: HeadingLevel.HEADING_1,
  alignment: AlignmentType.LEFT,
  spacing: { before: 280, after: 140, line: 240 },
  keepNext: true,
}));

const refs = [
  "Nowak, D.J., Greenfield, E.J.: US urban forest statistics, values, and projections. J. For. 116(2), 164-177 (2018)",
  "McPherson, E.G., van Doorn, N., de Goede, J.: Structure, function and value of street trees in California, USA. Urban For. Urban Green. 17, 104-115 (2016)",
  "New York City Department of Parks and Recreation: 2015 Street Tree Census. New York (2016)",
  "Beery, S., Wu, G., Edwards, T., et al.: Auto Arborist: using backyard-scale visual sensing to map urban trees. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 21452-21462 (2022)",
  "Branson, S., Wegner, J.D., Hall, D., Lang, N., Schindler, K., Perona, P.: From Google Maps to a fine-grained catalog of street trees. ISPRS J. Photogramm. Remote Sens. 135, 13-30 (2018)",
  "Gonzalez, P., Castano, A., Chawla, N.V., del Coz, J.J.: A review on quantification learning. ACM Comput. Surv. 50(5), 1-40 (2017)",
  "Vaz, A.F., Izbicki, R., Stern, R.B.: Quantification under prior probability shift: the ratio estimator and its extensions. J. Mach. Learn. Res. 20(79), 1-33 (2019)",
  "Oquab, M., Darcet, T., Moutakanni, T., et al.: DINOv2: learning robust visual features without supervision. Trans. Mach. Learn. Res. (2024)",
  "Wegner, J.D., Branson, S., Hall, D., Schindler, K., Perona, P.: Cataloging public objects using aerial and street-level images - urban trees. In: Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 6014-6023 (2016)",
  "Goeau, H., Bonnet, P., Joly, A.: Plant identification based on noisy web data: the amazing performance of deep learning. In: CLEF Working Notes (2017)",
  "Van Horn, G., Mac Aodha, O., Song, Y., et al.: The iNaturalist species classification and detection dataset. In: Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 8769-8778 (2018)",
  "Garnot, V.S.F., Landrieu, L.: Panoptic segmentation of satellite image time series with convolutional temporal attention networks. In: Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), pp. 4872-4881 (2021)",
  "Tarasiou, M., Chavez, E., Zafeiriou, S.: ViTs for SITS: vision transformers for satellite image time series. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 10418-10428 (2023)",
  "Forman, G.: Quantifying counts and costs via classification. Data Min. Knowl. Discov. 17(2), 164-206 (2008)",
  "Gonzalez-Castro, V., Alaiz-Rodriguez, R., Alegre, E.: Class distribution estimation based on the Hellinger distance. Inf. Sci. 218, 146-164 (2013)",
  "Boryan, C., Yang, Z., Mueller, R., Craig, M.: Monitoring US agriculture: the US Department of Agriculture, National Agricultural Statistics Service, Cropland Data Layer program. Geocarto Int. 26(5), 341-358 (2011)",
  "Arevalo, J., Solorio, T., Montes-y-Gomez, M., Gonzalez, F.A.: Gated multimodal units for information fusion. In: International Conference on Learning Representations Workshop Track (2017)",
  "Perez-Rua, J.M., Vielzeuf, V., Pateux, S., Baccouche, M., Jurie, F.: MFAS: multimodal fusion architecture search. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 6966-6975 (2019)",
  "Vaswani, A., Shazeer, N., Parmar, N., et al.: Attention is all you need. In: Advances in Neural Information Processing Systems, vol. 30, pp. 5998-6008 (2017)",
];
refs.forEach((r, i) => children.push(reference(i + 1, r)));

/* =========================================================================
   DOCUMENT
   ========================================================================= */
const doc = new Document({
  creator: AUTHORS,
  title: "GeoTree: Match-Aware Multi-View Fusion for Urban Tree Species Classification and Quantification",
  description: "IRIS 2027 final paper, Springer LNEE proceedings layout",
  styles: {
    default: {
      document: { run: { font: FONT, size: BODY }, paragraph: { spacing: { line: 240 } } },
      heading1: { run: { font: FONT, size: H1, bold: true, color: "000000" } },
      heading2: { run: { font: FONT, size: BODY, bold: true, color: "000000" } },
    },
  },
  sections: [{
    properties: {
      page: {
        size: { width: PAGE_W, height: PAGE_H },
        margin: { top: MARGIN_Y, bottom: MARGIN_Y, left: MARGIN_X, right: MARGIN_X, header: 0, footer: 0, gutter: 0 },
      },
    },
    children,
  }],
});

const outDir = path.join(__dirname, "IRIS2027_submission");
fs.mkdirSync(outDir, { recursive: true });
const outPath = path.join(outDir, "GeoTree_IRIS2027.docx");
Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(outPath, buf);
  console.log("wrote " + outPath + " (" + buf.length + " bytes)");
});
