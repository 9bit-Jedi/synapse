# P3d: bge cosine as a dense rerank feature (first cross-modal set, 139 caption word-match queries)

## P3b/P3c fusion variants on the gated groups

Every query is predicted by a fit on the other fold (original queries by original folds, cross-modal queries by position parity). The numbers differ slightly from the deployed rule, which is fitted on all 713 queries. Gated groups: image, pdf, image+pdf-v2 (n = 139). Diagnostics: video-class, video-strict, image+pdf (13 queries). Gap cells = gap to the row's own oracle / gap to the fixed raw oracle (image 0.950, pdf 0.980, video-class 0.435, image+pdf-v2 0.374, video-strict 0.117, image+pdf 0.644). Label caveats for image+pdf-v2: relevance is a caption word match (images that show the topic without the word are unlabelled; abstract titles such as time, number, silver, design give weak labels); labels were not checked by hand.

| row | image | pdf | image+pdf-v2 | video-class | video-strict | image+pdf | worst gated gap (group) | Recall@10 drop vs row 2 (positive = worse) | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 1. current rule (video: class-label fit; fit on original queries) | +0.165 / +0.165 | +0.255 / +0.255 | +0.199 / +0.177 | +0.004 / +0.002 | +0.000 / -0.003 | +0.231 / +0.354 | +0.255 (pdf) | image +0.165, pdf +0.185, image+pdf-v2 +0.199 | rejected (a gated group drops > 0.02 vs row 2) |
| 2. video probability fitted with strict labels | +0.000 / +0.000 | +0.070 / +0.070 | +0.000 / -0.022 | +0.316 / +0.321 | +0.077 / +0.084 | +0.000 / +0.123 | +0.070 (pdf) | image +0.000, pdf +0.000, image+pdf-v2 +0.000 | ok |
| 3. video class-fit probability x (mean strict / mean class relevant per video query, from the fit fold) | +0.000 / +0.000 | +0.070 / +0.070 | +0.000 / -0.022 | +0.380 / +0.378 | +0.093 / +0.090 | +0.000 / +0.123 | +0.070 (pdf) | image +0.000, pdf +0.000, image+pdf-v2 +0.000 | ok |
| 4. current features, cross-modal queries added to the fit (other fold) | +0.080 / +0.080 | +0.240 / +0.250 | +0.107 / +0.108 | +0.010 / +0.014 | +0.003 / -0.003 | +0.110 / +0.202 | +0.250 (pdf) | image +0.080, pdf +0.180, image+pdf-v2 +0.130 | rejected (a gated group drops > 0.02 vs row 2) |
| 5. row 2 (strict video fit) + cross-modal queries added to the fit (other fold) | +0.000 / +0.000 | +0.145 / +0.155 | +0.000 / +0.001 | +0.391 / +0.404 | +0.097 / +0.104 | +0.000 / +0.092 | +0.155 (pdf) | image +0.000, pdf +0.085, image+pdf-v2 +0.023 | rejected (a gated group drops > 0.02 vs row 2) |
| 6. row 2 + bge cosine on pdf (dense rerank of each query's BM25 top-10 chunks) | +0.000 / +0.000 | +0.050 / +0.075 | +0.000 / -0.020 | +0.318 / +0.323 | +0.077 / +0.084 | +0.000 / +0.084 | +0.075 (pdf) | image +0.000, pdf +0.005, image+pdf-v2 +0.002 | ok |

P3d (bge as a dense rerank feature, row 6): worst gated gap +0.075 (pdf) vs +0.070 for row 2, improvement -0.005; threshold for discussing a full bge index: improvement >= 0.02: **not reached**. Candidate chunks: 5161 unique BM25 top-10 chunks over 852 queries, embedded at 256 tokens.


Deployed rule: row 2 (one merged ranking, video probability fitted with strict labels), per the user decision. Variant 5 is kept only if no gated group (image, pdf, image+pdf-v2) drops more than 0.02 and the worst gated gap improves: **not kept** (worst gated gap +0.155 vs +0.070). video-class and video-strict are diagnostics: videos rarely surface under this rule. Rows 1, 3 and 4 are the earlier P3b rows, shown for history (row 1 = the class-fit video rule that was deployed before).

### Recall@10 [95% CI] / video intrusion (video clips in top-10 slots / all slots) by group

| row | image | pdf | image+pdf-v2 | video-class | video-strict | image+pdf |
|---|---|---|---|---|---|---|
| 1. current rule (video: class-label fit; fit on original queries) | 0.785 [0.725-0.840] / 0.603 | 0.725 [0.665-0.790] / 0.712 | 0.197 [0.158-0.238] / 0.676 | 0.433 [0.402-0.465] / 0.009 | 0.120 [0.083-0.160] / 0.009 | 0.290 [0.195-0.395] / 0.592 |
| 2. video probability fitted with strict labels | 0.950 [0.915-0.980] / 0.029 | 0.910 [0.870-0.945] / 0.361 | 0.396 [0.349-0.443] / 0.000 | 0.114 [0.094-0.136] / 0.749 | 0.033 [0.017-0.053] / 0.743 | 0.521 [0.368-0.680] / 0.008 |
| 3. video class-fit probability x (mean strict / mean class relevant per video query, from the fit fold) | 0.950 [0.920-0.980] / 0.021 | 0.910 [0.870-0.950] / 0.361 | 0.396 [0.349-0.441] / 0.000 | 0.057 [0.042-0.074] / 0.891 | 0.027 [0.010-0.047] / 0.888 | 0.521 [0.365-0.682] / 0.000 |
| 4. current features, cross-modal queries added to the fit (other fold) | 0.870 [0.825-0.915] / 0.437 | 0.730 [0.665-0.790] / 0.672 | 0.266 [0.221-0.306] / 0.467 | 0.421 [0.389-0.450] / 0.023 | 0.120 [0.083-0.157] / 0.022 | 0.442 [0.300-0.582] / 0.415 |
| 5. row 2 (strict video fit) + cross-modal queries added to the fit (other fold) | 0.950 [0.915-0.975] / 0.003 | 0.825 [0.775-0.875] / 0.507 | 0.373 [0.326-0.420] / 0.000 | 0.031 [0.021-0.042] / 0.934 | 0.013 [0.003-0.027] / 0.933 | 0.552 [0.408-0.698] / 0.000 |
| 6. row 2 + bge cosine on pdf (dense rerank of each query's BM25 top-10 chunks) | 0.950 [0.920-0.980] / 0.051 | 0.905 [0.865-0.945] / 0.467 | 0.394 [0.346-0.442] / 0.001 | 0.112 [0.091-0.132] / 0.755 | 0.033 [0.013-0.053] / 0.750 | 0.560 [0.426-0.706] / 0.015 |

### pdf group, pdf-only pool (999 documents, 200 queries; per-query z-average of the features; bge is 0 for documents without a BM25 top-10 chunk, so its z-score is a candidate-set signal)

| row | Recall@10 [95% CI] | NDCG@10 [95% CI] |
|---|---|---|
| BM25 + CLIP all pages (z-average, P1b reference) | 0.980 [0.960-0.995] | 0.837 [0.800-0.874] |
| BM25 + CLIP + bge on candidates (z-average) | 0.960 [0.930-0.985] | 0.836 [0.798-0.875] |
| BM25 + bge on candidates (z-average) | 0.910 [0.865-0.945] | 0.822 [0.778-0.868] |
| bge on BM25 top-10 candidates only | 0.880 [0.840-0.925] | 0.806 [0.760-0.852] |
| BM25 only | 0.910 [0.865-0.950] | 0.786 [0.738-0.829] |

Note: intrusion in this table counts slots outside the group's allowed modalities (video-class: non-video; image+pdf-v2: video slots).

run time of eval_p3b.py: 341 s (after model and table loading)
