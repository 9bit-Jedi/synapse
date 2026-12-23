# P2/P3 results

P2/P3 status: partial (one merged ranking, strict video fit deployed; gate groups image and pdf: pdf gap 0.070 misses the 0.03 target; bge tested as a dense rerank feature and dropped)
Targets (all numbers come from ONE merged ranking: image, pdf and video probabilities fitted with strict labels):
- Gate (image, pdf; worst of gap to the row's own oracle and gap to the fixed raw oracle) <= 0.03: image 0.000; pdf 0.070 (mixed Recall@10 0.910 vs 0.980 pdf-only oracle) -> fail, worst gated group = pdf (source: this file, P2a summary; P3b/P3c table, row 2)
- image+pdf-v2 is now a diagnostic, not a gate: the cross-modal set was rebuilt from the 80 COCO object category names that are also PDF titles, and only 13 of the 80 are (13 queries, under 100). New metric from the single ranking, each against the single-modality oracle ranking: relevant PDF in the top 10 for 0.923 of the queries (pdf-only oracle 1.000, gap +0.077); at least one relevant image in the top 10 for 1.000 (image-only oracle 1.000, gap 0.000). Recall@10 0.700 [0.554-0.838], equal to its own oracle (deployed params; the fold-fit table shows 0.685) (source: this file, P3a section; P3b/P3c table)
- Diagnostics, not gated: video-class Recall@10 0.114 vs oracle 0.435, video-strict 0.033, image+pdf (13 queries from the original set) 0.521. Videos rarely surface under this rule (source: P3b/P3c table, row 2)
- P3c variant (row 2 + cross-modal queries in the fit): not kept. pdf drops 0.025 (0.910 to 0.885 with the 13 new queries) and the worst gated gap worsens (0.095 vs 0.070) (source: P3b/P3c table, row 5)
- P3d bge as a dense rerank feature (first cross set of 139 queries; results_p3d.md): worst gated gap 0.075 vs 0.070 without bge, improvement -0.005 (< 0.02), so bge is dropped and the pdf gap is a known limit. Pdf-only pool Recall@10: BM25 + CLIP z-average 0.980, BM25 + CLIP + bge 0.960, BM25 + bge 0.910, bge on the BM25 top-10 only 0.880, BM25 only 0.910. Candidate set: 5,161 unique BM25 top-10 chunks over 852 queries, embedded at 256 tokens at 8.4 chunks/s (load 12 to 14, niced). Query-side bge cost (1 query + 10 chunks, 256 tokens, 8 threads, 100 queries): p50 2,514 ms, p95 3,012 ms under load, far above the 500 ms search target; not measured on a quiet machine (source: data/eval/results_p3d.md; embed_bge_candidates.py log)
- Video baseline for a stronger video model, 300 Charades queries, out of fold: 60.3% of queries have at least one video in the top 10; video holds 25.7% of all top-10 slots; video Recall@10 (strict label) 0.033. For the 200 image queries video holds 2.1% of slots, for the 200 pdf queries 0.3% (source: this file, "Video baseline" section)
- Calibration of the top-10 probabilities: ECE 0.007 to 0.010 per row, but it says little: for the full-feature row 6,147 of the 7,000 top-10 slots (88%) fall in the lowest bin (0.0-0.1); bin counts are in the ECE table (source: this file, ECE section)
- Top-5 confidence model reliability (out of fold, 5 bins, predicted vs actual top-5 hit rate): 0.2-0.4: 387 queries, 0.286 vs 0.274; 0.4-0.6: 87, 0.484 vs 0.540; 0.6-0.8: 60, 0.692 vs 0.717; 0.8-1.0: 176, 0.951 vs 0.920 (0.0-0.2 has 3 queries). At the 0.5 line: coverage 0.376, hit rate 0.832 above and 0.310 below. That split is mostly video queries (almost always below the line, hit rate near 0) versus the rest; inside the image group the hit rate is 0.927 above vs 0.776 below, inside the pdf group 0.898 vs 0.761 (source: this file, Confidence section)
Correction kept from the earlier report: P2a used to score each group with its own label scheme's matrix (image and pdf from the strict fit, video-class from the class fit), so the old gaps (pdf 0.070, video-class 0.004) came from two different rankings. The class-fit video rule, deployed before, gave image 0.785 and pdf 0.725 with video in 60 to 71% of the top-10 slots (P3b row 1). All numbers now come from one ranking (the user chose the strict video fit).
Measured vs assumed: measured = all recalls, gaps, ECE, confidence, video baseline (713 original queries + the cross-modal queries, 2-fold out-of-fold fits, bootstrap 1,000 resamples, seed 0). Assumed = cross-modal labels are caption matches on the category name or plural (a category name can have another sense, such as mouse, bear, orange, apple; images that show the object without the word are unlabelled; not hand-checked); BM25 IDF normaliser from simple lowercase tokens; video-class queries without a class label (19) use strict labels; the deployed params are fitted on all 713 original queries, the P3b/P3c table uses fold fits, so numbers differ slightly.
Commands run (repo root, .venv): python scripts/v2/eval_p2.py (239 s); python scripts/v2/eval_p3a.py; python scripts/v2/make_cross_queries.py; python scripts/v2/eval_p3b.py (911 s); python scripts/v2/embed_bge_candidates.py (617 s embedding, niced); python scripts/v2/eval_p3d.py (rerun of the P3d table, same numbers as the first run); machine load 9 to 23 from other jobs (an Ollama server and another project's job were left alone).
Changed files: scripts/v2/make_cross_queries.py (80 COCO categories), eval_p3a.py (new gate metric), eval_p3b.py (new gate rule; bge code removed), eval_p2.py (ECE bin counts, confidence reliability), embed_bge_candidates.py and eval_p3d.py (new); data/eval/queries_cross_v2.jsonl (rebuilt, 13 queries), queries_cross_v2_wordmatch139.jsonl (the first set, renamed with mv, not deleted), p3d_bge_feature.npz, p3d_bge_chunks.npz, results_p3d.md, results_p2.md; plan.md.
Deviations from brief: (1) The 5,700 chunks cached by the full-index bge run were not reused: they were embedded at 512 tokens, the P3d run uses 256, and mixing would be inconsistent. (2) The candidate union is 5,161 chunks, below the 6 to 8 thousand that was expected. (3) The P3d numbers come from the first (139-query) cross-modal set, because the bge features were built for that query list; the gated groups image and pdf do not depend on the cross set. (4) Latency in data/eval/latency_p4a.json was timed with the earlier class-video rule; the compute path is the same, not re-timed.
Open issues / next suggestion: pdf gap 0.070 is a known limit (images outrank the right PDF in the mixed pool although pdf-only reaches 0.980); bge does not help it. The cross-modal diagnostic has only 13 queries, so its 95% interval on Recall@10 is about +-0.14; a larger label-clean cross-modal set needs hand labelling.

## P2a summary: Recall@10 gap to oracle (smaller is better). Cell = gap to the row's own oracle / gap to the fixed raw oracle

Own oracle = the same probabilities restricted to the true modality(ies). Fixed oracle = P1 true-modality-only values: image 0.950, pdf 0.980, video-strict 0.117, video-class 0.435, image+pdf 0.644. One merged ranking per row (video probability fitted with strict labels), every group is scored from it. Gate = worst of both gaps over image and pdf here (image+pdf-v2 is gated in the P3 sections). Diagnostics: video-strict and video-class (videos rarely surface under this rule) and image+pdf (13 queries).

| row | image | pdf | video-strict | video-class | image+pdf | worst gated gap (group) |
|---|---|---|---|---|---|---|
| Platt, CLIP only (P1 reference: v1 3-page pdf) | +0.000 / +0.000 | +0.115 / +0.235 | +0.083 / +0.084 | +0.315 / +0.315 | +0.000 / +0.031 | +0.235 (pdf) |
| Platt on raw CLIP cosine (no z-score) | +0.000 / +0.000 | +0.110 / +0.230 | +0.083 / +0.084 | +0.314 / +0.314 | +0.000 / +0.023 | +0.230 (pdf) |
| logistic, CLIP features only (image: clip; video: frame + 8 s window; pdf: all-pages clip) | +0.000 / +0.000 | +0.100 / +0.225 | +0.077 / +0.084 | +0.311 / +0.316 | +0.000 / +0.031 | +0.225 (pdf) |
| logistic, full features (pdf adds BM25 raw and BM25 / sum of query-term IDF) | +0.000 / +0.000 | +0.070 / +0.070 | +0.077 / +0.084 | +0.316 / +0.321 | +0.000 / +0.123 | +0.070 (pdf) |
| logistic, full features + query-level modality maxima (best raw CLIP score of the query in each modality) | +0.005 / +0.005 | +0.080 / +0.105 | +0.060 / +0.067 | +0.268 / +0.270 | +0.000 / +0.077 | +0.105 (pdf) |

Best row: **logistic, full features (pdf adds BM25 raw and BM25 / sum of query-term IDF)**, worst gated-group gap +0.070 (acceptance <= 0.03, report if <= 0.05). video-class and video-strict are diagnostics (video-strict: about 1 relevant clip among many that match the sentence).

## Per group: Recall@10 [95% CI] / own oracle / intrusion

| row | image | pdf | video-strict | video-class | image+pdf |
|---|---|---|---|---|---|
| Platt, CLIP only (P1 reference: v1 3-page pdf) | 0.950 [0.915-0.980] / 0.950 / 0.019 | 0.745 [0.685-0.805] / 0.860 / 0.353 | 0.033 [0.013-0.057] / 0.117 / 0.743 | 0.120 [0.100-0.141] / 0.435 / 0.747 | 0.613 [0.461-0.781] / 0.613 / 0.023 |
| Platt on raw CLIP cosine (no z-score) | 0.950 [0.915-0.980] / 0.950 / 0.018 | 0.750 [0.690-0.805] / 0.860 / 0.355 | 0.033 [0.013-0.057] / 0.117 / 0.745 | 0.121 [0.100-0.143] / 0.435 / 0.750 | 0.621 [0.468-0.775] / 0.621 / 0.015 |
| logistic, CLIP features only (image: clip; video: frame + 8 s window; pdf: all-pages clip) | 0.950 [0.920-0.980] / 0.950 / 0.022 | 0.755 [0.695-0.815] / 0.855 / 0.333 | 0.033 [0.013-0.057] / 0.110 / 0.738 | 0.119 [0.098-0.140] / 0.430 / 0.743 | 0.613 [0.471-0.772] / 0.613 / 0.015 |
| logistic, full features (pdf adds BM25 raw and BM25 / sum of query-term IDF) | 0.950 [0.920-0.980] / 0.950 / 0.029 | 0.910 [0.865-0.945] / 0.980 / 0.361 | 0.033 [0.013-0.053] / 0.110 / 0.743 | 0.114 [0.093-0.136] / 0.430 / 0.749 | 0.521 [0.362-0.675] / 0.521 / 0.008 |
| logistic, full features + query-level modality maxima (best raw CLIP score of the query in each modality) | 0.945 [0.910-0.970] / 0.950 / 0.157 | 0.875 [0.830-0.915] / 0.955 / 0.469 | 0.050 [0.027-0.077] / 0.110 / 0.594 | 0.165 [0.143-0.190] / 0.432 / 0.609 | 0.567 [0.424-0.715] / 0.567 / 0.008 |

## ECE (10 bins) of the probabilities of the top-10 results

Pooled over the image, pdf and video-strict queries (image+pdf is only 13 queries, video-class repeats the video queries) scored from the one merged ranking, strict labels. Confidence = merged probability of a top-10 result, outcome = relevant (1) or not (0). ECE = sum over bins of (share of results in the bin) x |mean probability - share relevant|.

| row | ECE | mean probability | share relevant | top-10 slots per bin (0.0-0.1, 0.1-0.2, ..., 0.9-1.0) |
|---|---|---|---|---|
| Platt, CLIP only (P1 reference: v1 3-page pdf) | 0.009 | 0.050 | 0.050 | 6175 / 411 / 162 / 85 / 48 / 44 / 27 / 27 / 13 / 8 |
| Platt on raw CLIP cosine (no z-score) | 0.008 | 0.050 | 0.050 | 6177 / 416 / 157 / 87 / 48 / 44 / 28 / 24 / 12 / 7 |
| logistic, CLIP features only (image: clip; video: frame + 8 s window; pdf: all-pages clip) | 0.007 | 0.051 | 0.050 | 6155 / 405 / 182 / 88 / 53 / 43 / 29 / 27 / 11 / 7 |
| logistic, full features (pdf adds BM25 raw and BM25 / sum of query-term IDF) | 0.010 | 0.057 | 0.055 | 6147 / 372 / 154 / 84 / 52 / 46 / 44 / 45 / 25 / 31 |
| logistic, full features + query-level modality maxima (best raw CLIP score of the query in each modality) | 0.008 | 0.062 | 0.054 | 6091 / 381 / 137 / 96 / 71 / 56 / 46 / 47 / 42 / 33 |

## Confidence: probability that the top-5 list contains a relevant result

Query-level logistic on (top-1 merged probability, top-1 minus top-5 merged probability), fitted on the other fold; merged probabilities are out of fold (one ranking, strict labels for every modality). Abstain line: confidence < 0.5 -> low confidence. Coverage = queries with confidence >= 0.5 / queries of the fold. Hit rate = queries whose top 5 contain a relevant result / queries in the group.

| fold | queries | coverage | top-5 hit rate at or above the line | top-5 hit rate below the line | overall top-5 hit rate | mean confidence |
|---|---|---|---|---|---|---|
| 0 | 357 | 0.322 | 0.887 (115) | 0.314 (242) | 0.499 | 0.469 |
| 1 | 356 | 0.430 | 0.791 (153) | 0.305 (203) | 0.514 | 0.547 |
| both | 713 | 0.376 | 0.832 (268) | 0.310 (445) | 0.506 | 0.508 |

Per query group (both folds):

| group | queries | coverage | hit rate at or above the line | hit rate below the line | mean confidence |
|---|---|---|---|---|---|
| image | 200 | 0.620 | 0.927 (124) | 0.776 (76) | 0.656 |
| pdf | 200 | 0.540 | 0.898 (108) | 0.761 (92) | 0.619 |
| video-class | 281 | 0.082 | 0.000 (23) | 0.023 (258) | 0.325 |
| image+pdf | 13 | 0.846 | 1.000 (11) | 1.000 (2) | 0.768 |

## Video baseline in the one merged ranking (out of fold, strict labels)

Share of queries with at least one video in the top 10, and share of all top-10 slots held by video clips. The 300 Charades queries are the baseline for a stronger video model.

| query group | queries | at least one video in top 10 | share of top-10 slots that are video | video Recall@10 (strict) |
|---|---|---|---|---|
| 300 Charades queries | 300 | 0.603 | 0.257 | 0.033 |
| image queries | 200 | 0.110 | 0.021 | 0.950 |
| pdf queries | 200 | 0.015 | 0.003 | 0.910 |

### Reliability of the top-5 confidence model (out of fold, 5 equal-width bins of the predicted probability)

| predicted bin | queries | mean predicted | actual top-5 hit rate |
|---|---|---|---|
| 0.0-0.2 | 3 | 0.132 | 1.000 |
| 0.2-0.4 | 387 | 0.286 | 0.274 |
| 0.4-0.6 | 87 | 0.484 | 0.540 |
| 0.6-0.8 | 60 | 0.692 | 0.717 |
| 0.8-1.0 | 176 | 0.951 | 0.920 |

Assumption: coverage and hit rates depend on this 713-query mix (200 image, 200 pdf, 300 video, 13 cross); video-class queries without a class label (19) fall back to strict labels here.


features: pdf BM25 normaliser = sum over the query's unique terms of ln(1 + (N - df + 0.5)/(df + 0.5)), N = 67754 chunks, df from lowercase word tokens (assumption: differs slightly from LanceDB's stemmer and stop words).
run time of eval_p2.py: 239 s
<!-- P3a -->
## P3a real cross-modal queries (group image+pdf-v2, strict labels)

13 queries from make_cross_queries.py: the 80 COCO object category names (hard-coded) that are also Wikipedia titles among our 999 PDFs; 4 fixed templates by position in the sorted category list. Relevant = that PDF + every image whose captions contain the category name or its plural (name + s/es): 24.8 relevant documents per query on average (min 11, max 56). No query equals a caption. The queries were not used in any fit: the rule was fitted on the original 713 queries. Caveats: a category name can have another sense in a caption (mouse, bear, orange, apple) and images that show the object without the word are unlabelled (recall is understated); labels were not hand-checked. This replaces the first 139-query word-match set (queries_cross_v2_wordmatch139.jsonl), whose labels were weak in a reviewer's hand check (4 of 10 on topic).

| row | Recall@10 [95% CI] | NDCG@10 [95% CI] |
|---|---|---|
| deployed rule (full-feature logistic, strict video fit), mixed pool | 0.700 [0.554-0.838] | 0.732 [0.586-0.862] |
| own oracle: same probabilities, image + pdf documents only | 0.700 [0.554-0.838] | 0.732 [0.586-0.862] |
| fixed raw oracle: raw CLIP cosines z-scored per modality, image + pdf only | 0.708 [0.538-0.854] | 0.754 [0.606-0.877] |

Gate metric (replaces Recall@10 gap, which could not fail because the oracle only removes video): two shares from the single ranking, each against the single-modality oracle ranking (same probabilities, only that modality's documents):
- relevant PDF in the top 10: 0.923 (pdf-only oracle 1.000), gap +0.077
- at least one relevant image in the top 10: 1.000 (image-only oracle 1.000), gap +0.000
Worst of the two gaps: +0.077. n = 13 < 100, so this group is not gated (diagnostic only).
Intrusion (video clips in the rule's top 10 / all top-10 slots): 0.000.

### 13 queries (all of them) with relevant counts, to check by eye

| query | relevant PDF | relevant images | Recall@10 (rule) |
|---|---|---|---|
| photos and facts about oven | pdf:Oven | 11 | 0.60 |
| airplane | pdf:Airplane | 24 | 0.50 |
| what does book look like | pdf:Book | 12 | 0.30 |
| train | pdf:Train | 32 | 0.80 |
| photos and facts about bicycle | pdf:Bicycle | 11 | 0.80 |
| knife | pdf:Knife | 10 | 0.20 |
| pictures and information about car | pdf:Car | 55 | 0.70 |
| cat | pdf:Cat | 41 | 0.40 |
| photos and facts about clock | pdf:Clock | 21 | 1.00 |
| pictures and information about sheep | pdf:Sheep | 15 | 1.00 |
| what does pizza look like | pdf:Pizza | 18 | 1.00 |
| pictures and information about horse | pdf:Horse | 12 | 0.80 |
| what does dog look like | pdf:Dog | 47 | 1.00 |

run time of eval_p3a.py: 4 s (after model and table loading)
<!-- P3b -->
## P3b/P3c fusion variants on the gated groups

Every query is predicted by a fit on the other fold (original queries by original folds, cross-modal queries by position parity). The numbers differ slightly from the deployed rule, which is fitted on all 713 queries. Gated groups: image, pdf. Diagnostics: image+pdf-v2, video-class, video-strict, image+pdf. image+pdf-v2 has 13 queries (the 80 COCO category names that are also PDF titles; labels = caption match on the category name or its plural), fewer than 100, so it is a diagnostic, not a gate. Its cell shows two gaps from the single ranking, each against the matching single-modality oracle ranking (same probabilities, only that modality's documents): the relevant PDF is in the top 10, and at least one relevant image is in the top 10. Other cells = gap to the row's own oracle / gap to the fixed raw oracle (image 0.950, pdf 0.980, video-class 0.435, video-strict 0.117, image+pdf 0.644). Label caveat for image+pdf-v2: a category name can have another sense in a caption (for example mouse, bear, orange, apple) and images that show the object without the word are unlabelled; not hand-checked.

| row | image | pdf | image+pdf-v2 | video-class | video-strict | image+pdf | worst gated gap (group) | Recall@10 drop vs row 2 (positive = worse) | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 1. current rule (video: class-label fit; fit on original queries) | +0.165 / +0.165 | +0.255 / +0.255 | pdf +0.231 / image +0.462 | +0.004 / +0.002 | +0.000 / -0.003 | +0.231 / +0.354 | +0.255 (pdf) | image +0.165, pdf +0.185 | rejected (a gated group drops > 0.02 vs row 2) |
| 2. video probability fitted with strict labels | +0.000 / +0.000 | +0.070 / +0.070 | pdf +0.000 / image +0.000 | +0.316 / +0.321 | +0.077 / +0.084 | +0.000 / +0.123 | +0.070 (pdf) | image +0.000, pdf +0.000 | ok |
| 3. video class-fit probability x (mean strict / mean class relevant per video query, from the fit fold) | +0.000 / +0.000 | +0.070 / +0.070 | pdf +0.000 / image +0.000 | +0.380 / +0.378 | +0.093 / +0.090 | +0.000 / +0.123 | +0.070 (pdf) | image +0.000, pdf +0.000 | ok |
| 4. current features, cross-modal queries added to the fit (other fold) | +0.120 / +0.120 | +0.250 / +0.250 | pdf +0.231 / image +0.308 | +0.009 / +0.007 | +0.000 / -0.003 | +0.176 / +0.283 | +0.250 (pdf) | image +0.120, pdf +0.180 | rejected (a gated group drops > 0.02 vs row 2) |
| 5. row 2 (strict video fit) + cross-modal queries added to the fit (other fold) | +0.000 / +0.000 | +0.095 / +0.095 | pdf +0.154 / image +0.000 | +0.369 / +0.374 | +0.083 / +0.090 | +0.000 / +0.107 | +0.095 (pdf) | image +0.000, pdf +0.025 | rejected (a gated group drops > 0.02 vs row 2) |

Deployed rule: row 2 (one merged ranking, video probability fitted with strict labels), per the user decision. Variant 5 is kept only if no gated group (the gated groups) drops more than 0.02 and the worst gated gap improves: **not kept** (worst gated gap +0.095 vs +0.070). video-class and video-strict are diagnostics: videos rarely surface under this rule. Rows 1, 3 and 4 are the earlier P3b rows, shown for history (row 1 = the class-fit video rule that was deployed before).

### Recall@10 [95% CI] / video intrusion (video clips in top-10 slots / all slots) by group

| row | image | pdf | image+pdf-v2 | video-class | video-strict | image+pdf |
|---|---|---|---|---|---|---|
| 1. current rule (video: class-label fit; fit on original queries) | 0.785 [0.725-0.840] / 0.603 | 0.725 [0.665-0.790] / 0.712 | 0.331 [0.154-0.546] / 0.615 | 0.433 [0.405-0.464] / 0.009 | 0.120 [0.087-0.160] / 0.009 | 0.290 [0.192-0.390] / 0.592 |
| 2. video probability fitted with strict labels | 0.950 [0.915-0.980] / 0.029 | 0.910 [0.865-0.950] / 0.361 | 0.685 [0.507-0.838] / 0.000 | 0.114 [0.094-0.134] / 0.749 | 0.033 [0.017-0.053] / 0.743 | 0.521 [0.377-0.680] / 0.008 |
| 3. video class-fit probability x (mean strict / mean class relevant per video query, from the fit fold) | 0.950 [0.920-0.975] / 0.021 | 0.910 [0.870-0.950] / 0.361 | 0.685 [0.523-0.846] / 0.000 | 0.057 [0.042-0.074] / 0.891 | 0.027 [0.010-0.047] / 0.888 | 0.521 [0.370-0.671] / 0.000 |
| 4. current features, cross-modal queries added to the fit (other fold) | 0.830 [0.780-0.880] / 0.499 | 0.730 [0.665-0.795] / 0.705 | 0.423 [0.231-0.608] / 0.485 | 0.428 [0.398-0.458] / 0.019 | 0.120 [0.083-0.160] / 0.018 | 0.361 [0.238-0.494] / 0.485 |
| 5. row 2 (strict video fit) + cross-modal queries added to the fit (other fold) | 0.950 [0.920-0.975] / 0.009 | 0.885 [0.835-0.925] / 0.441 | 0.685 [0.515-0.839] / 0.000 | 0.061 [0.047-0.076] / 0.875 | 0.027 [0.010-0.047] / 0.872 | 0.537 [0.385-0.696] / 0.000 |

### image+pdf-v2 diagnostic (n = 13): share of queries with the relevant PDF / at least one relevant image in the top 10 (single ranking vs single-modality oracle ranking)

| row | PDF in top 10 (ranking / pdf-only oracle) | relevant image in top 10 (ranking / image-only oracle) |
|---|---|---|
| 1. current rule (video: class-label fit; fit on original queries) | 0.692 [0.462-0.923] / 0.923 | 0.538 [0.306-0.769] / 1.000 |
| 2. video probability fitted with strict labels | 0.923 [0.769-1.000] / 0.923 | 1.000 [1.000-1.000] / 1.000 |
| 3. video class-fit probability x (mean strict / mean class relevant per video query, from the fit fold) | 0.923 [0.769-1.000] / 0.923 | 1.000 [1.000-1.000] / 1.000 |
| 4. current features, cross-modal queries added to the fit (other fold) | 0.769 [0.538-1.000] / 1.000 | 0.692 [0.462-0.923] / 1.000 |
| 5. row 2 (strict video fit) + cross-modal queries added to the fit (other fold) | 0.846 [0.615-1.000] / 1.000 | 1.000 [1.000-1.000] / 1.000 |

Note: intrusion in this table counts slots outside the group's allowed modalities (video-class: non-video; image+pdf-v2: video slots).

run time of eval_p3b.py: 286 s (after model and table loading)
