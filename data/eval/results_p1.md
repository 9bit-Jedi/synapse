# P1 results

P1 status: partial (P1a, P1c, P1d, P1e MSR-VTT done; bge-small chunk embedding still running, so the bge rows of P1b/P1e are not yet in the PDF table)
Targets:
- P1a worst-group Recall@10 gap to oracle: 0.115 (Platt scaling fitted on other fold, best of 9 rows; v1 unit z 0.222; per-query z variants 0.278-0.435; balanced Platt variants 0.240) (source: data/eval/results_p1.md, P1a summary)
- pdf oracle Recall@10 >= 0.95: hybrid z-average BM25 + CLIP all pages 0.980, hybrid RRF 0.965 -> pass; BM25 only 0.910, CLIP all pages 0.855 (source: data/eval/results_p1.md, P1b section)
- Moment R1@0.5 >= 0.30: 8 s windows 0.313 -> pass; 4 s 0.287 and merged 2+4+8 s 0.247 -> fail (source: data/eval/results_p1.md, P1c section)
- MSR-VTT 1k-A text-to-video within 0.05 of CLIP reference (R@1 ~0.31, R@10 ~0.64): R@1 0.346, R@10 0.680 (whole-clip mean) -> pass (source: data/eval/results_msrvtt.md)
Measured vs assumed: measured = every number in the tables (713 queries, 2-fold held-out calibration, 1,000 bootstrap resamples, seed 0); assumed = MSR-VTT reference numbers (from published results, not re-measured), video-class labels (CLIP text-text match to the class name, 19 of 300 unmapped), nothing about v1 leakage (checked in P2: 0 of 200 pdf query sentences appear in their own v1 chunk text, because the queries come from page 4+ which v1 never indexed; my earlier leakage assumption was wrong, so 0.855 all pages vs 0.860 first 3 pages is a fair comparison). Correction: an earlier run of this file showed CLIP all pages 0.020; that was my bug (chunks were not sorted by document before the per-document max), fixed in eval_p1b.py.
Commands run (from repo root, .venv, seed 0): python scripts/v2/make_queries_v2.py; python scripts/v2/eval_p1.py (142 s); python scripts/v2/build_pdf_index.py (about 2 h with other jobs running); python scripts/v2/eval_p1b.py (116 s, without bge); python scripts/v2/eval_msrvtt.py (2,822 s with other jobs running); python scripts/v2/embed_bge_pdf.py (still running).
Changed files: scripts/v2/setup_v2.py, eval_p1.py, eval_p1b.py, build_pdf_index.py, eval_msrvtt.py, embed_bge_pdf.py, make_queries_v2.py; data/eval/results_p1.md, results_msrvtt.md, p1_chosen_rule.json, queries_v2.jsonl, label_audit_p1.md; plan.md.
Deviations from brief: (1) the MSR-VTT test clips came as the full MSRVTT_Videos.zip (2.19 GB), because no test-only archive exists; only the 1,000 test clips were extracted. (2) In the mixed pool, the PDF rows with the Platt rule do not beat the v1 baseline (pdf 0.300 to 0.465 vs 0.745, pdf intrusion 0.92 to 0.94); not tuned further. (3) uv pip install transformers 5.27.1 and bge-small-en-v1.5 (about 130 MB) were downloaded after the user approved them in chat.
Open issues / next suggestion: run `python scripts/v2/eval_p1b.py with-bge` once embed_bge_pdf.py finishes (embedding is paused: with speed fixes it still ran at only 2 chunks/s while the machine load was about 15 from another job; resumable from cache, about 4,400 of 67,754 chunks done). Platt in the mixed pool cannot use that a query is a pdf query, so pdf intrusion stays above 0.9 with PDF features; try a pdf-only BM25 gate or a per-query modality router next.

video-class labels: 300 video queries, 137 of the 281 mapped ones changed class, 19 unmapped (best similarity below 0.65)

| sentence | old class (largest overlap) | new class (most similar name) | similarity |
|---|---|---|---|
| person drinking a glass of water. | Drinking from a cup/glass/bottle | Drinking from a cup/glass/bottle | 0.771 |
| person put down broom. | Putting a broom somewhere | Putting a broom somewhere | 0.867 |
| the person puts the camera down. | Sitting at a table | Putting a phone/camera somewhere | 0.778 |
| person drinking from a cup. | Drinking from a cup/glass/bottle | Drinking from a cup/glass/bottle | 0.784 |
| person closes the book. | Holding a book | Closing a book | 0.870 |
| person holds a sandwich on it. | Someone is eating something | Holding a sandwich | 0.892 |
| person the take shoes out of the closet stand up. | Tidying some clothes | Taking shoes from somewhere | 0.748 |
| person they close the book. | Closing a book | Closing a book | 0.803 |
| person takes a drink from a cup of coffee. | Drinking from a cup/glass/bottle | Drinking from a cup/glass/bottle | 0.727 |
| person a light is turned on. | Turning on a light | Turning on a light | 0.765 |
| person start running through the hallway. | Someone is running somewhere | Walking through a doorway | 0.699 |
| one person puts shoes in a box. | Drinking from a cup/glass/bottle | Taking shoes from somewhere | 0.707 |
| person holding some food on some dishes. | Holding some food | Holding some food | 0.766 |
| person putting shoes. | Sitting on sofa/couch | Putting on shoe/shoes | 0.812 |
| person closing the door behind them. | Holding a bag | Closing a door | 0.882 |
| person opens the door. | Opening a door | Opening a door | 0.895 |
| a person is smiling at himself in the mirror. | Smiling in a mirror | Smiling in a mirror | 0.867 |
| person drinking a glass of water. | Holding some food | Drinking from a cup/glass/bottle | 0.771 |
| the person used the spoon to eat from the cup. | Someone is eating something | Someone is eating something | 0.654 |
| a man runs in with a bag of groceries. | Holding a shoe/shoes | UNMAPPED | 0.596 |
| person putting their clothes on the floor. | Someone is undressing | Putting clothes somewhere | 0.704 |
| person opens up the laptop. | Opening a laptop | Opening a laptop | 0.881 |
| person sitting in a chair. | Sitting in a chair | Sitting in a chair | 0.868 |
| one person was running into the table. | Sitting on a table | Sitting at a table | 0.733 |
| the person puts the towel down on the couch. | Putting a towel/s somewhere | Putting a towel/s somewhere | 0.666 |
| a person in their bedroom is running towards their cabinet. | Someone is running somewhere | UNMAPPED | 0.635 |
| person opens the closet door. | Opening a door | Opening a door | 0.818 |
| another person is playing at running back. | Someone is running somewhere | Someone is running somewhere | 0.687 |
| person opening a door. | Holding a book | Opening a door | 0.894 |
| person eating food from a plate. | Someone is eating something | Holding some food | 0.742 |

Frame count note: the embedding log of the 256-px frames said 29,632 because 200 frames had already been embedded by the 200-frame timing run; all 29,832 frames on disk are embedded and used (checked: 0 video rows without a vector).

## P1a summary: Recall@10 gap to oracle (oracle minus row; smaller is better)

| row | image | pdf | video-strict | video-class | image+pdf | worst group | video-class (old labels) |
|---|---|---|---|---|---|---|---|
| baseline raw cosine | +0.845 | +0.000 | +0.117 | +0.434 | +0.487 | +0.845 | +0.329 |
| v1 z-score (unit statistics) | +0.005 | +0.020 | +0.040 | +0.222 | +0.100 | +0.222 | +0.164 |
| Platt scaling (fitted on other fold) | +0.000 | +0.115 | +0.083 | +0.004 | +0.031 | +0.115 | +0.004 |
| variant 4: Platt, balanced groups | +0.000 | +0.240 | +0.117 | +0.071 | +0.033 | +0.240 | +0.051 |
| variant 5: Platt on v1 unit z, balanced groups | +0.000 | +0.240 | +0.117 | +0.072 | +0.033 | +0.240 | +0.051 |
| variant 1: per-query z | +0.130 | +0.090 | +0.107 | +0.389 | +0.235 | +0.389 | +0.295 |
| variant 2: per-query z, top 100 documents | +0.140 | +0.135 | +0.070 | +0.278 | +0.231 | +0.278 | +0.212 |
| variant 3: per-query z + fitted offsets | +0.065 | +0.175 | +0.117 | +0.435 | +0.138 | +0.435 | +0.329 |

Chosen rule (smallest worst-group gap among ALL rows): **Platt scaling (fitted on other fold)** (+0.115). Variant 3 offsets (image, video; pdf = 0) by fold: fold 0: (0.5, -3.0), fold 1: (1.0, -3.0)

## P1a per group

### image (n=200, labels: strict)

| row | Recall@10 [95% CI] | NDCG@10 [95% CI] | intrusion | gap to oracle |
|---|---|---|---|---|
| oracle, true modality only | 0.950 [0.915-0.980] | 0.788 [0.744-0.827] | 0.000 | +0.000 |
| baseline raw cosine | 0.105 [0.065-0.150] | 0.055 [0.033-0.082] | 0.983 | +0.845 |
| v1 z-score (unit statistics) | 0.945 [0.910-0.975] | 0.786 [0.746-0.828] | 0.052 | +0.005 |
| Platt scaling (fitted on other fold) | 0.950 [0.920-0.980] | 0.788 [0.746-0.827] | 0.019 | +0.000 |
| variant 4: Platt, balanced groups | 0.950 [0.915-0.980] | 0.788 [0.745-0.830] | 0.000 | +0.000 |
| variant 5: Platt on v1 unit z, balanced groups | 0.950 [0.920-0.980] | 0.788 [0.747-0.826] | 0.000 | +0.000 |
| variant 1: per-query z | 0.820 [0.765-0.880] | 0.496 [0.452-0.544] | 0.630 | +0.130 |
| variant 2: per-query z, top 100 documents | 0.810 [0.755-0.865] | 0.538 [0.485-0.589] | 0.689 | +0.140 |
| variant 3: per-query z + fitted offsets | 0.885 [0.835-0.930] | 0.601 [0.557-0.646] | 0.364 | +0.065 |

### pdf (n=200, labels: strict)

| row | Recall@10 [95% CI] | NDCG@10 [95% CI] | intrusion | gap to oracle |
|---|---|---|---|---|
| oracle, true modality only | 0.860 [0.815-0.905] | 0.693 [0.642-0.746] | 0.000 | +0.000 |
| baseline raw cosine | 0.860 [0.810-0.910] | 0.693 [0.643-0.746] | 0.000 | +0.000 |
| v1 z-score (unit statistics) | 0.840 [0.785-0.890] | 0.646 [0.592-0.693] | 0.141 | +0.020 |
| Platt scaling (fitted on other fold) | 0.745 [0.685-0.805] | 0.585 [0.530-0.644] | 0.353 | +0.115 |
| variant 4: Platt, balanced groups | 0.620 [0.555-0.685] | 0.472 [0.411-0.533] | 0.585 | +0.240 |
| variant 5: Platt on v1 unit z, balanced groups | 0.620 [0.545-0.690] | 0.474 [0.416-0.536] | 0.585 | +0.240 |
| variant 1: per-query z | 0.770 [0.715-0.825] | 0.599 [0.541-0.654] | 0.440 | +0.090 |
| variant 2: per-query z, top 100 documents | 0.725 [0.660-0.790] | 0.543 [0.483-0.600] | 0.656 | +0.135 |
| variant 3: per-query z + fitted offsets | 0.685 [0.620-0.755] | 0.526 [0.469-0.583] | 0.611 | +0.175 |

### video-strict (n=300, labels: strict)

| row | Recall@10 [95% CI] | NDCG@10 [95% CI] | intrusion | gap to oracle |
|---|---|---|---|---|
| oracle, true modality only | 0.117 [0.083-0.153] | 0.058 [0.038-0.079] | 0.000 | +0.000 |
| baseline raw cosine | 0.000 [0.000-0.000] | 0.000 [0.000-0.000] | 0.998 | +0.117 |
| v1 z-score (unit statistics) | 0.077 [0.047-0.107] | 0.033 [0.019-0.049] | 0.504 | +0.040 |
| Platt scaling (fitted on other fold) | 0.033 [0.013-0.053] | 0.017 [0.007-0.028] | 0.743 | +0.083 |
| variant 4: Platt, balanced groups | 0.000 [0.000-0.000] | 0.000 [0.000-0.000] | 0.997 | +0.117 |
| variant 5: Platt on v1 unit z, balanced groups | 0.000 [0.000-0.000] | 0.000 [0.000-0.000] | 0.996 | +0.117 |
| variant 1: per-query z | 0.010 [0.000-0.023] | 0.005 [0.000-0.010] | 0.914 | +0.107 |
| variant 2: per-query z, top 100 documents | 0.047 [0.027-0.070] | 0.022 [0.011-0.034] | 0.689 | +0.070 |
| variant 3: per-query z + fitted offsets | 0.000 [0.000-0.000] | 0.000 [0.000-0.000] | 1.000 | +0.117 |

### video-class (n=281, labels: class)

| row | Recall@10 [95% CI] | NDCG@10 [95% CI] | intrusion | gap to oracle |
|---|---|---|---|---|
| oracle, true modality only | 0.435 [0.402-0.464] | 0.456 [0.421-0.487] | 0.000 | +0.000 |
| baseline raw cosine | 0.001 [0.000-0.002] | 0.001 [0.000-0.002] | 0.998 | +0.434 |
| v1 z-score (unit statistics) | 0.213 [0.188-0.240] | 0.201 [0.175-0.229] | 0.513 | +0.222 |
| Platt scaling (fitted on other fold) | 0.431 [0.402-0.463] | 0.450 [0.418-0.482] | 0.010 | +0.004 |
| variant 4: Platt, balanced groups | 0.364 [0.338-0.392] | 0.371 [0.340-0.401] | 0.148 | +0.071 |
| variant 5: Platt on v1 unit z, balanced groups | 0.363 [0.336-0.392] | 0.370 [0.341-0.399] | 0.149 | +0.072 |
| variant 1: per-query z | 0.046 [0.036-0.057] | 0.039 [0.031-0.047] | 0.913 | +0.389 |
| variant 2: per-query z, top 100 documents | 0.157 [0.142-0.171] | 0.145 [0.131-0.158] | 0.687 | +0.278 |
| variant 3: per-query z + fitted offsets | 0.000 [0.000-0.000] | 0.000 [0.000-0.000] | 1.000 | +0.435 |

### image+pdf (n=13, labels: strict)

| row | Recall@10 [95% CI] | NDCG@10 [95% CI] | intrusion | gap to oracle |
|---|---|---|---|---|
| oracle, true modality only | 0.644 [0.507-0.792] | 0.632 [0.471-0.784] | - | +0.000 |
| baseline raw cosine | 0.157 [0.113-0.209] | 0.270 [0.228-0.317] | - | +0.487 |
| v1 z-score (unit statistics) | 0.544 [0.389-0.701] | 0.596 [0.460-0.729] | - | +0.100 |
| Platt scaling (fitted on other fold) | 0.613 [0.468-0.761] | 0.656 [0.523-0.779] | - | +0.031 |
| variant 4: Platt, balanced groups | 0.611 [0.470-0.773] | 0.627 [0.475-0.773] | - | +0.033 |
| variant 5: Platt on v1 unit z, balanced groups | 0.611 [0.456-0.754] | 0.627 [0.481-0.779] | - | +0.033 |
| variant 1: per-query z | 0.410 [0.294-0.528] | 0.447 [0.359-0.545] | - | +0.235 |
| variant 2: per-query z, top 100 documents | 0.413 [0.320-0.512] | 0.448 [0.373-0.517] | - | +0.231 |
| variant 3: per-query z + fitted offsets | 0.506 [0.388-0.626] | 0.537 [0.434-0.648] | - | +0.138 |

### video-class (old overlap labels) (n=300, labels: class-overlap)

| row | Recall@10 [95% CI] | NDCG@10 [95% CI] | intrusion | gap to oracle |
|---|---|---|---|---|
| oracle, true modality only | 0.329 [0.300-0.362] | 0.345 [0.312-0.380] | 0.000 | +0.000 |
| baseline raw cosine | 0.001 [0.000-0.002] | 0.001 [0.000-0.002] | 0.998 | +0.329 |
| v1 z-score (unit statistics) | 0.166 [0.143-0.187] | 0.156 [0.133-0.180] | 0.504 | +0.164 |
| Platt scaling (fitted on other fold) | 0.326 [0.296-0.358] | 0.339 [0.307-0.373] | 0.011 | +0.004 |
| variant 4: Platt, balanced groups | 0.278 [0.251-0.308] | 0.283 [0.253-0.312] | 0.156 | +0.051 |
| variant 5: Platt on v1 unit z, balanced groups | 0.278 [0.252-0.307] | 0.281 [0.250-0.309] | 0.157 | +0.051 |
| variant 1: per-query z | 0.034 [0.026-0.043] | 0.028 [0.020-0.035] | 0.914 | +0.295 |
| variant 2: per-query z, top 100 documents | 0.117 [0.104-0.131] | 0.108 [0.095-0.121] | 0.689 | +0.212 |
| variant 3: per-query z + fitted offsets | 0.000 [0.000-0.000] | 0.000 [0.000-0.000] | 1.000 | +0.329 |

## P1c moment localization

n=300, true video given, window scale in s, stride 2 s. Delta is chosen by mean tIoU on the other fold. Merged = windows of all three scales in one pool.

| method | delta (fold 0 / fold 1) | R1@0.5 | R1@0.7 | mIoU |
|---|---|---|---|---|
| whole video | - | 0.020 [0.007-0.037] | 0.000 [0.000-0.000] | 0.280 [0.269-0.293] |
| 2 s windows | 0.05 / 0.08 | 0.170 [0.130-0.217] | 0.087 [0.057-0.120] | 0.329 [0.306-0.352] |
| 2 s windows, best window only | 0 | 0.003 [0.000-0.010] | 0.003 [0.000-0.013] | 0.112 [0.097-0.127] |
| 4 s windows | 0.02 / 0.03 | 0.287 [0.233-0.343] | 0.123 [0.087-0.160] | 0.357 [0.329-0.386] |
| 4 s windows, best window only | 0 | 0.167 [0.127-0.207] | 0.037 [0.020-0.060] | 0.229 [0.202-0.256] |
| 8 s windows | 0.01 / 0.01 | 0.313 [0.267-0.367] | 0.143 [0.107-0.183] | 0.380 [0.351-0.410] |
| 8 s windows, best window only | 0 | 0.393 [0.340-0.450] | 0.147 [0.107-0.187] | 0.346 [0.313-0.379] |
| merged 2+4+8 s | 0.03 / 0.02 | 0.247 [0.197-0.297] | 0.097 [0.063-0.130] | 0.357 [0.331-0.384] |
| merged 2+4+8 s, best window only | 0 | 0.080 [0.050-0.113] | 0.023 [0.007-0.040] | 0.166 [0.144-0.188] |

run time of this script: 142 s (vectors already embedded)

<!-- P1b -->
## P1b PDF retrieval

The exact sentence of every pdf query was removed from the indexed text of its own document (200 of 200 removed in build_pdf_index.py), so no query is found verbatim. All-pages index: 67754 chunks of 250 words (50 overlap) over 999 documents. Document score = best chunk. CLIP reads only the first 77 tokens of each chunk (about the first 60 words); bge reads the whole chunk (512 tokens). BM25 = LanceDB native full-text (English stemming, stop words removed); documents without a BM25 hit score 0.

### pdf group, pdf-only pool (oracle modality, 999 documents)

| row | Recall@10 [95% CI] | NDCG@10 [95% CI] |
|---|---|---|
| BM25 only | 0.910 [0.870-0.945] | 0.786 [0.743-0.829] |
| CLIP text only, all pages (heads of 250-word chunks) | 0.855 [0.805-0.900] | 0.673 [0.620-0.725] |
| v1 CLIP, first 3 pages (reference) | 0.860 [0.810-0.900] | 0.693 [0.642-0.748] |
| hybrid RRF: BM25 + CLIP all pages | 0.965 [0.935-0.985] | 0.812 [0.772-0.851] |
| hybrid z-average: BM25 + CLIP all pages | 0.980 [0.960-0.995] | 0.837 [0.803-0.872] |

Best pdf-only row: **hybrid z-average: BM25 + CLIP all pages** (0.980). Target pdf oracle Recall@10 >= 0.95: pass.

### mixed pool (images + pdfs + videos), Recall@10 [95% CI] and intrusion

| row | image | pdf | video-strict | video-class | image+pdf |
|---|---|---|---|---|---|
| CLIP v1 first 3 pages + rule (P1a baseline) | 0.950 [0.920-0.980] / 0.019 | 0.745 [0.685-0.805] / 0.353 | 0.033 [0.013-0.057] / 0.743 | 0.431 [0.398-0.462] / 0.010 | 0.613 [0.460-0.762] / 0.023 |
| CLIP all pages + rule | 0.950 [0.920-0.980] / 0.019 | 0.300 [0.235-0.365] / 0.939 | 0.033 [0.017-0.053] / 0.741 | 0.431 [0.398-0.461] / 0.010 | 0.560 [0.439-0.674] / 0.008 |
| BM25 + rule | 0.950 [0.915-0.975] / 0.019 | 0.395 [0.330-0.465] / 0.943 | 0.033 [0.013-0.057] / 0.741 | 0.431 [0.398-0.462] / 0.010 | 0.537 [0.395-0.677] / 0.023 |
| hybrid z-average BM25 + CLIP all pages + rule | 0.950 [0.915-0.980] / 0.019 | 0.465 [0.395-0.530] / 0.923 | 0.033 [0.013-0.053] / 0.741 | 0.431 [0.399-0.463] / 0.010 | 0.575 [0.452-0.685] / 0.008 |
| oracle (true modality only, v1 CLIP) | 0.950 [0.920-0.980] / 0.000 | 0.860 [0.810-0.905] / 0.000 | 0.117 [0.083-0.153] / 0.000 | 0.435 [0.403-0.466] / 0.000 | 0.644 [0.481-0.790] / 0.000 |

Cells: Recall@10 [95% CI] / intrusion (wrong-modality top-10 slots / all top-10 slots).

run time of eval_p1b.py: 88 s
