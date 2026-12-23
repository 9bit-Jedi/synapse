# Synapse v2: final numbers (frozen Dec 22, 2026)

One merged ranking over images, PDFs and videos: OpenCLIP ViT-B/32 (laion2b_s34b_b79k) vectors, BM25 on PDF text, per-modality logistic calibration with strict labels, merged by probability. All numbers come from this one ranking. Every query is predicted by a calibration fitted on the other half of the 713 queries (2 folds); intervals are 95% bootstrap over queries (1,000 resamples, seed 0). Source tables: `results_p2.md`, `results_p1.md`, `results_msrvtt_intervals.md`, `latency_p4a.json`.

## Retrieval, Recall@10 (relevant in top 10 / min(relevant, 10), mean over queries)

| group | queries | Recall@10 [95% CI] | oracle (true modality only) | note |
|---|---|---|---|---|
| image (COCO caption) | 200 | 0.950 [0.920-0.980] | 0.950 | gated, gap 0.000 |
| pdf (Wikipedia sentence from page 4+) | 200 | 0.910 [0.865-0.945] | 0.980 | gated, gap 0.070 vs target 0.03 (misses) |
| video, strict label (the one source clip) | 300 | 0.033 [0.013-0.053] | 0.110 | diagnostic |
| video, class label (any clip with the action) | 281 | 0.114 [0.093-0.136] | 0.430 | diagnostic |
| image + pdf, original set | 13 | 0.521 [0.362-0.675] | 0.521 | diagnostic, too few queries |
| image + pdf, COCO category names that are also PDF titles | 13 | 0.700 [0.554-0.838] | 0.700 | diagnostic; relevant PDF in top 10 for 0.923 of queries (PDF-only ranking 1.000), a relevant image in top 10 for 1.000 (1.000) |

Oracle = the same probabilities, but each query may only return documents of its own modality. Corpus: 1,000 COCO images, 999 Wikipedia PDFs (67,754 chunks of 250 words), 1,000 Charades-STA test videos (29,832 frames at 1 fps).

## Moment localization (Charades-STA, 300 queries, true video given)

| method | R1@0.5 [95% CI] | R1@0.7 [95% CI] | mIoU [95% CI] |
|---|---|---|---|
| whole video as the moment (baseline) | 0.020 [0.007-0.037] | 0.000 | 0.280 [0.269-0.293] |
| 8 s windows, threshold chosen on the other fold | 0.313 [0.267-0.367] | 0.143 [0.107-0.183] | 0.380 [0.351-0.410] |

## Text-to-video sanity check (MSR-VTT 1k-A, 1,000 clips, 1 caption each, same frame and embedding pipeline)

| metric | value [95% CI] |
|---|---|
| R@1 | 0.346 [0.317-0.374] |
| R@5 | 0.578 [0.548-0.608] |
| R@10 | 0.680 [0.652-0.708] |
| median rank | 3 [3-4] |

Published zero-shot CLIP numbers (R@1 about 0.31, R@10 about 0.64) are an assumption taken from the literature, not measured here.

## Latency (search.py, 100 queries, models and tables loaded once)

p50 155 ms, p95 195 ms, max 247 ms; load phase 3.1 s (100 queries, every 7th of queries_v2.jsonl; 6:32 to 6:33 PM IST, Dec 22, 2026). Load average (1 min) was 0.26 before and 3.94 after the run; the rise is most likely the run itself (CLIP and search use all threads; assumption, not separated out). The earlier measurement under another job at load 17 was p50 242 ms, p95 388 ms, max 523 ms, load phase 6.2 s. Ingest (excluding the 10 s model load): 1 image 0.2 s, 1 three-page PDF 5.6 s, 1 ten-second video 1.0 s.

## Confidence that the top 5 contain a relevant result (out of fold, one ranking, strict labels)

| predicted bin | queries | mean predicted | actual top-5 hit rate |
|---|---|---|---|
| 0.0-0.2 | 3 | 0.132 | 1.000 |
| 0.2-0.4 | 387 | 0.286 | 0.274 |
| 0.4-0.6 | 87 | 0.484 | 0.540 |
| 0.6-0.8 | 60 | 0.692 | 0.717 |
| 0.8-1.0 | 176 | 0.951 | 0.920 |

At the 0.5 line ("low confidence" below it): coverage 0.376; hit rate 0.832 above, 0.310 below. That split is mostly video queries (almost always below the line) against the rest; inside the image group it is 0.927 above vs 0.776 below, inside the pdf group 0.898 vs 0.761. Calibration of the top-10 probabilities: ECE 0.010, but 6,147 of 7,000 top-10 slots sit in the lowest bin, so ECE says little.

## Known limits

- PDF in the mixed pool: 0.910 against 0.980 when only PDFs are searched. Images outrank the right PDF for some queries. Adding bge-small dense vectors as a rerank feature did not help (worst gap 0.075 vs 0.070); dropped.
- Videos rarely surface under the strict rule: for the 300 Charades queries a video appears in the top 10 for 60.3% of queries, holds 25.7% of the top-10 slots, video Recall@10 (strict) 0.033. One calibration cannot serve both strict single-clip labels and class labels (class-label fit: video-class 0.433 but image 0.785, pdf 0.725). The user chose the strict rule.
- The cross-modal query sets are small (13 queries) or weak (a first set of 139 caption word-match queries had weak labels in a hand check: 4 of 10 on topic). Labels are caption matches; images that show the topic without the word are unlabelled; not hand-checked.
- Charades queries are generic ("person opens the door") and many clips look alike, so cross-video retrieval is ill-posed there; use Charades for moment localization only. Research-use licence, home footage of real people: evaluation only.
- Ingest does not update the BM25 IDF statistics stored in `p2_fusion_params.json` (they stay frozen at the 67,754-chunk corpus).
- A PDF page number is the page where the chunk starts; a 250-word chunk can run onto the next page.
- CLIP reads only the first 77 tokens (about 60 words) of each PDF chunk; BM25 covers the rest of the text.

## Artifacts

- LanceDB tables (`data/eval/lance/`): `media_clip_b32_laion2b` (images and 256-px video frames, appended by ingest), `pdf_chunks_250w_laion2b` (chunks with page number and full-text index, appended by ingest), frozen eval tables `pdf_all_pages_250w_laion2b` and `items_openclip_b32_laion2b` (v1).
- Fusion rule: `data/eval/p2_fusion_params.json` (per modality logistic coefficients, strict labels; top-5 confidence model; BM25 document frequencies). Queries: `queries_v2.jsonl` (713), `queries_cross_v2.jsonl` (13), `queries_cross_v2_wordmatch139.jsonl` (first cross set).
- Scripts (`scripts/v2/`): `search.py`, `ingest.py`, `setup_v2.py`, `eval_p2.py`, `eval_p3a.py`, `eval_p3b.py`, `eval_p3d.py`, `eval_p1.py`, `eval_p1b.py`, `eval_msrvtt.py`, `msrvtt_intervals.py`, `time_search.py`, `build_pdf_index.py`, `build_media_table.py`, `embed_frames_256.py`, `extract_frames_256.py`, `make_queries_v2.py`, `make_cross_queries.py`, `embed_bge_candidates.py`.
- Results: `results_p1.md` (calibration variants, moments, PDF table), `results_p2.md` (fusion, gate, confidence, video baseline), `results_p3d.md` (bge test), `results_msrvtt.md`, `results_msrvtt_intervals.md`, `latency_p4a.json`, `results_v1_small.md` and `results.md` (v1).
