# Synapse plan

Last updated: Dec 21, 2026

## Goal
Text-to-any retrieval over PDFs, images and video in one shared vector space. The core research question: does the modality gap (text results outranking image and video results) hurt retrieval on our data, and can cheap calibration fix it?

## Decisions
- Vector store: **LanceDB** (embedded, local folder). Exact search, no index in v1. Chosen over FAISS flat because it keeps vectors, metadata and blobs in one table and supports modality filters.
- One table per embedding model (`items_<model>`). Never mix models in one vector column.
- Raw parquet (ids, metadata, chunk text, no vectors) is the source of truth. Any migration = re-embed + reload.
- Vectors L2-normalized before insert; cosine metric set explicitly.
- `record_id = sha1(source_uri + chunk_idx or offset_ms)` so re-ingest upserts.
- Calibration stats (per-modality means, similarity mean/std) stored in a JSON per model, outside the table.
- v1 data: public or synthetic only. No student or parent data in v1.

## v1 (laptop, CPU) — current
1. Eval set first: 50–100 queries with labeled relevant items and ground-truth modality. Corpus: ~100–200 PDFs, ~500 images, ~20 short videos.
2. Ingest to parquet. PDF text via `pypdfium2`, chunks under 76 CLIP tokens with overlap (CLIP text encoder reads 77 tokens; SigLIP-base reads 64, so re-chunk to ≤60 if SigLIP is used; longer text is silently truncated). Embed only the first 3 pages of each PDF to keep the corpus at about 3–5k chunks (assumption; measure). PDFs with no extractable text go to an error table. Video at 1 fps via PyAV, low resolution. Parse PDFs serially: pypdfium2 is not thread-safe.
3. Embed on CPU with OpenCLIP ViT-B/32 or SigLIP-base. Cache by content hash, resumable.
4. Load into LanceDB, exact search.
5. Baseline: global top-10. Metrics: Recall@10, NDCG@10, modality intrusion rate (wrong-modality slots ÷ all top-10 slots, over the full eval set).
6. Calibration, cheapest first: mean-centering, per-modality z-score, per-modality top-k merged with RRF.
7. Video: drop frames with cosine ≥0.92 to the last kept frame; per-video NMS at query time; tIoU@0.5 on a few labeled moments.

Exit: table of baseline vs each fix on all metrics.

Out of scope for v1: SQS, Hudi, Postgres, ANN indexes, fine-tuning, rerankers, ColPali.

## v2 (laptop, CPU only) — starting
No GPU here (12 cores, 14 GB RAM), and nothing leaves the laptop, so v2 runs on CPU with local weights. Rented GPU dropped.
Rules: v1 stays untouched and is the baseline. Each model gets its own table (`items_<model>`) and its own embedding cache folder; v1 table, cache and `results.md` are never overwritten. v2 code lives in `scripts/v2/`, results in `data/eval/results_v2.md`, same 118 queries and metrics as v1.
Order (cheapest first):
1. Reranker on the v1 top-50. No new table. Pilot on a query subset to time it before a full run.
2. Unified embedder (GME-2B or VLM2Vec-V2) in a new table. Check CPU speed on 50 items before the full 7,877.
3. Video windows of 4–8 frames (`start_ms`, `end_ms`). Re-score tIoU.
4. VLM-generated synthetic queries (hand-check a sample).
5. ColPali/ColQwen2 pages: last; PDF recall is already 0.97–1.0.

## v3 (domain adaptation)
- LoRA contrastive fine-tune, mixed-modality negatives, mined hard negatives.
- Matryoshka: 256d column for first pass, full vector for rescoring.
- IVF-PQ index when search exceeds ~100 ms or rows exceed ~1M; confirm Recall@10 holds against exact search.

## v4 (production)
- S3 events to SQS, micro-batch worker, checkpoints, monitoring, nightly re-eval.
- LanceDB on `s3://`; optional export to pgvector + pgvectorscale if SQL or pgwire is needed.

## Open questions
- Does a 60-token chunk hurt PDF recall? If yes, test Long-CLIP (248 tokens) or a text-only PDF embedder in v2.
- v2 plans a rented GPU (Colab, Kaggle) and v4 plans S3 and SQS. These conflict with the rule that nothing leaves this laptop (see `CLAUDE.md`). Decide: local-only forever, or an explicit exception?
- Approve weight downloads for a stronger CPU model (OpenCLIP ViT-L/14 or SigLIP2) and, optionally, a real video-retrieval set (MSR-VTT 1k test)?
- About 1 hour of human labeling: extra relevant videos for the 27 video queries, check cross-modal labels, 20 natural queries for the target use case.

## Log
- Dec 19, 2026: Plan drafted. LanceDB chosen over FAISS flat.
- Dec 19, 2026: v1 corpus decided: public data only. 500 COCO val2014 images (`data/eval/corpus/images`), 120 Wikipedia PDFs (4,163 pages, 0 extraction errors; `data/eval/corpus/pdfs`). Videos and queries still to build.
- Dec 19, 2026: Chunk size changed from ≤200 to ≤60 tokens (CLIP text limit). Metadata files keep readable ids in `source_uri`; `record_id` is the sha1 hash made at ingest. Parquet holds no vectors; vectors live in LanceDB.
- Dec 19, 2026: Step 1 queries built: 78 in `data/eval/queries.jsonl` (40 image, 38 pdf; videos pending). PDF queries are extractive and labeled at document level; needs a human spot-check.
- Dec 19, 2026: Step 2 ingest done (`scripts/ingest.py` → `data/eval/records.parquet`): 500 image + 6,827 pdf chunks (30-word windows, 24-word stride, shrunk until under 76 CLIP tokens; 0 truncated, max 75, mean 46.1). 0 PDFs in the error table. Video frames pending. Above the 3–5k chunk target; first 3 pages only.
- Dec 19, 2026: Review. Not done: 0 of 20 videos downloaded (fetch running), so no video rows, video queries or tIoU labels. Gaps: chunk cap is 76 tokens in code vs ≤60 in plan (454 chunks over 62, fine for CLIP, truncated by SigLIP); 51 tail chunks under 10 words; PDF queries are verbatim sentences (inflate text scores); no query has relevant items in two modalities; `data/M-BEIR-sample` (fashion200k) is not in the plan.
- Dec 19, 2026: Ingest fixed after review: id hash now has a separator; tail chunks under 10 words dropped (mostly overlap with the previous chunk). Now 500 image + 6,785 pdf rows (7,285). Chunk rule in step 2 changed to under 76 CLIP tokens.
- Dec 19, 2026: Step 3 done (`scripts/embed.py` → `data/eval/emb/*.npz`, ids + float32 512-d, L2-normalized). All 7,285 records embedded with OpenCLIP ViT-B/32 laion2b on CPU (~5 min, roughly 25 text items/s; image speed not separately measured). Cache key is `record_id`; a re-run embeds only missing rows. Video frames still to add.
- Dec 19, 2026: Step 4 done (`scripts/load_lance.py` → `data/eval/lance/`, table `items_openclip_b32_laion2b`, 7,285 rows, 16 MB, exact search, cosine set per query). Sanity check: image-targeting query q000 returned 5 pdf chunks in the top 5 (cosine ~0.43–0.45) while a text-to-pdf query scored ~0.83–0.84. Early sign of the modality gap; not yet measured over the full eval set.
- Dec 19, 2026, 2:20 PM IST: Status check. Steps 2–4 verified (7,285 rows, unit-norm vectors, no duplicate ids). Videos still 0 of 20: Wikimedia returns HTTP 429; `fetch_videos.py` still retrying. Queries unchanged (78; verbatim PDF sentences, no cross-modal labels, no video). Step 5 eval script not written.
- Dec 19, 2026: Queries fixed: 24 PDF queries hand-paraphrased (originals in `queries_v0_verbatim.jsonl`), 13 cross-modal queries added (relevant = the PDF + COCO images whose captions mention the topic). 91 queries total, 0 video. Steps 5 and 6 run (`scripts/eval.py` → `data/eval/results.md`). Step 7 (video) still blocked on downloads.
- Dec 19, 2026: Videos: Wikimedia blocked (HTTP 429), switched to Charades-STA small test set (`jwnt4/charades-sta-test`, 20 videos, 592 frames at 1 fps, 224×224, 27 queries with start/end labels; research-use dataset, local only). Frames embedded; LanceDB table now 7,877 rows (500 image, 6,785 pdf, 592 video).
- Dec 19, 2026: Step 7 run (`scripts/eval.py`, `data/eval/results.md`). Baseline: video Recall@10 0.000, 270 of 270 top-10 slots non-video. Best variant z-score: video Recall@10 0.444, NDCG@10 0.252, intrusion 0.604. Dedupe keeps 304 of 592 frames; effect on retrieval ≈ none, on tIoU mixed (window rule within 0.02 of max: share ≥0.5 0.037 → 0.074; within 0.05: 0.296 → 0.222). The window threshold is an arbitrary assumption. Weak video numbers likely from fine-grained Charades actions, frames squashed to square (no aspect-preserving crop), and only 27 queries. Self-check: oracle scores give tIoU > 0.8; baseline video result recomputed independently via LanceDB (matches).
- Dec 19, 2026, ~2:45 PM IST: Results review. Baseline gap confirmed: mean cosine of text queries to images 0.088 vs to pdf chunks 0.383; median correct image 0.302 < 10th-best pdf chunk 0.445. z-score is the best fix; refit on held-out 2-fold queries: image NDCG@10 0.832 (same), pdf 0.949 → 0.920, image+pdf 0.669 → 0.632, so report held-out numbers. Recall@10 for multi-label queries must divide by min(|relevant|, 10). PDF task too easy (92% rank 1 among 120 docs). Video near chance: 20 similar indoor Charades videos, generic action queries with one label, single frames cannot see actions. Next: fix eval (held-out calibration set, bootstrap CIs, harder pdf, video labels), then stronger CPU model, then temporal pooling.
- Dec 20, 2026: v1 pushed (`2ac79f6`). v2 scoped to local CPU (rented GPU dropped); layout and order in the v2 section. Weights for the reranker and embedder not yet approved or downloaded.
- Dec 21, 2026: v1 rerun on a 10x corpus (overwrites the v1 table, cache and `results.md`; the first run is archived in `data/eval/results_v1_small.md` and git history `2ac79f6`). Corpus: 1,000 COCO images, 999 Wikipedia PDFs (Wikipedia vital-articles level 3 plus the old 120; 56,387 chunks), 1,000 Charades-STA test videos (29,832 frames, range-fetched from the public zip, research use, local only). LanceDB table 87,219 rows. Queries rebuilt: 200 image (first COCO caption), 200 pdf (sentence from page 4+, not embedded, shares a word with the title), 13 cross-modal, 300 video (one Charades-STA sentence per video). Eval fixes: z-score stats from the other query fold, 95% bootstrap intervals, Recall@10 divides by min(relevant, 10). `fix_queries.py` removed.
- Dec 21, 2026: Results (Recall@10, 713 queries). baseline: image 0.105, pdf 0.860, video 0.000. z-score: image 0.950, pdf 0.840, video 0.047, image+pdf 0.544. The gap holds at scale; z-score still fixes images. Video collapses (0.444 at 20 videos to 0.047 at 1,000): generic action queries, many near-identical videos, single frames. Dedupe keeps 14,135 of 29,832 frames; video Recall@10 0.047 to 0.037 (intervals overlap), tIoU within 0.02 of max 0.154 to 0.215. RRF intrusion (0.6/0.7/0.7) is fixed by construction (top-10 per modality), so it is not a finding.

