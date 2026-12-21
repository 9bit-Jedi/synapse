# Synapse

Multimodal retrieval eval: PDFs, images and video in one CLIP vector space. Question: does the modality gap hurt retrieval, and does cheap calibration fix it? Plan and decision log: `plan.md`.

```
synapse/
├── CLAUDE.md, plan.md          rules (CLAUDE.md not in git) and plan
├── scripts/
│   ├── fetch/fetch_images.py, fetch_pdfs.py, fetch_videos.py   download corpus
│   ├── get_weights.sh                                      download weights
│   ├── make_queries.py                                     build queries
│   ├── ingest.py, ingest_video.py                          corpus -> records.parquet
│   ├── embed.py                                            OpenCLIP ViT-B/32 -> emb/*.npz (resumable)
│   ├── load_lance.py                                       emb -> LanceDB table
│   └── eval.py                                             baseline + calibration + video moments -> results.md
├── .venv/                      Python environment
└── data/
    ├── eval/
    │   ├── corpus/             images/ (1,000 COCO), pdfs/ (999 Wikipedia), videos/ (1,000 Charades-STA), frames/ (1 fps)
    │   ├── queries.jsonl       713 queries: qid, query, relevant_ids, gt_modality (+ start/end for video)
    │   ├── records.parquet     87,219 rows: 1,000 image, 56,387 pdf chunks, 29,832 video frames
    │   ├── emb/                cached 512-d embeddings
    │   ├── lance/              LanceDB table items_openclip_b32_laion2b
    │   └── results.md          latest eval tables
    ├── models/                 OpenCLIP weights (578 MB)
    └── M-BEIR-sample/          early M-BEIR sample (side data, unused)
```

## Status

Steps 1–7 done: eval set, ingest, embed, LanceDB exact search, baseline, calibration, video dedupe and moment eval. v2 (reranker, unified embedder) is next; see `plan.md`.

Corpus rerun at 1,000 images, 999 PDFs and 1,000 videos (87,219 items). Results (713 queries, Recall@10 with 95% bootstrap interval / modality intrusion):

| group | baseline | z-score (best) |
|---|---|---|
| image (n=200) | 0.105 [0.065-0.150] / 0.983 | 0.950 [0.920-0.980] / 0.058 |
| pdf (n=200) | 0.860 [0.815-0.910] / 0.000 | 0.840 [0.785-0.885] / 0.141 |
| video (n=300) | 0.000 / 0.998 | 0.047 [0.023-0.070] / 0.478 |
| image+pdf (n=13) | 0.157 [0.113-0.207] / - | 0.544 [0.387-0.708] / - |

Baseline: text results crowd out image and video (modality gap). Per-modality z-score fixes it for images and costs PDFs little. Video stays near zero: Charades queries are generic ("person opens a door") and many of the 1,000 videos contain the same action, so a hit on another video counts as a miss. Full tables in `data/eval/results.md`. The earlier small-corpus run (118 queries) is archived in `data/eval/results_v1_small.md`; the numbers are not comparable (more distractors, harder PDF queries, held-out z-score).

Caveats: z-score stats are fitted on the other half of the queries (2-fold). PDF queries are sentences from page 4 onward that share a word with the article title. Cross-modal labels (13 queries) come from caption keywords. Image labels are one image per caption, so similar images count as misses. Video labels are one video per query. Moment tIoU uses an arbitrary score window and squashed square frames, so it is not comparable to published Charades-STA numbers.

## Run

```
.venv/bin/python scripts/ingest.py && .venv/bin/python scripts/ingest_video.py && .venv/bin/python scripts/embed.py \
  && .venv/bin/python scripts/load_lance.py && .venv/bin/python scripts/make_queries.py && .venv/bin/python scripts/eval.py
```

## Inspect

```
.venv/bin/python -c "import pandas as pd; d=pd.read_parquet('data/eval/records.parquet'); print(d.head(10)); print(d.modality.value_counts())"
head -5 data/eval/queries.jsonl
.venv/bin/python -c "import lancedb; t=lancedb.connect('data/eval/lance').open_table('items_openclip_b32_laion2b'); print(t.to_pandas().head())"
```

Filter by modality with `.where("modality = 'pdf'")`. Nothing leaves the laptop.
