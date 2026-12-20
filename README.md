# Synapse

Multimodal retrieval eval: PDFs, images and video in one CLIP vector space. Question: does the modality gap hurt retrieval, and does cheap calibration fix it? Plan and decision log: `plan.md`.

```
synapse/
├── CLAUDE.md, plan.md          rules (CLAUDE.md not in git) and plan
├── scripts/
│   ├── fetch/fetch_images.py, fetch/fetch_pdfs.py          download corpus
│   ├── get_weights.sh                                      download weights
│   ├── make_queries.py, fix_queries.py                     build queries
│   ├── ingest.py, ingest_video.py                          corpus -> records.parquet
│   ├── embed.py                                            OpenCLIP ViT-B/32 -> emb/*.npz (resumable)
│   ├── load_lance.py                                       emb -> LanceDB table
│   └── eval.py                                             baseline + calibration + video moments -> results.md
├── .venv/                      Python environment
└── data/
    ├── eval/
    │   ├── corpus/             images/ (500 COCO), pdfs/ (120 Wikipedia), videos/ (20 Charades), frames/ (1 fps)
    │   ├── queries.jsonl       118 queries: qid, query, relevant_ids, gt_modality (+ start/end for video)
    │   ├── records.parquet     7,877 rows: 500 image, 6,785 pdf chunks, 592 video frames
    │   ├── emb/                cached 512-d embeddings
    │   ├── lance/              LanceDB table items_openclip_b32_laion2b
    │   └── results.md          latest eval tables
    ├── models/                 OpenCLIP weights (578 MB)
    └── M-BEIR-sample/          early M-BEIR sample (side data, unused)
```

## Status

Steps 1–7 done: eval set, ingest, embed, LanceDB exact search, baseline, calibration, video dedupe and moment eval.

Results (118 queries, Recall@10 / modality intrusion):

| group | baseline | z-score (best) |
|---|---|---|
| image (n=40) | 0.225 / 0.940 | 1.000 / 0.025 |
| pdf (n=38) | 1.000 / 0.000 | 0.974 / 0.226 |
| video (n=27) | 0.000 / 1.000 | 0.444 / 0.604 |
| image+pdf (n=13) | 0.174 / - | 0.469 / - |

Baseline: text results crowd out image and video (modality gap). Per-modality z-score fixes most of it. Full tables in `data/eval/results.md`.

Caveats: z-score stats are computed on the eval queries (in-sample). Corpus is small (500 images, 120 PDFs, 20 videos). PDF queries are easy. Cross-modal labels come from caption keywords. Video moment tIoU uses an arbitrary score window, so it is not comparable to published Charades-STA numbers.

## Run

```
.venv/bin/python scripts/embed.py && .venv/bin/python scripts/load_lance.py && .venv/bin/python scripts/eval.py
```

## Inspect

```
.venv/bin/python -c "import pandas as pd; d=pd.read_parquet('data/eval/records.parquet'); print(d.head(10)); print(d.modality.value_counts())"
head -5 data/eval/queries.jsonl
.venv/bin/python -c "import lancedb; t=lancedb.connect('data/eval/lance').open_table('items_openclip_b32_laion2b'); print(t.to_pandas().head())"
```

Filter by modality with `.where("modality = 'pdf'")`. Nothing leaves the laptop.
