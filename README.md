Everything is under `/home/utsah/dev/synapse`:

```
synapse/
├── CLAUDE.md, plan.md          rules and plan
├── scripts/                    fetch_images, fetch_pdfs, fetch_videos, get_weights, make_queries, ingest
├── .venv/                      Python 3.12 environment
└── data/
    ├── eval/
    │   ├── corpus/
    │   │   ├── images/         500 COCO .jpg files, open them directly
    │   │   ├── pdfs/           120 Wikipedia .pdf files, open them directly
    │   │   └── videos/         empty, download still retrying
    │   ├── queries.jsonl       78 queries: qid, query, relevant_ids, gt_modality
    │   ├── records.parquet     7,327 rows: record_id, source_uri, modality, chunk_text, offset_ms
    │   ├── errors.parquet      PDFs with no text (empty)
    │   └── images_meta.jsonl, pdfs_meta.jsonl, videos_meta.jsonl   metadata per file
    ├── models/                 OpenCLIP weights (578 MB)
    ├── M-BEIR-sample/          the early M-BEIR sample (side data)
    └── videos.log, weights.log download logs
```

**Vector DB:** it does not exist yet. LanceDB gets created in step 4, after embedding in step 3. Today there are no vectors anywhere, only text and files.

**To inspect now:**
```
cd /home/utsah/dev/synapse
.venv/bin/python -c "import pandas as pd; d=pd.read_parquet('data/eval/records.parquet'); print(d.head(10)); print(d.modality.value_counts())"
head -5 data/eval/queries.jsonl
```
For a visual table, `uv pip install -p .venv duckdb` lets you run SQL on the parquet files. Nothing leaves the laptop.

**After step 4:** the LanceDB folder will be `data/eval/lance/`. You'll be able to open the table with `lancedb.connect(...).open_table(...).to_pandas()`, and filter with `.where("modality = 'pdf'")`.
