# Synapse

Search over PDFs, images and videos with one text query. Everything is embedded with OpenCLIP ViT-B/32 (`laion2b_s34b_b79k`, 512-d, CPU), PDFs also get BM25 full-text search, and one calibrated ranking merges the three modalities. It started as an evaluation of the modality gap (text results outranking image and video results); the final numbers are in `data/eval/results_v2_final.md` and the decision log is `plan.md`. Everything runs on one laptop, with public data only.

## Use

Python runs in `.venv`; run scripts from the repository root.

```
.venv/bin/python scripts/v2/ingest.py photo.jpg report.pdf clip.mp4      # add files, no rebuild
.venv/bin/python scripts/v2/search.py "a giraffe eating leaves"          # top 10 merged results
```

`search.py` prints for each result: probability, modality, file, the PDF page (page where the chunk starts) with a text snippet, or the best 8 s window of a video. It also prints the confidence that the top 5 contain a relevant result, and "low confidence" below 0.5. Ingest copies files into `data/eval/corpus/`, skips files already ingested (content hash), and appends to the LanceDB tables.

## Numbers (frozen Dec 22, 2026; 713 queries, 2-fold out-of-fold calibration, 95% bootstrap intervals)

| | Recall@10 |
|---|---|
| image queries (n=200) | 0.950 [0.920-0.980] |
| PDF queries (n=200), mixed with images and videos | 0.910 [0.865-0.945] (0.980 when only PDFs are searched) |
| video queries, strict single-clip label (n=300) | 0.033 [0.013-0.053] |
| Charades-STA moments, 8 s windows | R1@0.5 0.313 [0.267-0.367] |
| MSR-VTT 1k-A text-to-video | R@1 0.346, R@10 0.680 |

Search latency p50 155 ms, p95 195 ms (100 queries, quiet machine, models loaded). Full tables, the confidence reliability table and all artifacts: `data/eval/results_v2_final.md`.

## Known limits

- PDFs lose 0.07 Recall@10 in the mixed pool because images sometimes outrank the right PDF.
- Videos rarely surface: the calibration treats each query as wanting one item, and a generic action sentence matches many similar clips.
- The cross-modal evaluation sets are small (13 queries) or weakly labelled.
- A PDF page number is where the chunk starts; the match can be on the next page.
