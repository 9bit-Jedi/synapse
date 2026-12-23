"""P3d: dense rerank feature. For every query (713 original + 139 cross-modal) take the BM25 top-10 chunks, embed the union of those chunks with bge-small-en-v1.5 (256 tokens),
and store per query and pdf document the max bge cosine over the document's chunks among that query's candidates (0 if none). Writes data/eval/p3d_bge_feature.npz.
Also times the query-side cost: bge on one query plus its 10 candidate chunks."""
import glob
import json
import re
import time
import lancedb
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

DATA_DIR = "data/eval/"
TABLE_NAME = "pdf_all_pages_250w_laion2b"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CANDIDATES_PER_QUERY = 10
MAX_TOKENS = 256
BATCH_SIZE = 64
THREAD_COUNT = 8
TIMING_QUERY_STEP = 7
TIMING_QUERY_COUNT = 100

queries = [json.loads(line)["query"] for line in open(DATA_DIR + "queries_v2.jsonl")] + [json.loads(line)["query"] for line in open(DATA_DIR + "queries_cross_v2.jsonl")]
table = lancedb.connect(DATA_DIR + "lance").open_table(TABLE_NAME)
pdf_uris = np.sort(table.to_pandas().source_uri.unique())
pdf_position = {uri: position for position, uri in enumerate(pdf_uris)}

candidates_by_query = []
text_by_id = {}
source_by_id = {}
for query in queries:
    plain_text = re.sub(r"[^\w\s]", " ", query)
    hits = table.search(plain_text, query_type="fts").limit(CANDIDATES_PER_QUERY).to_pandas()
    candidates_by_query.append(list(hits.record_id))
    text_by_id.update(zip(hits.record_id, hits.text))
    source_by_id.update(zip(hits.record_id, hits.source_uri))
union_ids = sorted(text_by_id, key=lambda record_id: len(text_by_id[record_id]))
print(len(queries), "queries;", len(union_ids), "unique candidate chunks", flush=True)

torch.set_num_threads(THREAD_COUNT)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).eval()


def embed(texts):
    tokens = tokenizer(texts, padding="longest", truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
    with torch.inference_mode():
        vectors = model(**tokens).last_hidden_state[:, 0]
    return torch.nn.functional.normalize(vectors, dim=-1).numpy()


# chunks embedded by an earlier run (same model and token limit) are reused
start_time = time.time()
chunk_vectors = {}
if glob.glob(DATA_DIR + "p3d_bge_chunks.npz"):
    saved = np.load(DATA_DIR + "p3d_bge_chunks.npz")
    chunk_vectors = dict(zip(saved["ids"], saved["v"]))
todo_ids = [record_id for record_id in union_ids if record_id not in chunk_vectors]
print(len(chunk_vectors), "chunks reused,", len(todo_ids), "to embed", flush=True)
for start in range(0, len(todo_ids), BATCH_SIZE):
    batch_ids = todo_ids[start:start + BATCH_SIZE]
    for record_id, vector in zip(batch_ids, embed([text_by_id[record_id] for record_id in batch_ids])):
        chunk_vectors[record_id] = vector
    print(start + len(batch_ids), "/", len(todo_ids), flush=True)
embedding_seconds = time.time() - start_time
saved_ids = list(chunk_vectors)
np.savez(DATA_DIR + "p3d_bge_chunks.npz", ids=np.array(saved_ids, dtype=str), v=np.stack([chunk_vectors[record_id] for record_id in saved_ids]))

query_vectors = np.concatenate([embed([QUERY_PREFIX + query for query in queries[start:start + BATCH_SIZE]]) for start in range(0, len(queries), BATCH_SIZE)])
feature = np.zeros((len(queries), len(pdf_uris)), dtype=np.float32)
for number, candidate_ids in enumerate(candidates_by_query):
    for record_id in candidate_ids:
        column = pdf_position[source_by_id[record_id]]
        feature[number, column] = max(feature[number, column], float(query_vectors[number] @ chunk_vectors[record_id]))

query_side_milliseconds = []
for number in range(0, len(queries), TIMING_QUERY_STEP)[:TIMING_QUERY_COUNT]:
    timing_start = time.time()
    embed([QUERY_PREFIX + queries[number]])
    embed([text_by_id[record_id] for record_id in candidates_by_query[number]])
    query_side_milliseconds.append((time.time() - timing_start) * 1000)
load_average = open("/proc/loadavg").read().split()[:3]
np.savez(DATA_DIR + "p3d_bge_feature.npz", feature=feature, union_count=len(union_ids))
print(f"{len(todo_ids)} new chunks embedded in {embedding_seconds:.0f} s = {len(todo_ids) / max(embedding_seconds, 1e-9):.1f} chunks/s (union {len(union_ids)}); load average {load_average}")
print(f"query-side bge (1 query + 10 chunks at {MAX_TOKENS} tokens), {len(query_side_milliseconds)} queries: p50 {np.percentile(query_side_milliseconds, 50):.0f} ms, p95 {np.percentile(query_side_milliseconds, 95):.0f} ms")
