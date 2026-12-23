"""All-page PDF index. About 250-word chunks (50-word overlap), CLIP embedding of each chunk's first 77 tokens, LanceDB table with full-text index.
The exact sentence of every pdf query is removed from its own document before chunking, so no query is found verbatim."""
import glob
import json
import re
import numpy as np
import pandas as pd
import pypdfium2 as pdfium
import torch
import open_clip
import lancedb

DATA_DIR = "data/eval/"
WORDS_PER_CHUNK = 250
WORDS_BETWEEN_CHUNK_STARTS = 200
MIN_TAIL_CHUNK_WORDS = 50
BATCH_SIZE = 64
TABLE_NAME = "pdf_all_pages_250w_laion2b"

queries = [json.loads(line) for line in open(DATA_DIR + "queries_v2.jsonl")]
sentences_by_document = {}
for query in queries:
    if query["gt_modality"] == "pdf":
        sentences_by_document.setdefault(query["relevant_ids"][0], []).append(query["query"])

chunks = []
removed_sentence_count = 0
for line in open(DATA_DIR + "pdfs_meta.jsonl"):
    meta = json.loads(line)
    pdf = pdfium.PdfDocument(DATA_DIR + meta["file"])
    page_texts = []
    for page in range(len(pdf)):
        page_text = pdf[page].get_textpage().get_text_range().replace("\r\n", " ").replace("\n", " ")
        for sentence in sentences_by_document.get(meta["record_id"], []):
            if sentence in page_text:
                page_text = page_text.replace(sentence, " ")
                removed_sentence_count += 1
        page_texts.append(page_text)
    words = " ".join(page_texts).split()

    document_chunks = []
    for start in range(0, len(words), WORDS_BETWEEN_CHUNK_STARTS):
        document_chunks.append(" ".join(words[start:start + WORDS_PER_CHUNK]))
    if len(document_chunks) > 1 and len(document_chunks[-1].split()) < MIN_TAIL_CHUNK_WORDS:
        document_chunks.pop()
    for index, chunk in enumerate(document_chunks):
        chunks.append((f"{meta['record_id']}|{index}", meta["record_id"], index, chunk))

chunk_table = pd.DataFrame(chunks, columns=["record_id", "source_uri", "chunk_index", "text"])
queries_total = sum(len(sentences) for sentences in sentences_by_document.values())
print(len(chunk_table), "chunks;", removed_sentence_count, "of", queries_total, "query sentences removed from indexed text", flush=True)

model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
model.eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")
already_embedded = {record_id for path in glob.glob(DATA_DIR + "emb_pdf250/*.npz") for record_id in np.load(path)["ids"]}
todo = chunk_table[~chunk_table.record_id.isin(already_embedded)]
for start in range(0, len(todo), BATCH_SIZE):
    batch = todo.iloc[start:start + BATCH_SIZE]
    with torch.no_grad():
        vectors = model.encode_text(tokenizer(list(batch.text)))
    vectors = torch.nn.functional.normalize(vectors, dim=-1).numpy()
    file_name = re.sub(r"\W", "_", batch.record_id.iloc[0])[:60]
    np.savez(DATA_DIR + f"emb_pdf250/{file_name}.npz", ids=np.array(list(batch.record_id), dtype=str), v=vectors)
    print(start + len(batch), "/", len(todo), flush=True)

cache_files = [np.load(path) for path in glob.glob(DATA_DIR + "emb_pdf250/*.npz")]
embeddings = pd.DataFrame({
    "record_id": np.concatenate([cache["ids"] for cache in cache_files]),
    "vector": list(np.concatenate([cache["v"] for cache in cache_files])),
})
table = lancedb.connect(DATA_DIR + "lance").create_table(TABLE_NAME, chunk_table.merge(embeddings, on="record_id"), mode="overwrite")
table.create_fts_index("text", use_tantivy=False, remove_stop_words=True, stem=True, language="English", replace=True)
print(table.count_rows(), "rows in", TABLE_NAME)
