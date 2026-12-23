"""Embed the full text of every 250-word PDF chunk with bge-small-en-v1.5 (512 tokens, CLS pooling). Writes data/eval/emb_bge/*.npz."""
import glob
import re
import lancedb
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

DATA_DIR = "data/eval/"
TABLE_NAME = "pdf_all_pages_250w_laion2b"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
MAX_TOKENS = 512
BATCH_SIZE = 64
THREAD_COUNT = 6

torch.set_num_threads(THREAD_COUNT)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).eval()
chunks = lancedb.connect(DATA_DIR + "lance").open_table(TABLE_NAME).to_pandas()[["record_id", "text"]]
already_embedded = {record_id for path in glob.glob(DATA_DIR + "emb_bge/*.npz") for record_id in np.load(path)["ids"]}
todo = chunks[~chunks.record_id.isin(already_embedded)]
todo = todo.iloc[np.argsort(todo.text.str.len().values)]
for start in range(0, len(todo), BATCH_SIZE):
    batch = todo.iloc[start:start + BATCH_SIZE]
    tokens = tokenizer(list(batch.text), padding="longest", truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
    with torch.inference_mode():
        vectors = model(**tokens).last_hidden_state[:, 0]
    vectors = torch.nn.functional.normalize(vectors, dim=-1).numpy()
    file_name = re.sub(r"\W", "_", batch.record_id.iloc[0])[:60]
    np.savez(DATA_DIR + f"emb_bge/{file_name}.npz", ids=np.array(list(batch.record_id), dtype=str), v=vectors)
    print(start + len(batch), "/", len(todo), flush=True)
