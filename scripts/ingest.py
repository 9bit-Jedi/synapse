import json
import hashlib
import pandas as pd
import pypdfium2 as pdfium
import open_clip

DATA_DIR = "data/eval/"
PAGES_PER_PDF = 3
WORDS_PER_CHUNK = 30
WORDS_BETWEEN_CHUNK_STARTS = 24
MAX_CLIP_TOKENS = 75
MIN_TAIL_CHUNK_WORDS = 10
MIN_PDF_CHARACTERS = 200

tokenizer = open_clip.get_tokenizer("ViT-B-32")
records = []
errors = []

for line in open(DATA_DIR + "images_meta.jsonl"):
    source_uri = json.loads(line)["record_id"]
    record_id = hashlib.sha1(f"{source_uri}|0".encode()).hexdigest()
    records.append((record_id, source_uri, "image", None, None))

for line in open(DATA_DIR + "pdfs_meta.jsonl"):
    meta = json.loads(line)
    source_uri = meta["record_id"]

    pdf = pdfium.PdfDocument(DATA_DIR + meta["file"])
    page_count = min(PAGES_PER_PDF, len(pdf))
    page_texts = [pdf[page].get_textpage().get_text_range() for page in range(page_count)]
    words = " ".join(page_texts).split()

    if len(" ".join(words)) < MIN_PDF_CHARACTERS:
        errors.append((source_uri, "no text"))
        continue

    chunks = []
    for start in range(0, len(words), WORDS_BETWEEN_CHUNK_STARTS):
        chunk_words = words[start:start + WORDS_PER_CHUNK]
        # CLIP reads at most 77 tokens, so drop words until the chunk fits
        while (tokenizer([" ".join(chunk_words)])[0] != 0).sum() > MAX_CLIP_TOKENS:
            chunk_words = chunk_words[:-2]
        chunks.append(" ".join(chunk_words))

    if len(chunks) > 1 and len(chunks[-1].split()) < MIN_TAIL_CHUNK_WORDS:
        chunks.pop()

    for index, chunk in enumerate(chunks):
        record_id = hashlib.sha1(f"{source_uri}|{index}".encode()).hexdigest()
        records.append((record_id, source_uri, "pdf", chunk, None))

record_columns = ["record_id", "source_uri", "modality", "chunk_text", "offset_ms"]
pd.DataFrame(records, columns=record_columns).to_parquet(DATA_DIR + "records.parquet")
pd.DataFrame(errors, columns=["source_uri", "error"]).to_parquet(DATA_DIR + "errors.parquet")
print(len(records), len(errors))
