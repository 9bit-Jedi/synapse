import json, hashlib, pandas as pd, pypdfium2 as pdfium, open_clip
tk = open_clip.get_tokenizer('ViT-B-32')
n = lambda x: int((tk([x])[0] != 0).sum())
D = "data/eval/"; R = []; E = []
rid = lambda u, i: hashlib.sha1(f"{u}|{i}".encode()).hexdigest()
for l in open(D+"images_meta.jsonl"):
    u = json.loads(l)["record_id"]; R.append((rid(u, 0), u, "image", None, None))
for l in open(D+"pdfs_meta.jsonl"):
    m = json.loads(l); u = m["record_id"]; d = pdfium.PdfDocument(D+m["file"])
    w = " ".join(d[i].get_textpage().get_text_range() for i in range(min(3, len(d)))).split()
    if len(" ".join(w)) < 200: E.append((u, "no text")); continue
    cs = []
    for s in range(0, len(w), 24):
        c = w[s:s+30]
        while n(" ".join(c)) >= 76: c = c[:-2]
        cs.append(" ".join(c))
    if len(cs) > 1 and len(cs[-1].split()) < 10: cs.pop()
    R += [(rid(u, i), u, "pdf", c, None) for i, c in enumerate(cs)]
c = ["record_id", "source_uri", "modality", "chunk_text", "offset_ms"]
pd.DataFrame(R, columns=c).to_parquet(D+"records.parquet"); pd.DataFrame(E, columns=["source_uri", "error"]).to_parquet(D+"errors.parquet")
print(len(R), len(E))
