import json, random, re, pypdfium2 as pdfium
random.seed(0); D = "data/eval/"; Q = []
for m in random.sample([json.loads(l) for l in open(D+"images_meta.jsonl")], 40):
    Q.append(dict(query=m["captions"][0], relevant_ids=[m["record_id"]], gt_modality="image"))
for m in random.sample([json.loads(l) for l in open(D+"pdfs_meta.jsonl")], 40):
    t = pdfium.PdfDocument(D+m["file"])[1].get_textpage().get_text_range()
    s = [x.strip() for x in re.split(r"(?<=\.)\s+", t.replace("\r\n", " ").replace("\n", " ")) if 10 <= len(x.split()) <= 30 and not re.search(r"[\[\]{}|^]|\d{4}", x)]
    if s: Q.append(dict(query=random.choice(s), relevant_ids=[m["record_id"]], gt_modality="pdf"))
with open(D+"queries.jsonl", "w") as f:
    for i, q in enumerate(Q): f.write(json.dumps(dict(qid=f"q{i:03d}", **q))+"\n")
print(len(Q))
