import json, hashlib, zipfile, av, pandas as pd, pathlib
D = "data/eval/"; Z = "data/downloads/charades_small/"
q = pd.read_csv(Z+"charades-sta-test-small.csv"); ids = list(dict.fromkeys(q.video))[:20]; q = q[q.video.isin(ids)]
z = zipfile.ZipFile(Z+"videos_small.zip"); R = []
for v in ids:
    p = pathlib.Path(D+f"corpus/videos/{v}.mp4"); p.parent.mkdir(exist_ok=True); p.write_bytes(z.read(f"{v}.mp4"))
    f = pathlib.Path(D+f"corpus/frames/{v}"); f.mkdir(parents=True, exist_ok=True); last = -1
    for fr in av.open(str(p)).decode(video=0):
        s = int(fr.time)
        if s > last: fr.to_image().resize((224, 224)).save(f/f"{s:04d}.jpg"); R.append((hashlib.sha1(f"vid:{v}|{s*1000}".encode()).hexdigest(), f"vid:{v}", "video", None, float(s*1000))); last = s
r = pd.read_parquet(D+"records.parquet"); r = r[r.modality != "video"]
pd.concat([r, pd.DataFrame(R, columns=r.columns)]).to_parquet(D+"records.parquet")
Q = [json.loads(l) for l in open(D+"queries.jsonl")]; Q = [x for x in Q if x["gt_modality"] != "video"]
for x in q.itertuples(): Q.append(dict(qid=f"q{len(Q):03d}", query=x.query, relevant_ids=[f"vid:{x.video}"], gt_modality="video", start=x.start, end=x.end))
open(D+"queries.jsonl", "w").write("".join(json.dumps(x)+"\n" for x in Q))
print(len(ids), "videos", len(R), "frames", len(q), "queries")
