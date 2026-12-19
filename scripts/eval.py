import json, numpy as np, torch, open_clip, lancedb
D = "data/eval/"
m, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k"); tk = open_clip.get_tokenizer("ViT-B-32")
Q = [json.loads(l) for l in open(D+"queries.jsonl")]
with torch.no_grad(): q = torch.nn.functional.normalize(m.encode_text(tk([x["query"] for x in Q])), dim=-1).numpy()
t = lancedb.connect(D+"lance").open_table("items_openclip_b32_laion2b"); r = t.to_pandas()
V = np.stack(r.vector); mod = r.modality.values; uri = r.source_uri.values; nz = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
for i in range(5): assert uri[(q[i] @ V.T).argmax()] == t.search(q[i]).metric("cosine").limit(1).to_list()[0]["source_uri"]  # numpy == LanceDB exact
S = q @ V.T
def top(s, k=10):  # collapse chunks to source (max score), return top-k (uri, modality)
    o = np.argsort(-s); seen = {}
    for j in o:
        if uri[j] not in seen: seen[uri[j]] = mod[j]
        if len(seen) == k: break
    return list(seen.items())
MODS = ("image", "pdf", "video"); mu = {k: V[mod == k].mean(0) for k in MODS}
Vc = nz(V - np.stack([mu[k] for k in mod])); Sc = nz(q - mu["pdf"]) @ Vc.T
Sz = S.copy()
for k in MODS: c = mod == k; Sz[:, c] = (S[:, c] - S[:, c].mean()) / S[:, c].std()
keep = np.ones(len(V), bool)  # dedupe: drop video frames with cosine >= 0.92 to the last kept frame
for u in set(uri[mod == "video"]):
    ix = np.where(uri == u)[0]; ix = ix[np.argsort(r.offset_ms.values[ix])]; last = ix[0]
    for j in ix[1:]:
        if V[j] @ V[last] >= 0.92: keep[j] = False
        else: last = j
Sd = np.where(keep, Sz, -9)
def rrf(s):
    sc = {}
    for k in MODS:
        for rank, (u, md) in enumerate(top(np.where(mod == k, s, -9), 10)): sc[(u, md)] = sc.get((u, md), 0) + 1 / (60 + rank + 1)
    return sorted(sc, key=lambda x: -sc[x])[:10]
def run(fn):
    out = {}
    for g in ("image", "pdf", "video", "image,pdf"):
        R, N, W, n = [], [], 0, 0
        for i, x in enumerate(Q):
            if x["gt_modality"] != g: continue
            res = fn(i); rel = set(x["relevant_ids"]); hit = [u in rel for u, _ in res]
            R.append(sum(hit) / len(rel)); N.append(sum(h / np.log2(p + 2) for p, h in enumerate(hit)) / sum(1 / np.log2(p + 2) for p in range(min(len(rel), 10))))
            W += sum(md not in g.split(",") for _, md in res); n += 10
        out[g] = (len(R), np.mean(R), np.mean(N), W / n)
    return out
V_ = {"baseline": lambda i: top(S[i]), "centered": lambda i: top(Sc[i]), "z-score": lambda i: top(Sz[i]), "rrf": lambda i: rrf(S[i]), "z-score+dedupe": lambda i: top(Sd[i])}
L = ["| variant | group | n | Recall@10 | NDCG@10 | intrusion |", "|---|---|---|---|---|---|"]
for name, fn in V_.items():
    for g, (n, rc, nd, w) in run(fn).items(): L.append(f"| {name} | {g} | {n} | {rc:.3f} | {nd:.3f} | {'-' if ',' in g else f'{w:.3f}'} |")
def tiou(i, dd, d):  # best-frame window inside the true video: contiguous seconds within d of the max score; removed frames inherit the last kept score
    x = Q[i]; ix = np.where(uri == x["relevant_ids"][0])[0]; ix = ix[np.argsort(r.offset_ms.values[ix])]; s = S[i][ix].copy()
    if dd:
        for p in range(1, len(ix)):
            if not keep[ix[p]]: s[p] = s[p - 1]
    a = l = rr = s.argmax()
    while l > 0 and s[l - 1] >= s[a] - d: l -= 1
    while rr < len(s) - 1 and s[rr + 1] >= s[a] - d: rr += 1
    inter = max(0, min(rr + 1, x["end"]) - max(l, x["start"])); return inter / ((rr + 1 - l) + (x["end"] - x["start"]) - inter)
i0 = next(i for i, x in enumerate(Q) if x["gt_modality"] == "video"); S0 = S[i0].copy()  # self-check: oracle scores must give tIoU ~1
ix = np.where(uri == Q[i0]["relevant_ids"][0])[0]; ix = ix[np.argsort(r.offset_ms.values[ix])]; S[i0][ix] = [float(Q[i0]["start"] <= p < Q[i0]["end"]) for p in range(len(ix))]
assert tiou(i0, False, 0.5) > 0.8; S[i0] = S0
vi = [i for i, x in enumerate(Q) if x["gt_modality"] == "video"]
L += ["", f"video frames kept after dedupe: {keep[mod == 'video'].sum()} of {(mod == 'video').sum()}", "", "| moment window | dedupe | n | mean tIoU | share tIoU>=0.5 |", "|---|---|---|---|---|"]
for d in (0.02, 0.05):
    for dd in (False, True):
        t_ = [tiou(i, dd, d) for i in vi]; L.append(f"| within {d} of max | {dd} | {len(t_)} | {np.mean(t_):.3f} | {np.mean([x >= .5 for x in t_]):.3f} |")
open(D+"results.md", "w").write("\n".join(L)); print("\n".join(L))
