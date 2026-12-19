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
mu = {k: V[mod == k].mean(0) for k in ("image", "pdf")}
Vc = nz(V - np.stack([mu[k] for k in mod])); Sc = nz(q - mu["pdf"]) @ Vc.T
Sz = S.copy()
for k in ("image", "pdf"): c = mod == k; Sz[:, c] = (S[:, c] - S[:, c].mean()) / S[:, c].std()
def rrf(s):
    sc = {}
    for k in ("image", "pdf"):
        for rank, (u, md) in enumerate(top(np.where(mod == k, s, -9), 10)): sc[(u, md)] = sc.get((u, md), 0) + 1 / (60 + rank + 1)
    return sorted(sc, key=lambda x: -sc[x])[:10]
def run(fn):
    out = {}
    for g in ("image", "pdf", "image,pdf"):
        R, N, W, n = [], [], 0, 0
        for i, x in enumerate(Q):
            if x["gt_modality"] != g: continue
            res = fn(i); rel = set(x["relevant_ids"]); hit = [u in rel for u, _ in res]
            R.append(sum(hit) / len(rel)); N.append(sum(h / np.log2(p + 2) for p, h in enumerate(hit)) / sum(1 / np.log2(p + 2) for p in range(min(len(rel), 10))))
            W += sum(md not in g.split(",") for _, md in res); n += 10
        out[g] = (len(R), np.mean(R), np.mean(N), W / n)
    return out
V_ = {"baseline": lambda i: top(S[i]), "centered": lambda i: top(Sc[i]), "z-score": lambda i: top(Sz[i]), "rrf": lambda i: rrf(S[i])}
L = ["| variant | group | n | Recall@10 | NDCG@10 | intrusion |", "|---|---|---|---|---|---|"]
for name, fn in V_.items():
    for g, (n, rc, nd, w) in run(fn).items(): L.append(f"| {name} | {g} | {n} | {rc:.3f} | {nd:.3f} | {'-' if ',' in g else f'{w:.3f}'} |")
open(D+"results.md", "w").write("\n".join(L)); print("\n".join(L))
