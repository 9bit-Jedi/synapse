import glob, numpy as np, pandas as pd, torch, open_clip
from PIL import Image
D = "data/eval/"; B = 64
m, _, pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k"); m.eval()
tk = open_clip.get_tokenizer("ViT-B-32")
r = pd.read_parquet(D+"records.parquet")
done = {i for f in glob.glob(D+"emb/*.npz") for i in np.load(f)["ids"]}
r = r[~r.record_id.isin(done)]
for mod, g in r.groupby("modality"):
  for k in range(0, len(g), B):
    b = g.iloc[k:k+B]
    with torch.no_grad():
        v = m.encode_image(torch.stack([pre(Image.open(D+(f"corpus/images/{u[4:]}" if mod == "image" else f"corpus/frames/{u[4:]}/{int(o)//1000:04d}.jpg")).convert("RGB")) for u, o in zip(b.source_uri, b.offset_ms)])) if mod != "pdf" else m.encode_text(tk(list(b.chunk_text)))
    v = torch.nn.functional.normalize(v, dim=-1).numpy()
    np.savez(D+f"emb/{b.record_id.iloc[0][:12]}.npz", ids=np.array(list(b.record_id), dtype=str), v=v)
    print(mod, k+len(b), "/", len(g), flush=True)
