import glob, numpy as np, pandas as pd, lancedb
D = "data/eval/"
f = [np.load(x) for x in glob.glob(D+"emb/*.npz")]
e = pd.DataFrame({"record_id": np.concatenate([x["ids"] for x in f]), "vector": list(np.concatenate([x["v"] for x in f]))})
r = pd.read_parquet(D+"records.parquet").merge(e, on="record_id")
r["offset_ms"] = r["offset_ms"].astype("float64")
t = lancedb.connect(D+"lance").create_table("items_openclip_b32_laion2b", r, mode="overwrite")
print(t.count_rows(), t.schema.names)
