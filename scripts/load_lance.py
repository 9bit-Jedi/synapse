import glob
import numpy as np
import pandas as pd
import lancedb

DATA_DIR = "data/eval/"

cache_files = [np.load(path) for path in glob.glob(DATA_DIR + "emb/*.npz")]
embeddings = pd.DataFrame({
    "record_id": np.concatenate([cache["ids"] for cache in cache_files]),
    "vector": list(np.concatenate([cache["v"] for cache in cache_files])),
})

records = pd.read_parquet(DATA_DIR + "records.parquet").merge(embeddings, on="record_id")
records["offset_ms"] = records["offset_ms"].astype("float64")

database = lancedb.connect(DATA_DIR + "lance")
table = database.create_table("items_openclip_b32_laion2b", records, mode="overwrite")
print(table.count_rows(), table.schema.names)
