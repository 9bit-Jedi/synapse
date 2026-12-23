"""LanceDB table of image vectors and 256-px video frame vectors, for search.py. Table media_clip_b32_laion2b in data/eval/lance: record_id, source_uri, modality, second, vector."""
import glob
import lancedb
import numpy as np
import pandas as pd

DATA_DIR = "data/eval/"
TABLE_NAME = "media_clip_b32_laion2b"

records = pd.read_parquet(DATA_DIR + "records.parquet")
media = records[records.modality.isin(["image", "video"])].copy()
media["second"] = (media.offset_ms.fillna(0) // 1000).astype(int)
media = media.sort_values(["modality", "source_uri", "second"]).reset_index(drop=True)

vectors_by_id = {}
for cache_dir in ("emb/", "emb_v2/"):
    for path in glob.glob(DATA_DIR + cache_dir + "*.npz"):
        cache = np.load(path)
        vectors_by_id.update(zip(cache["ids"], cache["v"]))
media["vector"] = [vectors_by_id[record_id] for record_id in media.record_id]

table = lancedb.connect(DATA_DIR + "lance").create_table(TABLE_NAME, media[["record_id", "source_uri", "modality", "second", "vector"]], mode="overwrite")
print(table.count_rows(), "rows in", TABLE_NAME)
