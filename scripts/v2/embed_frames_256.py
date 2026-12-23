"""Embed the 256-px video frames with OpenCLIP's own preprocess. Writes data/eval/emb_v2/*.npz. Optional argument: number of frames, for timing."""
import glob
import sys
import time
import numpy as np
import pandas as pd
import torch
import open_clip
from PIL import Image

DATA_DIR = "data/eval/"
BATCH_SIZE = 64

model, _, image_preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
model.eval()

records = pd.read_parquet(DATA_DIR + "records.parquet")
frames = records[records.modality == "video"]
already_embedded = {record_id for path in glob.glob(DATA_DIR + "emb_v2/*.npz") for record_id in np.load(path)["ids"]}
frames = frames[~frames.record_id.isin(already_embedded)]
if len(sys.argv) > 1:
    frames = frames.iloc[:int(sys.argv[1])]

frame_seconds = (frames.offset_ms // 1000).astype(int).astype(str).str.zfill(4)
paths = DATA_DIR + "corpus/frames_256/" + frames.source_uri.str[4:] + "/" + frame_seconds + ".jpg"

start_time = time.time()
for start in range(0, len(frames), BATCH_SIZE):
    batch_ids = list(frames.record_id.iloc[start:start + BATCH_SIZE])
    images = [image_preprocess(Image.open(path).convert("RGB")) for path in paths.iloc[start:start + BATCH_SIZE]]
    with torch.no_grad():
        vectors = model.encode_image(torch.stack(images))
    vectors = torch.nn.functional.normalize(vectors, dim=-1).numpy()
    np.savez(DATA_DIR + f"emb_v2/{batch_ids[0][:12]}.npz", ids=np.array(batch_ids, dtype=str), v=vectors)
    print(start + len(batch_ids), "/", len(frames), flush=True)

elapsed = time.time() - start_time
print(f"{len(frames)} frames in {elapsed:.1f} s = {len(frames) / elapsed:.1f} frames/s")
