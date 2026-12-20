import glob
import numpy as np
import pandas as pd
import torch
import open_clip
from PIL import Image

DATA_DIR = "data/eval/"
BATCH_SIZE = 64

model, _, image_preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
model.eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")

records = pd.read_parquet(DATA_DIR + "records.parquet")
already_embedded = {record_id for path in glob.glob(DATA_DIR + "emb/*.npz") for record_id in np.load(path)["ids"]}
records = records[~records.record_id.isin(already_embedded)].copy()

# image file path for every image and video-frame row
name = records.source_uri.str[4:]
frame_second = (records.offset_ms // 1000).fillna(0).astype(int).astype(str).str.zfill(4)
records["path"] = np.where(
    records.modality == "image",
    DATA_DIR + "corpus/images/" + name,
    DATA_DIR + "corpus/frames/" + name + "/" + frame_second + ".jpg",
)

for modality, group in records.groupby("modality"):
    for start in range(0, len(group), BATCH_SIZE):
        batch = group.iloc[start:start + BATCH_SIZE]

        with torch.no_grad():
            if modality == "pdf":
                vectors = model.encode_text(tokenizer(list(batch.chunk_text)))
            else:
                images = [image_preprocess(Image.open(path).convert("RGB")) for path in batch.path]
                vectors = model.encode_image(torch.stack(images))

        vectors = torch.nn.functional.normalize(vectors, dim=-1).numpy()
        file_name = batch.record_id.iloc[0][:12]
        np.savez(DATA_DIR + f"emb/{file_name}.npz", ids=np.array(list(batch.record_id), dtype=str), v=vectors)
        print(modality, start + len(batch), "/", len(group), flush=True)
