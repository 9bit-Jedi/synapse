"""Add files to the existing search tables, no rebuild: python scripts/v2/ingest.py file1 file2 ...
.jpg/.jpeg/.png -> one image vector; .pdf -> 250-word chunks (50 overlap) with a page number, CLIP text vectors, full-text index update; .mp4 -> frames at 1 fps (short side 256), CLIP vectors.
Files are copied into data/eval/corpus/ and appended to the LanceDB tables media_clip_b32_laion2b and pdf_chunks_250w_laion2b. A file whose content hash is already in data/eval/ingested_files.json is skipped."""
import hashlib
import io
import json
import pathlib
import shutil
import sys
import time
import av
import lancedb
import numpy as np
import open_clip
import pypdfium2 as pdfium
import torch
from PIL import Image

DATA_DIR = "data/eval/"
MEDIA_TABLE_NAME = "media_clip_b32_laion2b"
PDF_TABLE_NAME = "pdf_chunks_250w_laion2b"
REGISTRY_FILE = DATA_DIR + "ingested_files.json"
SHORT_SIDE = 256
WORDS_PER_CHUNK = 250
WORDS_BETWEEN_CHUNK_STARTS = 200
MIN_TAIL_CHUNK_WORDS = 50
BATCH_SIZE = 64
FOLDER_BY_SUFFIX = {".jpg": "images", ".jpeg": "images", ".png": "images", ".mp4": "videos", ".pdf": "pdfs"}

model, _, image_preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
model.eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")
database = lancedb.connect(DATA_DIR + "lance")
media_table = database.open_table(MEDIA_TABLE_NAME)
pdf_table = database.open_table(PDF_TABLE_NAME)
registry = json.load(open(REGISTRY_FILE)) if pathlib.Path(REGISTRY_FILE).exists() else {}


def embed_images(images):
    vectors = []
    for start in range(0, len(images), BATCH_SIZE):
        batch = torch.stack([image_preprocess(image.convert("RGB")) for image in images[start:start + BATCH_SIZE]])
        with torch.no_grad():
            vectors.append(torch.nn.functional.normalize(model.encode_image(batch), dim=-1).numpy())
    return np.concatenate(vectors)


def embed_texts(texts):
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        with torch.no_grad():
            vectors.append(torch.nn.functional.normalize(model.encode_text(tokenizer(texts[start:start + BATCH_SIZE])), dim=-1).numpy())
    return np.concatenate(vectors)


for argument in sys.argv[1:]:
    path = pathlib.Path(argument)
    start_time = time.time()
    content_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if content_hash in registry:
        print(f"skipped {path.name}: already ingested as {registry[content_hash]['uri']}")
        continue

    suffix = path.suffix.lower()
    if suffix not in FOLDER_BY_SUFFIX:
        print(f"skipped {path.name}: unsupported type {suffix}")
        continue
    destination = pathlib.Path(DATA_DIR + "corpus/" + FOLDER_BY_SUFFIX[suffix] + "/" + path.name)
    if destination.exists():
        print(f"skipped {path.name}: a different file with this name is already in {destination.parent}")
        continue

    if FOLDER_BY_SUFFIX[suffix] == "images":
        uri = "img:" + path.name
        shutil.copy(path, destination)
        vectors = embed_images([Image.open(path)])
        media_table.add([dict(record_id=uri + "|0", source_uri=uri, modality="image", second=0, vector=vectors[0])])
        detail = "1 image"

    elif suffix == ".mp4":
        uri = "vid:" + path.stem
        shutil.copy(path, destination)
        frames = []
        frame_seconds = []
        last_second = -1
        for frame in av.open(str(path)).decode(video=0):
            second = int(frame.time)
            if second <= last_second:
                continue
            image = frame.to_image()
            scale = SHORT_SIDE / min(image.size)
            resized = image.resize((round(image.width * scale), round(image.height * scale)))
            jpeg_buffer = io.BytesIO()
            resized.save(jpeg_buffer, format="JPEG")
            frames.append(Image.open(io.BytesIO(jpeg_buffer.getvalue())))
            frame_seconds.append(second)
            last_second = second
        vectors = embed_images(frames)
        media_table.add([dict(record_id=f"{uri}|{second}", source_uri=uri, modality="video", second=second, vector=vector) for second, vector in zip(frame_seconds, vectors)])
        detail = f"{len(frames)} frames"

    else:
        uri = "pdf:" + path.stem
        shutil.copy(path, destination)
        pdf = pdfium.PdfDocument(str(path))
        words = []
        page_starts = []
        for page in range(len(pdf)):
            page_starts.append(len(words))
            words += pdf[page].get_textpage().get_text_range().replace("\r\n", " ").replace("\n", " ").split()
        chunk_texts = [" ".join(words[start:start + WORDS_PER_CHUNK]) for start in range(0, len(words), WORDS_BETWEEN_CHUNK_STARTS)]
        if len(chunk_texts) > 1 and len(chunk_texts[-1].split()) < MIN_TAIL_CHUNK_WORDS:
            chunk_texts.pop()
        vectors = embed_texts(chunk_texts)
        pdf_table.add([
            dict(record_id=f"{uri}|{index}", source_uri=uri, chunk_index=index, text=text, vector=vector, page=int(np.searchsorted(page_starts, index * WORDS_BETWEEN_CHUNK_STARTS, side="right")))
            for index, (text, vector) in enumerate(zip(chunk_texts, vectors))
        ])
        pdf_table.optimize()
        detail = f"{len(chunk_texts)} chunks, {len(pdf)} pages"

    elapsed = time.time() - start_time
    registry[content_hash] = dict(file=path.name, uri=uri, seconds=round(elapsed, 2))
    json.dump(registry, open(REGISTRY_FILE, "w"), indent=1)
    print(f"ingested {path.name} as {uri}: {detail}, {elapsed:.1f} s")
