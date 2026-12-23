"""Search the mixed corpus: python scripts/v2/search.py "query one" "query two" ...
Top 10 merged results with calibrated probabilities (fusion rule in data/eval/p2_fusion_params.json) and the confidence that the top 5 contain a relevant result.
Loads only the CLIP model, the LanceDB tables (media_clip_b32_laion2b, pdf_chunks_250w_laion2b) and the fusion parameters."""
import json
import re
import sys
import time
import lancedb
import numpy as np
import open_clip
import torch

DATA_DIR = "data/eval/"
PDF_TABLE_NAME = "pdf_chunks_250w_laion2b"
MEDIA_TABLE_NAME = "media_clip_b32_laion2b"
TOP_K = 10
CONFIDENCE_RANKS = 5
BM25_CHUNK_LIMIT = 2000
WINDOW_FRAMES = 8
WINDOW_STRIDE = 2
SNIPPET_CHARACTERS = 110
LABEL_SCHEME = "strict"  # one fusion rule for every modality (video too)

load_start = time.time()
fusion = json.load(open(DATA_DIR + "p2_fusion_params.json"))
chunk_frequency = fusion["chunk_frequency"]
chunk_total = fusion["chunk_total"]

model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
tokenizer = open_clip.get_tokenizer("ViT-B-32")

database = lancedb.connect(DATA_DIR + "lance")
media = database.open_table(MEDIA_TABLE_NAME).to_pandas().sort_values(["modality", "source_uri", "second"]).reset_index(drop=True)
images = media[media.modality == "image"].reset_index(drop=True)
frames = media[media.modality == "video"].reset_index(drop=True)
image_vectors = np.stack(images.vector.values)
frame_vectors = np.stack(frames.vector.values)
video_uris, video_first_frame = np.unique(frames.source_uri.values, return_index=True)
video_end_frame = np.append(video_first_frame[1:], len(frames))
video_duration_seconds = frames.second.values[video_end_frame - 1] + 1

pdf_table = database.open_table(PDF_TABLE_NAME)
chunks = pdf_table.to_pandas()
pdf_uris = np.sort(chunks.source_uri.unique())
pdf_position = {uri: position for position, uri in enumerate(pdf_uris)}
chunks["pdf_position"] = chunks.source_uri.map(pdf_position)
chunks = chunks.sort_values(["pdf_position", "chunk_index"]).reset_index(drop=True)
chunk_vectors = np.stack(chunks.vector.values)
pdf_first_chunk = np.searchsorted(chunks.pdf_position.values, np.arange(len(pdf_uris)))
pdf_end_chunk = np.append(pdf_first_chunk[1:], len(chunks))

# video windows: mean of 8 frame vectors (stride 2), re-normalised, with start second
window_vectors = []
window_start_seconds = []
video_first_window = []
for first, end in zip(video_first_frame, video_end_frame):
    video_first_window.append(len(window_vectors))
    for start in range(0, max(end - first - WINDOW_FRAMES, 0) + 1, WINDOW_STRIDE):
        mean_vector = frame_vectors[first + start:first + start + WINDOW_FRAMES].mean(axis=0)
        window_vectors.append(mean_vector / np.linalg.norm(mean_vector))
        window_start_seconds.append(frames.second.values[first + start])
window_vectors = np.array(window_vectors)
window_start_seconds = np.array(window_start_seconds)
video_first_window = np.array(video_first_window)
video_end_window = np.append(video_first_window[1:], len(window_vectors))
print(f"loaded in {time.time() - load_start:.1f} s")


def calibrate(modality, feature_arrays):
    parameters = fusion["parameters"][modality + "|" + LABEL_SCHEME]
    feature_matrix = np.stack([feature_arrays[name] for name in parameters["features"]], axis=1)
    logits = ((feature_matrix - np.array(parameters["mean"])) / np.array(parameters["std"])) @ np.array(parameters["coefficients"][:-1]) + parameters["coefficients"][-1]
    return 1 / (1 + np.exp(-np.clip(logits, -30, 30)))


def document_features(query_text):
    """Raw features of every document, by modality (image, video, pdf; documents sorted by uri), plus the window and chunk cosines used for display."""
    with torch.no_grad():
        query_vector = torch.nn.functional.normalize(model.encode_text(tokenizer([query_text])), dim=-1).numpy()[0]

    image_cosines = image_vectors @ query_vector
    frame_cosines = frame_vectors @ query_vector
    best_frame_per_video = np.maximum.reduceat(frame_cosines, video_first_frame)
    window_cosines = window_vectors @ query_vector
    best_window_per_video = np.maximum.reduceat(window_cosines, video_first_window)
    chunk_cosines = chunk_vectors @ query_vector
    best_chunk_per_pdf = np.maximum.reduceat(chunk_cosines, pdf_first_chunk)

    plain_text = re.sub(r"[^\w\s]", " ", query_text)
    terms = set(re.findall(r"\w+", plain_text.lower()))
    idf_sum = sum(np.log(1 + (chunk_total - chunk_frequency.get(term, 0) + 0.5) / (chunk_frequency.get(term, 0) + 0.5)) for term in terms)
    bm25 = np.zeros(len(pdf_uris))
    hits = pdf_table.search(plain_text, query_type="fts").limit(BM25_CHUNK_LIMIT).to_pandas()
    for uri, score in zip(hits.source_uri, hits["_score"]):
        position = pdf_position[uri]
        bm25[position] = max(bm25[position], score)

    features = {
        "image": {"clip": image_cosines},
        "video": {"clip": best_frame_per_video, "clip_window": best_window_per_video},
        "pdf": {"clip_pdf_all": best_chunk_per_pdf, "bm25": bm25, "bm25_per_idf": bm25 / idf_sum},
    }
    return features, window_cosines, chunk_cosines


def score_documents(query_text):
    """Calibrated probability of every document (images, then videos, then pdfs) plus the raw cosines other scripts need."""
    features, window_cosines, chunk_cosines = document_features(query_text)
    probabilities = np.concatenate([calibrate(modality, features[modality]) for modality in ("image", "video", "pdf")])
    return probabilities, features["image"]["clip"], features["pdf"]["clip_pdf_all"], window_cosines, chunk_cosines


def search(query_text):
    probabilities, image_cosines, best_chunk_per_pdf, window_cosines, chunk_cosines = score_documents(query_text)
    top = np.argsort(-probabilities)[:TOP_K]

    confidence_parameters = fusion["parameters"]["top5_confidence"]
    top_probabilities = probabilities[top]
    confidence_features = np.array([top_probabilities[0], top_probabilities[0] - top_probabilities[CONFIDENCE_RANKS - 1]])
    confidence_logit = ((confidence_features - np.array(confidence_parameters["mean"])) / np.array(confidence_parameters["std"])) @ np.array(confidence_parameters["coefficients"][:-1]) + confidence_parameters["coefficients"][-1]
    confidence = 1 / (1 + np.exp(-confidence_logit))
    print(f"confidence that the top {CONFIDENCE_RANKS} contain a relevant result: {confidence:.2f}" + ("  (low confidence)" if confidence < confidence_parameters["line"] else ""))

    image_count = len(images)
    video_count = len(video_uris)
    for rank, index in enumerate(top, start=1):
        if index < image_count:
            name = images.source_uri[index][4:]
            print(f"{rank:2d}. {probabilities[index]:.3f}  image {DATA_DIR}corpus/images/{name}")
        elif index < image_count + video_count:
            position = index - image_count
            best_window = video_first_window[position] + window_cosines[video_first_window[position]:video_end_window[position]].argmax()
            start_second = window_start_seconds[best_window]
            end_second = min(start_second + WINDOW_FRAMES, video_duration_seconds[position])
            print(f"{rank:2d}. {probabilities[index]:.3f}  video {DATA_DIR}corpus/videos/{video_uris[position][4:]}.mp4  {start_second}-{end_second} s")
        else:
            position = index - image_count - video_count
            chunk_range = np.arange(pdf_first_chunk[position], pdf_end_chunk[position])
            best_chunk = chunks.iloc[chunk_range[chunk_cosines[chunk_range].argmax()]]
            print(f"{rank:2d}. {probabilities[index]:.3f}  pdf   {DATA_DIR}corpus/pdfs/{pdf_uris[position][4:]}.pdf  page {best_chunk.page}  \"{best_chunk.text[:SNIPPET_CHARACTERS]}\"")


for query_text in sys.argv[1:]:
    search_start = time.time()
    print(f"\n> {query_text}")
    search(query_text)
    print(f"search time: {(time.time() - search_start) * 1000:.0f} ms")
