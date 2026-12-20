import json
import numpy as np
import torch
import open_clip
import lancedb

DATA_DIR = "data/eval/"
TOP_K = 10
MODALITIES = ("image", "pdf", "video")
QUERY_GROUPS = ("image", "pdf", "video", "image,pdf")
DEDUPE_COSINE = 0.92
RRF_K = 60
MASKED_SCORE = -9

model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
tokenizer = open_clip.get_tokenizer("ViT-B-32")

queries = [json.loads(line) for line in open(DATA_DIR + "queries.jsonl")]
with torch.no_grad():
    query_vectors = model.encode_text(tokenizer([query["query"] for query in queries]))
query_vectors = torch.nn.functional.normalize(query_vectors, dim=-1).numpy()

table = lancedb.connect(DATA_DIR + "lance").open_table("items_openclip_b32_laion2b")
items = table.to_pandas()
item_vectors = np.stack(items.vector)
item_modality = items.modality.values
item_uri = items.source_uri.values
item_offset_ms = items.offset_ms.values

# numpy scores must agree with LanceDB exact search
for i in range(5):
    numpy_best = item_uri[(query_vectors[i] @ item_vectors.T).argmax()]
    lance_best = table.search(query_vectors[i]).metric("cosine").limit(1).to_list()[0]["source_uri"]
    assert numpy_best == lance_best

scores = query_vectors @ item_vectors.T


def top_documents(item_scores):
    # chunks collapse to their source document, which takes the best chunk's score
    documents = {}
    for j in np.argsort(-item_scores):
        documents.setdefault(item_uri[j], item_modality[j])
        if len(documents) == TOP_K:
            break
    return list(documents.items())


def video_frame_indices(video_uri):
    frames = np.where(item_uri == video_uri)[0]
    return frames[np.argsort(item_offset_ms[frames])]


def reciprocal_rank_fusion(item_scores):
    fused = {}
    for modality in MODALITIES:
        modality_scores = np.where(item_modality == modality, item_scores, MASKED_SCORE)
        for rank, document in enumerate(top_documents(modality_scores)):
            fused[document] = fused.get(document, 0) + 1 / (RRF_K + rank + 1)
    return sorted(fused, key=lambda document: -fused[document])[:TOP_K]


# variant: per-modality mean-centering
modality_mean = {modality: item_vectors[item_modality == modality].mean(0) for modality in MODALITIES}
centered_items = item_vectors - np.stack([modality_mean[modality] for modality in item_modality])
centered_items = centered_items / np.linalg.norm(centered_items, axis=1, keepdims=True)
centered_queries = query_vectors - modality_mean["pdf"]
centered_queries = centered_queries / np.linalg.norm(centered_queries, axis=1, keepdims=True)
centered_scores = centered_queries @ centered_items.T

# variant: per-modality z-score
zscores = scores.copy()
for modality in MODALITIES:
    in_modality = item_modality == modality
    modality_scores = scores[:, in_modality]
    zscores[:, in_modality] = (modality_scores - modality_scores.mean()) / modality_scores.std()

# variant: dedupe, drop video frames too similar to the last kept frame
keep = np.ones(len(item_vectors), bool)
for video_uri in set(item_uri[item_modality == "video"]):
    frames = video_frame_indices(video_uri)
    last_kept = frames[0]
    for frame in frames[1:]:
        is_duplicate = item_vectors[frame] @ item_vectors[last_kept] >= DEDUPE_COSINE
        keep[frame] = not is_duplicate
        if not is_duplicate:
            last_kept = frame
dedupe_scores = np.where(keep, zscores, MASKED_SCORE)

results = {
    "baseline": [top_documents(scores[i]) for i in range(len(queries))],
    "centered": [top_documents(centered_scores[i]) for i in range(len(queries))],
    "z-score": [top_documents(zscores[i]) for i in range(len(queries))],
    "rrf": [reciprocal_rank_fusion(scores[i]) for i in range(len(queries))],
    "z-score+dedupe": [top_documents(dedupe_scores[i]) for i in range(len(queries))],
}

lines = ["| variant | group | n | Recall@10 | NDCG@10 | intrusion |", "|---|---|---|---|---|---|"]
for variant, variant_results in results.items():
    for group in QUERY_GROUPS:
        recalls, ndcgs = [], []
        wrong_modality_slots = 0
        total_slots = 0
        for query, ranked in zip(queries, variant_results):
            if query["gt_modality"] != group:
                continue
            relevant = set(query["relevant_ids"])
            hits = [uri in relevant for uri, _ in ranked]
            recalls.append(sum(hits) / len(relevant))
            dcg = sum(hit / np.log2(position + 2) for position, hit in enumerate(hits))
            ideal_dcg = sum(1 / np.log2(position + 2) for position in range(min(len(relevant), TOP_K)))
            ndcgs.append(dcg / ideal_dcg)
            wrong_modality_slots += sum(modality not in group.split(",") for _, modality in ranked)
            total_slots += TOP_K
        intrusion = "-" if "," in group else f"{wrong_modality_slots / total_slots:.3f}"
        lines.append(f"| {variant} | {group} | {len(recalls)} | {np.mean(recalls):.3f} | {np.mean(ndcgs):.3f} | {intrusion} |")


def moment_tiou(query, query_scores, use_dedupe, window):
    # predicted moment = contiguous seconds within `window` of the best frame score, inside the true video
    frames = video_frame_indices(query["relevant_ids"][0])
    frame_scores = query_scores[frames].copy()
    if use_dedupe:
        for position in range(1, len(frames)):
            if not keep[frames[position]]:
                frame_scores[position] = frame_scores[position - 1]
    best = left = right = frame_scores.argmax()
    while left > 0 and frame_scores[left - 1] >= frame_scores[best] - window:
        left -= 1
    while right < len(frame_scores) - 1 and frame_scores[right + 1] >= frame_scores[best] - window:
        right += 1
    overlap = max(0, min(right + 1, query["end"]) - max(left, query["start"]))
    predicted_length = right + 1 - left
    true_length = query["end"] - query["start"]
    return overlap / (predicted_length + true_length - overlap)


# self-check: perfect scores must give a high tIoU
first_video_query = next(query for query in queries if query["gt_modality"] == "video")
oracle_frames = video_frame_indices(first_video_query["relevant_ids"][0])
oracle_scores = np.zeros(len(item_vectors))
oracle_scores[oracle_frames] = [float(first_video_query["start"] <= second < first_video_query["end"]) for second in range(len(oracle_frames))]
assert moment_tiou(first_video_query, oracle_scores, False, 0.5) > 0.8

video_query_indices = [i for i, query in enumerate(queries) if query["gt_modality"] == "video"]
video_frames = item_modality == "video"
lines += ["", f"video frames kept after dedupe: {keep[video_frames].sum()} of {video_frames.sum()}", ""]
lines += ["| moment window | dedupe | n | mean tIoU | share tIoU>=0.5 |", "|---|---|---|---|---|"]
for window in (0.02, 0.05):
    for use_dedupe in (False, True):
        tious = [moment_tiou(queries[i], scores[i], use_dedupe, window) for i in video_query_indices]
        share_good = np.mean([tiou >= 0.5 for tiou in tious])
        lines.append(f"| within {window} of max | {use_dedupe} | {len(tious)} | {np.mean(tious):.3f} | {share_good:.3f} |")

open(DATA_DIR + "results.md", "w").write("\n".join(lines))
print("\n".join(lines))
