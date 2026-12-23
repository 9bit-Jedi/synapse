"""Copy data/eval/queries.jsonl to queries_v2.jsonl and give every video query action-class labels.

strict: relevant = the one video the sentence came from (v1 label).
class: relevant = every corpus video that contains the action class. The class is chosen among the classes annotated in the
  sentence's own video: the one whose name is most similar to the sentence (CLIP text cosine). Classes within TIE_MARGIN of the
  best similarity are tie-broken by temporal overlap with the sentence moment. If even the best similarity is below
  MIN_CLASS_SIMILARITY the query is unmapped (class_ids = None) and is left out of video-class.
class_overlap: the earlier label (class with the largest temporal overlap), kept for comparison.
"""
import csv
import json
import random
import torch
import open_clip

DATA_DIR = "data/eval/"
ANNOTATIONS_DIR = "data/downloads/charades_annotations/Charades/"
MIN_CLASS_SIMILARITY = 0.65  # chosen by reading a printout: wrong matches cluster below 0.69, right ones start at 0.61
TIE_MARGIN = 0.02
EXAMPLE_COUNT = 30

class_names = {}
for line in open(ANNOTATIONS_DIR + "Charades_v1_classes.txt"):
    class_code, class_name = line.strip().split(" ", 1)
    class_names[class_code] = class_name

video_ids = set(open(DATA_DIR + "video_ids.txt").read().split())
segments_by_video = {}
for row in csv.DictReader(open(ANNOTATIONS_DIR + "Charades_v1_test.csv")):
    if row["id"] not in video_ids or not row["actions"]:
        continue
    segments = []
    for action in row["actions"].split(";"):
        action_class, start, end = action.split(" ")
        segments.append((action_class, float(start), float(end)))
    segments_by_video[row["id"]] = segments

videos_by_class = {}
for video_id, segments in segments_by_video.items():
    for action_class, _, _ in segments:
        videos_by_class.setdefault(action_class, set()).add(f"vid:{video_id}")

model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
tokenizer = open_clip.get_tokenizer("ViT-B-32")


def encode(texts):
    with torch.no_grad():
        vectors = model.encode_text(tokenizer(texts))
    return torch.nn.functional.normalize(vectors, dim=-1).numpy()


class_codes = sorted(class_names)
class_vectors = encode([class_names[code] for code in class_codes])

queries = [json.loads(line) for line in open(DATA_DIR + "queries.jsonl")]
video_queries = [query for query in queries if query["gt_modality"] == "video"]
sentence_vectors = encode([query["query"] for query in video_queries])

examples = []
for query, sentence_vector in zip(video_queries, sentence_vectors):
    query["strict_ids"] = query["relevant_ids"]
    segments = segments_by_video.get(query["relevant_ids"][0][4:], [])

    overlap_by_class = {}
    for action_class, start, end in segments:
        overlap = min(end, query["end"]) - max(start, query["start"])
        overlap_by_class[action_class] = max(overlap, overlap_by_class.get(action_class, 0.0))
    old_class = max(overlap_by_class, key=overlap_by_class.get) if segments and max(overlap_by_class.values()) > 0 else None
    query["action_class_overlap"] = old_class
    query["class_overlap_ids"] = sorted(videos_by_class[old_class]) if old_class else None

    similarity_by_class = {code: float(sentence_vector @ class_vectors[class_codes.index(code)]) for code in overlap_by_class}
    best_similarity = max(similarity_by_class.values(), default=0.0)
    near_best = [code for code, similarity in similarity_by_class.items() if similarity >= best_similarity - TIE_MARGIN]
    new_class = max(near_best, key=lambda code: overlap_by_class[code]) if near_best else None
    if best_similarity < MIN_CLASS_SIMILARITY:
        new_class = None
    query["action_class"] = new_class
    query["class_ids"] = sorted(videos_by_class[new_class]) if new_class else None
    query["class_similarity"] = round(best_similarity, 3)
    examples.append((query["query"], old_class, new_class, best_similarity))

with open(DATA_DIR + "queries_v2.jsonl", "w") as queries_file:
    for query in queries:
        queries_file.write(json.dumps(query) + "\n")

changed_count = sum(old != new for _, old, new, _ in examples if new is not None)
unmapped_count = sum(new is None for _, _, new, _ in examples)
random.seed(0)
lines = [
    f"video-class labels: {len(examples)} video queries, {changed_count} of the {len(examples) - unmapped_count} mapped ones changed class, {unmapped_count} unmapped (best similarity below {MIN_CLASS_SIMILARITY})",
    "",
    "| sentence | old class (largest overlap) | new class (most similar name) | similarity |",
    "|---|---|---|---|",
]
for sentence, old_class, new_class, similarity in random.sample(examples, EXAMPLE_COUNT):
    new_name = class_names[new_class] if new_class else "UNMAPPED"
    lines.append(f"| {sentence} | {class_names[old_class] if old_class else '-'} | {new_name} | {similarity:.3f} |")
open(DATA_DIR + "label_audit_p1.md", "w").write("\n".join(lines))
print("\n".join(lines))
