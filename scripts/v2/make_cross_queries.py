"""Cross-modal queries from the 80 COCO object categories that are also Wikipedia titles among our 999 PDFs.
Relevant = that PDF + every image with the category name (or its plural, name + s/es) in a caption. Writes data/eval/queries_cross_v2.jsonl (group image+pdf-v2, strict labels).
The first set (139 queries from any title that occurs in captions) is kept in queries_cross_v2_wordmatch139.jsonl."""
import json
import re

DATA_DIR = "data/eval/"
MIN_IMAGES = 1
COCO_CATEGORIES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)
# fixed before looking at any result; template chosen by position in the sorted category list
TEMPLATES = ("{term}", "photos and facts about {term}", "what does {term} look like", "pictures and information about {term}")

pdf_ids_by_title = {}
for line in open(DATA_DIR + "pdfs_meta.jsonl"):
    meta = json.loads(line)
    pdf_ids_by_title[meta["title"].lower().replace("_", " ")] = meta["record_id"]
image_captions = {}
for line in open(DATA_DIR + "images_meta.jsonl"):
    meta = json.loads(line)
    image_captions[meta["record_id"]] = [caption.lower() for caption in meta["captions"]]
all_captions = {caption for captions in image_captions.values() for caption in captions}

assert len(COCO_CATEGORIES) == 80
categories_with_pdf = [category for category in sorted(COCO_CATEGORIES) if category in pdf_ids_by_title]
print(len(categories_with_pdf), "of 80 COCO categories are also PDF titles")

queries = []
for category in categories_with_pdf:
    pattern = re.compile(r"\b" + re.escape(category) + r"(s|es)?\b")
    image_ids = [image_id for image_id, captions in image_captions.items() if any(pattern.search(caption) for caption in captions)]
    if len(image_ids) >= MIN_IMAGES:
        queries.append((category, pdf_ids_by_title[category], image_ids))
with open(DATA_DIR + "queries_cross_v2.jsonl", "w") as output:
    for position, (category, pdf_id, image_ids) in enumerate(queries):
        query_text = TEMPLATES[position % len(TEMPLATES)].format(term=category)
        assert query_text not in all_captions
        output.write(json.dumps(dict(query=query_text, term=category, gt_modality="image,pdf", relevant_ids=[pdf_id] + image_ids, image_count=len(image_ids))) + "\n")
print(len(queries), "queries written;", "images per query:", sorted(len(image_ids) for _, _, image_ids in queries))
