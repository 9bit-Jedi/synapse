"""Build data/eval/queries.jsonl: image, pdf, cross-modal (image,pdf) and video queries with labelled relevant items."""
import json
import random
import re
import pypdfium2 as pdfium

DATA_DIR = "data/eval/"
ANNOTATIONS = "data/downloads/charades_full/Charades_sta_test.txt"
IMAGE_QUERY_COUNT = 200
PDF_QUERY_COUNT = 200
VIDEO_QUERY_COUNT = 300
PAGES_EMBEDDED = 3
MIN_QUERY_WORDS = 10
MAX_QUERY_WORDS = 30
# (article title, caption keyword regex, query text)
CROSS_MODAL_TOPICS = [
    ("Pizza", "pizza", "a pizza"), ("Bicycle", "bicycle|bike", "riding a bicycle"),
    ("Railway", "train", "a train on railway tracks"), ("Airplane", "airplane|plane|jet", "an airplane"),
    ("Football", "soccer|football", "playing football"), ("Coffee", "coffee", "a cup of coffee"),
    ("Tea", r"\btea\b", "a cup of tea"), ("Photography", "camera", "taking photographs with a camera"),
    ("Tomato", "tomato", "tomatoes"), ("Chocolate", "chocolate", "chocolate"),
    ("Ocean", "ocean", "the ocean"), ("River", "river", "a river"), ("Guitar", "guitar", "playing a guitar"),
]

random.seed(0)
queries = []

# image: the first COCO caption of a random image
images = [json.loads(line) for line in open(DATA_DIR + "images_meta.jsonl")]
for image in random.sample(images, IMAGE_QUERY_COUNT):
    queries.append(dict(query=image["captions"][0], relevant_ids=[image["record_id"]], gt_modality="image"))

# pdf: a sentence from a page that is NOT embedded (page 4 onward), so no chunk contains it word for word.
# It must share a word with the article title, otherwise most sentences would not identify the article.
pdfs = [json.loads(line) for line in open(DATA_DIR + "pdfs_meta.jsonl")]
long_pdfs = [pdf for pdf in pdfs if pdf["pages"] > PAGES_EMBEDDED]
pdf_queries = []
for pdf in random.sample(long_pdfs, len(long_pdfs)):
    if len(pdf_queries) == PDF_QUERY_COUNT:
        break
    document = pdfium.PdfDocument(DATA_DIR + pdf["file"])
    page_text = document[PAGES_EMBEDDED].get_textpage().get_text_range().replace("\r\n", " ").replace("\n", " ")
    title_words = {word for word in re.findall(r"[a-z]{4,}", pdf["title"].lower())}
    candidates = []
    for sentence in re.split(r"(?<=\.)\s+", page_text):
        sentence = sentence.strip()
        has_title_word = title_words & set(re.findall(r"[a-z]+", sentence.lower()))
        is_clean = not re.search(r"[\[\]{}|^]|\d{4}", sentence)
        if MIN_QUERY_WORDS <= len(sentence.split()) <= MAX_QUERY_WORDS and is_clean and has_title_word:
            candidates.append(sentence)
    if candidates:
        pdf_queries.append(dict(query=random.choice(candidates), relevant_ids=[pdf["record_id"]], gt_modality="pdf"))
queries += pdf_queries

# cross-modal: the article plus every image whose captions mention the topic (keyword match, so labels are approximate)
for title, keyword, query_text in CROSS_MODAL_TOPICS:
    pattern = keyword if keyword.startswith("\\") else r"\b(" + keyword + r")s?\b"
    matching_images = [image["record_id"] for image in images if re.search(pattern, " ".join(image["captions"]).lower())]
    queries.append(dict(query=query_text, relevant_ids=[f"pdf:{title}"] + matching_images, gt_modality="image,pdf"))

# video: one random Charades-STA sentence for each of a random set of videos, with its true start and end second
video_ids = open(DATA_DIR + "video_ids.txt").read().split()
sentences_by_video = {}
for line in open(ANNOTATIONS):
    header, sentence = line.strip().split("##")
    video_id, start, end = header.split(" ")
    if video_id in video_ids:
        sentences_by_video.setdefault(video_id, []).append((sentence, float(start), float(end)))
for video_id in random.sample(sorted(sentences_by_video), VIDEO_QUERY_COUNT):
    sentence, start, end = random.choice(sentences_by_video[video_id])
    queries.append(dict(query=sentence, relevant_ids=[f"vid:{video_id}"], gt_modality="video", start=start, end=end))

with open(DATA_DIR + "queries.jsonl", "w") as queries_file:
    for index, query in enumerate(queries):
        queries_file.write(json.dumps(dict(qid=f"q{index:03d}", **query)) + "\n")
print(len(queries), "queries:", len(pdf_queries), "pdf")
