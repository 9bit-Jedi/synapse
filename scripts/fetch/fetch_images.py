"""Fetch 1,000 COCO val2014 images and their captions. Writes corpus/images/*.jpg and images_meta.jsonl."""
import io
import json
import random
import zipfile
import pathlib
import requests
from concurrent.futures import ThreadPoolExecutor

DATA_DIR = "data/eval/"
IMAGE_COUNT = 1000
DOWNLOAD_THREADS = 8
ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2014.zip"
IMAGE_URL = "http://images.cocodataset.org/val2014/"

images_dir = pathlib.Path(DATA_DIR + "corpus/images")
images_dir.mkdir(parents=True, exist_ok=True)

archive = zipfile.ZipFile(io.BytesIO(requests.get(ANNOTATIONS_URL, timeout=600).content))
annotations = json.load(archive.open("annotations/captions_val2014.json"))

captions = {}
for annotation in annotations["annotations"]:
    captions.setdefault(annotation["image_id"], []).append(annotation["caption"].strip())
file_names = {image["id"]: image["file_name"] for image in annotations["images"]}

random.seed(0)
image_ids = random.sample(sorted(file_names), IMAGE_COUNT)


def download(image_id):
    image_path = images_dir / file_names[image_id]
    if not image_path.exists():
        image_path.write_bytes(requests.get(IMAGE_URL + file_names[image_id], timeout=60).content)


with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
    list(pool.map(download, image_ids))

with open(DATA_DIR + "images_meta.jsonl", "w") as meta_file:
    for image_id in image_ids:
        file_name = file_names[image_id]
        row = {"record_id": f"img:{file_name}", "file": f"corpus/images/{file_name}", "captions": captions[image_id]}
        meta_file.write(json.dumps(row) + "\n")
print(len(image_ids), "images")
