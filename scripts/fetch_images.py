"""Fetch 500 COCO val2014 images + captions. Writes corpus/images/*.jpg and images_meta.jsonl."""
import json, random, zipfile, io, requests, pathlib
from concurrent.futures import ThreadPoolExecutor
R = pathlib.Path("data/eval"); OUT = R/"corpus/images"
z = zipfile.ZipFile(io.BytesIO(requests.get("http://images.cocodataset.org/annotations/annotations_trainval2014.zip", timeout=600).content))
a = json.load(z.open("annotations/captions_val2014.json"))
caps = {}
for c in a["annotations"]: caps.setdefault(c["image_id"], []).append(c["caption"].strip())
ims = {i["id"]: i["file_name"] for i in a["images"]}
random.seed(0); ids = random.sample(sorted(ims), 500)
def get(i):
    p = OUT/ims[i]
    if not p.exists(): p.write_bytes(requests.get(f"http://images.cocodataset.org/val2014/{ims[i]}", timeout=60).content)
with ThreadPoolExecutor(16) as ex: list(ex.map(get, ids))
with open(R/"images_meta.jsonl", "w") as f:
    for i in ids: f.write(json.dumps({"record_id": f"img:{ims[i]}", "file": f"corpus/images/{ims[i]}", "captions": caps[i]})+"\n")
print(len(ids))
