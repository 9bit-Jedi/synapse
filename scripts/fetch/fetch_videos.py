"""Fetch 1,000 Charades-STA test videos (research use only, local only) from the public Charades zip.
Reads only the needed files with HTTP range requests, so the 16 GB zip is not downloaded whole."""
import io
import random
import zipfile
import pathlib
import threading
import requests
from concurrent.futures import ThreadPoolExecutor

DATA_DIR = "data/eval/"
ZIP_URL = "https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades_v1_480.zip"
ANNOTATIONS = "data/downloads/charades_full/Charades_sta_test.txt"
VIDEO_COUNT = 1000
BLOCK_BYTES = 1 << 20
WORKER_COUNT = 8
HEADERS = {"User-Agent": "eval-corpus-builder/0.1"}


class RangeFile(io.RawIOBase):
    """Read-only file view of a remote URL, fetched one block at a time."""

    def __init__(self, url):
        self.url = url
        self.position = 0
        self.size = int(requests.head(url, headers=HEADERS).headers["Content-Length"])
        self.block_start = -1
        self.block = b""

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        base = {0: 0, 1: self.position, 2: self.size}[whence]
        self.position = base + offset
        return self.position

    def read(self, length=-1):
        if length < 0:
            length = self.size - self.position
        end = min(self.position + length, self.size)
        chunks = []
        while self.position < end:
            block_start = self.position // BLOCK_BYTES * BLOCK_BYTES
            if block_start != self.block_start:
                block_end = min(block_start + BLOCK_BYTES, self.size) - 1
                response = requests.get(self.url, headers={**HEADERS, "Range": f"bytes={block_start}-{block_end}"})
                response.raise_for_status()
                self.block = response.content
                self.block_start = block_start
            offset = self.position - self.block_start
            piece = self.block[offset:offset + end - self.position]
            chunks.append(piece)
            self.position += len(piece)
        return b"".join(chunks)


test_video_ids = sorted({line.split(" ")[0] for line in open(ANNOTATIONS)})
random.seed(0)
video_ids = sorted(random.sample(test_video_ids, VIDEO_COUNT))
open(DATA_DIR + "video_ids.txt", "w").write("\n".join(video_ids))

videos_dir = pathlib.Path(DATA_DIR + "corpus/videos")
videos_dir.mkdir(parents=True, exist_ok=True)
worker_state = threading.local()


def fetch_video(video_id):
    video_path = videos_dir / f"{video_id}.mp4"
    if video_path.exists():
        return
    if not hasattr(worker_state, "archive"):
        worker_state.archive = zipfile.ZipFile(RangeFile(ZIP_URL))
    video_bytes = worker_state.archive.read(f"Charades_v1_480/{video_id}.mp4")
    video_path.write_bytes(video_bytes)


with ThreadPoolExecutor(WORKER_COUNT) as pool:
    list(pool.map(fetch_video, video_ids))
print(len(video_ids), "videos")
