import hashlib
import pathlib
import av
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

DATA_DIR = "data/eval/"
FRAME_SIZE = (224, 224)
WORKER_COUNT = 6

video_ids = open(DATA_DIR + "video_ids.txt").read().split()


def extract_frames(video_id):
    video_path = DATA_DIR + f"corpus/videos/{video_id}.mp4"
    frames_dir = pathlib.Path(DATA_DIR + f"corpus/frames/{video_id}")
    frames_dir.mkdir(parents=True, exist_ok=True)

    # keep one frame per second, squashed to a square
    rows = []
    last_second = -1
    for frame in av.open(video_path).decode(video=0):
        second = int(frame.time)
        if second <= last_second:
            continue
        frame.to_image().resize(FRAME_SIZE).save(frames_dir / f"{second:04d}.jpg")
        record_id = hashlib.sha1(f"vid:{video_id}|{second * 1000}".encode()).hexdigest()
        rows.append((record_id, f"vid:{video_id}", "video", None, float(second * 1000)))
        last_second = second
    return rows


with ThreadPoolExecutor(WORKER_COUNT) as pool:
    video_rows = [row for rows in pool.map(extract_frames, video_ids) for row in rows]

records = pd.read_parquet(DATA_DIR + "records.parquet")
records = records[records.modality != "video"]
all_records = pd.concat([records, pd.DataFrame(video_rows, columns=records.columns)])
all_records.to_parquet(DATA_DIR + "records.parquet")

print(len(video_ids), "videos", len(video_rows), "frames")
