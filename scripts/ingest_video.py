import json
import hashlib
import zipfile
import pathlib
import av
import pandas as pd

DATA_DIR = "data/eval/"
CHARADES_DIR = "data/downloads/charades_small/"
VIDEO_COUNT = 20
FRAME_SIZE = (224, 224)

moments = pd.read_csv(CHARADES_DIR + "charades-sta-test-small.csv")
video_ids = list(dict.fromkeys(moments.video))[:VIDEO_COUNT]
moments = moments[moments.video.isin(video_ids)]
archive = zipfile.ZipFile(CHARADES_DIR + "videos_small.zip")

video_rows = []
for video_id in video_ids:
    video_path = pathlib.Path(DATA_DIR + f"corpus/videos/{video_id}.mp4")
    video_path.parent.mkdir(exist_ok=True)
    video_path.write_bytes(archive.read(f"{video_id}.mp4"))

    frames_dir = pathlib.Path(DATA_DIR + f"corpus/frames/{video_id}")
    frames_dir.mkdir(parents=True, exist_ok=True)

    # keep one frame per second, squashed to a square
    last_second = -1
    for frame in av.open(str(video_path)).decode(video=0):
        second = int(frame.time)
        if second <= last_second:
            continue
        frame.to_image().resize(FRAME_SIZE).save(frames_dir / f"{second:04d}.jpg")
        record_id = hashlib.sha1(f"vid:{video_id}|{second * 1000}".encode()).hexdigest()
        video_rows.append((record_id, f"vid:{video_id}", "video", None, float(second * 1000)))
        last_second = second

records = pd.read_parquet(DATA_DIR + "records.parquet")
records = records[records.modality != "video"]
all_records = pd.concat([records, pd.DataFrame(video_rows, columns=records.columns)])
all_records.to_parquet(DATA_DIR + "records.parquet")

queries = [json.loads(line) for line in open(DATA_DIR + "queries.jsonl")]
queries = [query for query in queries if query["gt_modality"] != "video"]
for moment in moments.itertuples():
    queries.append(dict(
        qid=f"q{len(queries):03d}",
        query=moment.query,
        relevant_ids=[f"vid:{moment.video}"],
        gt_modality="video",
        start=moment.start,
        end=moment.end,
    ))
open(DATA_DIR + "queries.jsonl", "w").write("".join(json.dumps(query) + "\n" for query in queries))

print(len(video_ids), "videos", len(video_rows), "frames", len(moments), "queries")
