import pathlib
import av
from concurrent.futures import ThreadPoolExecutor

DATA_DIR = "data/eval/"
SHORT_SIDE = 256
WORKER_COUNT = 6

video_ids = open(DATA_DIR + "video_ids.txt").read().split()


def extract_frames(video_id):
    frames_dir = pathlib.Path(DATA_DIR + f"corpus/frames_256/{video_id}")
    frames_dir.mkdir(parents=True, exist_ok=True)

    # one frame per second, short side 256, aspect ratio kept
    last_second = -1
    frame_count = 0
    for frame in av.open(DATA_DIR + f"corpus/videos/{video_id}.mp4").decode(video=0):
        second = int(frame.time)
        if second <= last_second:
            continue
        image = frame.to_image()
        scale = SHORT_SIDE / min(image.size)
        resized = image.resize((round(image.width * scale), round(image.height * scale)))
        resized.save(frames_dir / f"{second:04d}.jpg")
        last_second = second
        frame_count += 1
    return frame_count


with ThreadPoolExecutor(WORKER_COUNT) as pool:
    frame_counts = list(pool.map(extract_frames, video_ids))
print(len(video_ids), "videos", sum(frame_counts), "frames")
