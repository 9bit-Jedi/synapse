"""P1e sanity check of the video pipeline: MSR-VTT 1k-A text-to-video retrieval (1,000 clips, 1 caption each).
Same pipeline as Charades: 1 fps frames, short side 256, OpenCLIP laion2b ViT-B/32. Writes data/eval/results_msrvtt.md."""
import json
import pathlib
import time
import av
import numpy as np
import open_clip
import torch
from PIL import Image

CLIP_DIR = "data/downloads/msrvtt_clips/video/"
FRAME_DIR = "data/eval/msrvtt/frames/"
VECTOR_FILE = "data/eval/msrvtt/frame_vectors.npz"
SHORT_SIDE = 256
BATCH_SIZE = 64
WINDOW_SECONDS = 4
CUTOFFS = (1, 5, 10)

pathlib.Path(FRAME_DIR).mkdir(parents=True, exist_ok=True)
test_items = json.load(open("data/downloads/msrvtt/msrvtt_test_1k.json"))
video_ids = [item["video_id"] for item in test_items]
captions = [item["caption"] for item in test_items]

start_time = time.time()
frame_paths = []
frame_video_index = []
for video_index, item in enumerate(test_items):
    last_second = -1
    for frame in av.open(CLIP_DIR + item["video"]).decode(video=0):
        second = int(frame.time)
        if second <= last_second:
            continue
        image = frame.to_image()
        scale = SHORT_SIDE / min(image.size)
        path = f"{FRAME_DIR}{item['video_id']}_{second:03d}.jpg"
        image.resize((round(image.width * scale), round(image.height * scale))).save(path)
        last_second = second
        frame_paths.append(path)
        frame_video_index.append(video_index)
frame_video_index = np.array(frame_video_index)
print(len(frame_paths), "frames extracted in", round(time.time() - start_time), "s", flush=True)

model, _, image_preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
model.eval()
tokenizer = open_clip.get_tokenizer("ViT-B-32")

frame_vectors = []
for start in range(0, len(frame_paths), BATCH_SIZE):
    images = [image_preprocess(Image.open(path).convert("RGB")) for path in frame_paths[start:start + BATCH_SIZE]]
    with torch.no_grad():
        vectors = model.encode_image(torch.stack(images))
    frame_vectors.append(torch.nn.functional.normalize(vectors, dim=-1).numpy())
    print(start, "/", len(frame_paths), flush=True)
frame_vectors = np.concatenate(frame_vectors)
np.savez(VECTOR_FILE, vectors=frame_vectors, video_index=frame_video_index)

with torch.no_grad():
    caption_vectors = torch.nn.functional.normalize(model.encode_text(tokenizer(captions)), dim=-1).numpy()

frame_scores = caption_vectors @ frame_vectors.T
whole_clip_vectors = np.zeros((len(video_ids), frame_vectors.shape[1]))
window_vectors = []
window_video_index = []
for video_index in range(len(video_ids)):
    clip_frames = frame_vectors[frame_video_index == video_index]
    whole_clip_vectors[video_index] = clip_frames.mean(axis=0)
    for start in range(0, max(len(clip_frames) - WINDOW_SECONDS, 0) + 1, WINDOW_SECONDS // 2):
        window_vectors.append(clip_frames[start:start + WINDOW_SECONDS].mean(axis=0))
        window_video_index.append(video_index)
window_vectors = np.array(window_vectors)
window_video_index = np.array(window_video_index)
whole_clip_vectors /= np.linalg.norm(whole_clip_vectors, axis=1, keepdims=True)
window_vectors /= np.linalg.norm(window_vectors, axis=1, keepdims=True)

window_scores = caption_vectors @ window_vectors.T
video_score_matrices = {
    "whole clip (mean of frame vectors)": caption_vectors @ whole_clip_vectors.T,
    "best frame": np.stack([frame_scores[:, frame_video_index == index].max(axis=1) for index in range(len(video_ids))], axis=1),
    f"best {WINDOW_SECONDS} s window": np.stack([window_scores[:, window_video_index == index].max(axis=1) for index in range(len(video_ids))], axis=1),
}

lines = [
    "# MSR-VTT 1k-A text-to-video sanity check",
    "",
    f"1,000 test clips (friedrichor/MSR-VTT msrvtt_test_1k.json), 1 caption per clip, {len(frame_paths)} frames at 1 fps, short side {SHORT_SIDE}. "
    "Recall@K = share of the 1,000 captions whose own clip is in the top K of 1,000 clips (numerator: captions with rank <= K, denominator: 1,000 captions). "
    "Reference (assumption from published numbers, not measured here): zero-shot CLIP mean-pooled R@1 about 0.31, R@10 about 0.64.",
    "",
    "| video representation | R@1 | R@5 | R@10 | median rank |",
    "|---|---|---|---|---|",
]
for name, scores in video_score_matrices.items():
    true_scores = scores[np.arange(len(video_ids)), np.arange(len(video_ids))]
    ranks = (scores > true_scores[:, None]).sum(axis=1) + 1
    recalls = [(ranks <= cutoff).mean() for cutoff in CUTOFFS]
    lines.append(f"| {name} | " + " | ".join(f"{recall:.3f}" for recall in recalls) + f" | {int(np.median(ranks))} |")
lines += ["", f"run time: {time.time() - start_time:.0f} s"]
open("data/eval/results_msrvtt.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
