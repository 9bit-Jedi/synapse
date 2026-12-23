"""95% bootstrap intervals (1,000 resamples over captions, seed 0) for the MSR-VTT 1k-A numbers, from the saved frame vectors (whole clip = mean of the clip's frame vectors). Writes data/eval/results_msrvtt_intervals.md."""
import json
import numpy as np
import open_clip
import torch

DATA_DIR = "data/eval/"
CUTOFFS = (1, 5, 10)
BOOTSTRAP_RESAMPLES = 1000

test_items = json.load(open("data/downloads/msrvtt/msrvtt_test_1k.json"))
saved = np.load(DATA_DIR + "msrvtt/frame_vectors.npz")
frame_vectors = saved["vectors"]
frame_video_index = saved["video_index"]
model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
tokenizer = open_clip.get_tokenizer("ViT-B-32")
with torch.no_grad():
    caption_vectors = torch.nn.functional.normalize(model.encode_text(tokenizer([item["caption"] for item in test_items])), dim=-1).numpy()

clip_vectors = np.stack([frame_vectors[frame_video_index == index].mean(axis=0) for index in range(len(test_items))])
clip_vectors /= np.linalg.norm(clip_vectors, axis=1, keepdims=True)
scores = caption_vectors @ clip_vectors.T
ranks = (scores > np.diag(scores)[:, None]).sum(axis=1) + 1
resample_rows = np.random.default_rng(0).integers(0, len(ranks), (BOOTSTRAP_RESAMPLES, len(ranks)))

lines = ["# MSR-VTT 1k-A text-to-video, whole clip (mean of frame vectors), 95% bootstrap intervals", "", "| metric | value [95% CI] |", "|---|---|"]
for cutoff in CUTOFFS:
    hits = (ranks <= cutoff).astype(float)
    means = hits[resample_rows].mean(axis=1)
    lines.append(f"| R@{cutoff} | {hits.mean():.3f} [{np.percentile(means, 2.5):.3f}-{np.percentile(means, 97.5):.3f}] |")
medians = np.median(ranks[resample_rows], axis=1)
lines.append(f"| median rank | {np.median(ranks):.0f} [{np.percentile(medians, 2.5):.0f}-{np.percentile(medians, 97.5):.0f}] |")
open(DATA_DIR + "results_msrvtt_intervals.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
