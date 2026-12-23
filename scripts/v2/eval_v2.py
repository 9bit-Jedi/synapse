"""v2 eval: document-level scores, held-out calibration (z-score, Platt), oracle row, moment localization. Writes data/eval/results_v2.md."""
from setup_v2 import *

TOP_FRAME_COUNT = 3
WINDOW_FRAMES = 4
WINDOW_STRIDE = 2
MOMENT_THRESHOLDS = (0.0, 0.01, 0.02, 0.03, 0.05, 0.08)
POOLINGS = ("best frame", "top-3 frames", "4 s windows")
ALL_GROUPS = GROUPS + (OLD_LABEL_GROUP,) + CLASS_FIT_GROUPS

# ---- document scores. The best unit per document is the "best frame" / best chunk score.
document_scores = {pooling: best_unit_scores.copy() for pooling in POOLINGS}
window_info = {}
for document in np.where(document_modality == "video")[0]:
    first, end = first_unit[document], document_end[document]
    frame_scores = unit_scores[:, first:end]
    document_scores["top-3 frames"][:, document] = np.sort(frame_scores, axis=1)[:, -TOP_FRAME_COUNT:].mean(axis=1)

    frame_vectors = item_vectors[first:end]
    window_starts = list(range(0, max(1, len(frame_vectors) - WINDOW_FRAMES + 1), WINDOW_STRIDE))
    window_vectors = np.stack([frame_vectors[start:start + WINDOW_FRAMES].mean(axis=0) for start in window_starts])
    window_vectors = window_vectors / np.linalg.norm(window_vectors, axis=1, keepdims=True)
    window_scores = query_vectors @ window_vectors.T
    document_scores["4 s windows"][:, document] = window_scores.max(axis=1)
    window_info[document] = (window_starts, window_scores, len(frame_vectors))

# ---- score matrices for every row of the table: rows[name][scheme] = (query x document)
rows = {}
platt_parameters = {}
rows["v1 z-score (unit statistics, best frame)"] = {scheme: v1_unit_standardized for scheme in SCHEMES}

for pooling in POOLINGS:
    raw = document_scores[pooling]
    standardized, statistics = standardize_by_fold(raw)
    rows[f"oracle, true modality only ({pooling})"] = {
        scheme: np.where(allowed_documents, standardized, MASKED_SCORE) for scheme in SCHEMES
    }
    rows[f"baseline raw cosine ({pooling})"] = {scheme: raw for scheme in SCHEMES}
    rows[f"z-score on documents ({pooling})"] = {scheme: standardized for scheme in SCHEMES}

    platt_by_scheme = {}
    for scheme in SCHEMES:
        platt_scores = standardized.copy()
        for fold in range(FOLD_COUNT):
            for modality in ("image", "pdf", "video"):
                columns = document_modality == modality
                fit_block = np.ix_(query_fold != fold, columns)
                weight, intercept = fit_platt(standardized[fit_block].ravel().astype(np.float64), relevant[scheme][fit_block].ravel().astype(np.float64))
                target = np.ix_(query_fold == fold, columns)
                platt_scores[target] = weight * standardized[target] + intercept
                mean, std = statistics[(fold, modality)]
                platt_parameters[f"{scheme} | {pooling} | fit on fold {1 - fold}, applied to fold {fold} | {modality}"] = dict(
                    score_mean=float(mean), score_std=float(std), weight=float(weight), intercept=float(intercept))
        platt_by_scheme[scheme] = platt_scores
    rows[f"Platt scaling ({pooling})"] = platt_by_scheme
json.dump(platt_parameters, open(DATA_DIR + "platt_params_v2.json", "w"), indent=1)

# ---- metrics
group_results = {}
for group in ALL_GROUPS:
    for row_name, matrices in rows.items():
        group_results[(group[0], row_name)] = evaluate_group(matrices[group[2]], group)

lines = []
for group_name, gt_modality, scheme, allowed_modalities in ALL_GROUPS:
    query_total = len(group_results[(group_name, next(iter(rows)))][0])
    lines += ["", f"### {group_name} (n={query_total}, labels: {scheme})", ""]
    lines += ["| row | Recall@10 [95% CI] | NDCG@10 [95% CI] | intrusion | Recall@10 gap to oracle |", "|---|---|---|---|---|"]
    for row_name in rows:
        recalls, ndcgs, intrusion = group_results[(group_name, row_name)]
        pooling = row_name[row_name.find("(") + 1:-1] if "(" in row_name else ""
        oracle_name = f"oracle, true modality only ({pooling if pooling in POOLINGS else 'best frame'})"
        gap = group_results[(group_name, oracle_name)][0].mean() - recalls.mean()
        intrusion_text = "-" if len(allowed_modalities) > 1 else f"{intrusion:.3f}"
        lines.append(f"| {row_name} | {mean_with_interval(recalls)} | {mean_with_interval(ndcgs)} | {intrusion_text} | {gap:+.3f} |")

# ---- moment localization: the true video is given, windows are scored with the query
video_query_numbers = [number for number, query in enumerate(queries) if query["gt_modality"] == "video"]
tious = {}
for threshold in MOMENT_THRESHOLDS:
    values = []
    for query_number in video_query_numbers:
        query = queries[query_number]
        window_starts, window_scores, frame_count = window_info[document_index[query["strict_ids"][0]]]
        scores = window_scores[query_number]
        best = left = right = scores.argmax()
        while left > 0 and scores[left - 1] >= scores[best] - threshold:
            left -= 1
        while right < len(scores) - 1 and scores[right + 1] >= scores[best] - threshold:
            right += 1
        predicted_start = window_starts[left]
        predicted_end = min(window_starts[right] + WINDOW_FRAMES, frame_count)
        overlap = max(0, min(predicted_end, query["end"]) - max(predicted_start, query["start"]))
        union = (predicted_end - predicted_start) + (query["end"] - query["start"]) - overlap
        values.append(overlap / union)
    tious[threshold] = np.array(values)

whole_video_tious = []
for query_number in video_query_numbers:
    query = queries[query_number]
    frame_count = window_info[document_index[query["strict_ids"][0]]][2]
    whole_video_tious.append((query["end"] - query["start"]) / frame_count)

video_fold = query_fold[video_query_numbers]
chosen_threshold = {}
chosen_tious = np.zeros(len(video_query_numbers))
for fold in range(FOLD_COUNT):
    chosen_threshold[fold] = max(MOMENT_THRESHOLDS, key=lambda threshold: tious[threshold][video_fold != fold].mean())
    chosen_tious[video_fold == fold] = tious[chosen_threshold[fold]][video_fold == fold]

lines += ["", f"### moment localization (n={len(video_query_numbers)}, true video given, 4 s windows, 2 s stride)", ""]
lines += ["| method | R1@0.5 | R1@0.7 | mIoU |", "|---|---|---|---|"]
moment_methods = (
    ("whole video as the moment", np.array(whole_video_tious)),
    ("best window only", tious[0.0]),
    (f"best window + neighbours within threshold (fold 0 uses {chosen_threshold[0]}, fold 1 uses {chosen_threshold[1]}, each chosen on the other fold)", chosen_tious),
)
for method_name, method_tious in moment_methods:
    lines.append(f"| {method_name} | {mean_with_interval((method_tious >= 0.5).astype(float))} | {mean_with_interval((method_tious >= 0.7).astype(float))} | {mean_with_interval(method_tious)} |")

lines += ["", f"run time: {time.time() - start_time:.0f} s (scoring, calibration and metrics, after vectors were embedded)"]
open(DATA_DIR + "results_v2.md", "w").write("\n".join(lines))
print("\n".join(lines))
