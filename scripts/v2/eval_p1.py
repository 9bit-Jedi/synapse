"""P1a query-adaptive scoring and P1c multi-scale moment localization. Writes data/eval/results_p1.md (eval_p1b.py adds the PDF section)."""
from setup_v2 import *

TOP_DOCUMENT_COUNT = 100
OFFSET_GRID = np.arange(-3.0, 3.01, 0.25)
MOMENT_SCALES = (2, 4, 8)
MOMENT_STRIDE = 2
MOMENT_DELTAS = (0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12)
ALL_GROUPS = GROUPS + (OLD_LABEL_GROUP,)

# ---- P1a score matrices. rows[name][scheme] = (query x document)
standardized_by_fold, _ = standardize_by_fold(best_unit_scores)
rows = {
    "oracle, true modality only": {scheme: np.where(allowed_documents, standardized_by_fold, MASKED_SCORE) for scheme in SCHEMES},
    "baseline raw cosine": {scheme: best_unit_scores for scheme in SCHEMES},
    "v1 z-score (unit statistics)": {scheme: v1_unit_standardized for scheme in SCHEMES},
}

PLATT_VARIANTS = (
    ("Platt scaling (fitted on other fold)", standardized_by_fold, False),
    ("variant 4: Platt, balanced groups", standardized_by_fold, True),
    ("variant 5: Platt on v1 unit z, balanced groups", v1_unit_standardized, True),
)
for row_name, base_scores, balanced in PLATT_VARIANTS:
    rows[row_name] = {scheme: platt_scores_for(base_scores, scheme, balanced) for scheme in SCHEMES}

per_query = per_query_z(best_unit_scores)
per_query_top = per_query_z(best_unit_scores, TOP_DOCUMENT_COUNT)
per_query_offset, offsets_by_fold = add_fitted_offsets(per_query, OFFSET_GRID)
NEW_VARIANTS = ("variant 1: per-query z", f"variant 2: per-query z, top {TOP_DOCUMENT_COUNT} documents", "variant 3: per-query z + fitted offsets")
rows[NEW_VARIANTS[0]] = {scheme: per_query for scheme in SCHEMES}
rows[NEW_VARIANTS[1]] = {scheme: per_query_top for scheme in SCHEMES}
rows[NEW_VARIANTS[2]] = {scheme: per_query_offset for scheme in SCHEMES}

group_results = {}
for group in ALL_GROUPS:
    for row_name, matrices in rows.items():
        group_results[(group[0], row_name)] = evaluate_group(matrices[group[2]], group)

oracle_name = "oracle, true modality only"
lines = ["# P1 results", "", open(DATA_DIR + "label_audit_p1.md").read(), ""]
lines += ["Frame count note: the embedding log of the 256-px frames said 29,632 because 200 frames had already been embedded by the 200-frame timing run; all 29,832 frames on disk are embedded and used (checked: 0 video rows without a vector).", ""]

lines += ["## P1a summary: Recall@10 gap to oracle (oracle minus row; smaller is better)", ""]
gap_columns = [group[0] for group in GROUPS]
lines += ["| row | " + " | ".join(gap_columns) + " | worst group | video-class (old labels) |", "|---" * (len(gap_columns) + 3) + "|"]
worst_gap = {}
for row_name in rows:
    if row_name == oracle_name:
        continue
    gaps = [group_results[(name, oracle_name)][0].mean() - group_results[(name, row_name)][0].mean() for name in gap_columns]
    worst_gap[row_name] = max(gaps)
    old_label_gap = group_results[(OLD_LABEL_GROUP[0], oracle_name)][0].mean() - group_results[(OLD_LABEL_GROUP[0], row_name)][0].mean()
    lines.append(f"| {row_name} | " + " | ".join(f"{gap:+.3f}" for gap in gaps) + f" | {max(gaps):+.3f} | {old_label_gap:+.3f} |")
chosen_variant = min(worst_gap, key=worst_gap.get)
lines += ["", f"Chosen rule (smallest worst-group gap among ALL rows): **{chosen_variant}** ({worst_gap[chosen_variant]:+.3f}). Variant 3 offsets (image, video; pdf = 0) by fold: " + ", ".join(f"fold {fold}: {offsets}" for fold, offsets in offsets_by_fold.items()), ""]
json.dump(dict(variant=chosen_variant, worst_group_gap=float(worst_gap[chosen_variant]), top_documents=TOP_DOCUMENT_COUNT), open(DATA_DIR + "p1_chosen_rule.json", "w"))

lines += ["## P1a per group", ""]
for group in ALL_GROUPS:
    group_name, _, scheme, allowed_modalities = group
    lines += [f"### {group_name} (n={len(group_queries[group_name])}, labels: {scheme})", "", "| row | Recall@10 [95% CI] | NDCG@10 [95% CI] | intrusion | gap to oracle |", "|---|---|---|---|---|"]
    for row_name in rows:
        recalls, ndcgs, intrusion = group_results[(group_name, row_name)]
        gap = group_results[(group_name, oracle_name)][0].mean() - recalls.mean()
        intrusion_text = "-" if len(allowed_modalities) > 1 else f"{intrusion:.3f}"
        lines.append(f"| {row_name} | {mean_with_interval(recalls)} | {mean_with_interval(ndcgs)} | {intrusion_text} | {gap:+.3f} |")
    lines.append("")

# ---- P1c moment localization (true video given): windows of 2, 4 and 8 s, mean-pooled frames
video_query_numbers = [number for number, query in enumerate(queries) if query["gt_modality"] == "video"]
windows_by_query = {}
for query_number in video_query_numbers:
    document = document_index[queries[query_number]["strict_ids"][0]]
    frame_vectors = item_vectors[first_unit[document]:document_end[document]]
    windows = []
    for scale in MOMENT_SCALES:
        for start in range(0, max(1, len(frame_vectors) - scale + 1), MOMENT_STRIDE):
            end = min(start + scale, len(frame_vectors))
            window_vector = frame_vectors[start:end].mean(axis=0)
            window_vector = window_vector / np.linalg.norm(window_vector)
            windows.append((scale, start, end, float(query_vectors[query_number] @ window_vector)))
    windows_by_query[query_number] = windows


def predict_segment(windows, delta):
    """Top window, grown by merging touching or overlapping windows whose score is within delta of the maximum."""
    _, start, end, best_score = max(windows, key=lambda window: window[3])
    close_windows = [(window[1], window[2]) for window in windows if window[3] >= best_score - delta]
    changed = True
    while changed:
        changed = False
        for window_start, window_end in close_windows:
            touches = window_start <= end and window_end >= start
            if touches and (window_start < start or window_end > end):
                start = min(start, window_start)
                end = max(end, window_end)
                changed = True
    return start, end


def segment_tiou(start, end, query):
    overlap = max(0, min(end, query["end"]) - max(start, query["start"]))
    union = (end - start) + (query["end"] - query["start"]) - overlap
    return overlap / union


video_fold = query_fold[video_query_numbers]
lines += ["## P1c moment localization", "", f"n={len(video_query_numbers)}, true video given, window scale in s, stride {MOMENT_STRIDE} s. Delta is chosen by mean tIoU on the other fold. Merged = windows of all three scales in one pool.", ""]
lines += ["| method | delta (fold 0 / fold 1) | R1@0.5 | R1@0.7 | mIoU |", "|---|---|---|---|---|"]
whole_video_tious = np.array([segment_tiou(0, max(window[2] for window in windows_by_query[number]), queries[number]) for number in video_query_numbers])
lines.append(f"| whole video | - | {mean_with_interval((whole_video_tious >= 0.5).astype(float))} | {mean_with_interval((whole_video_tious >= 0.7).astype(float))} | {mean_with_interval(whole_video_tious)} |")
for method_name, scales in (("2 s windows", (2,)), ("4 s windows", (4,)), ("8 s windows", (8,)), ("merged 2+4+8 s", MOMENT_SCALES)):
    tious_by_delta = {}
    for delta in MOMENT_DELTAS:
        tious_by_delta[delta] = np.array([
            segment_tiou(*predict_segment([window for window in windows_by_query[number] if window[0] in scales], delta), queries[number])
            for number in video_query_numbers
        ])
    chosen_delta = {}
    chosen_tious = np.zeros(len(video_query_numbers))
    for fold in range(FOLD_COUNT):
        chosen_delta[fold] = max(MOMENT_DELTAS, key=lambda delta: tious_by_delta[delta][video_fold != fold].mean())
        chosen_tious[video_fold == fold] = tious_by_delta[chosen_delta[fold]][video_fold == fold]
    method_rows = [(method_name, f"{chosen_delta[0]} / {chosen_delta[1]}", chosen_tious), (f"{method_name}, best window only", "0", tious_by_delta[0.0])]
    for name, delta_text, tious in method_rows:
        lines.append(f"| {name} | {delta_text} | {mean_with_interval((tious >= 0.5).astype(float))} | {mean_with_interval((tious >= 0.7).astype(float))} | {mean_with_interval(tious)} |")

lines += ["", f"run time of this script: {time.time() - start_time:.0f} s (vectors already embedded)", "", "<!-- P1b -->"]
open(DATA_DIR + "results_p1.md", "w").write("\n".join(lines))
print("\n".join(lines))
