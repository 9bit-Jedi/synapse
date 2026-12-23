"""P3b: four fusion variants on the original 713 queries plus the real cross-modal queries (image+pdf-v2). Appends a section after <!-- P3b --> in data/eval/results_p2.md.
Every query is predicted by a fit on the other fold. Rows 1-3 fit on original queries only; row 4 also puts the other fold's cross-modal queries into the fit."""
import json
import time
import numpy as np
import search
import setup_v2
from setup_v2 import *

CROSS_GROUP = ("image+pdf-v2", "image,pdf", "strict", ("image", "pdf"))
MIN_GATE_QUERIES = 100
COLUMN_NAMES = ("image", "pdf", "image+pdf-v2", "video-class", "video-strict", "image+pdf")
# fixed true-modality-only raw oracle per group (P1/P2 values; image+pdf-v2 from eval_p3a: raw CLIP z-scored per modality, image + pdf only)
FIXED_ORACLE_RECALL = {"image": 0.950, "pdf": 0.980, "video-class": 0.435, "image+pdf-v2": 0.374, "video-strict": 0.117, "image+pdf": 0.644}
MAX_DROP_VS_REFERENCE = 0.02
FEATURES_BY_MODALITY = {"image": ["clip"], "video": ["clip", "clip_window"], "pdf": ["clip_pdf_all", "bm25", "bm25_per_idf"]}
run_start = time.time()

# ---- extended query set: original 713 + cross-modal queries
cross_queries = [json.loads(line) for line in open(DATA_DIR + "queries_cross_v2.jsonl")]
original_count = query_count
total_count = original_count + len(cross_queries)
all_query_texts = [query["query"] for query in queries] + [query["query"] for query in cross_queries]
extended_fold = np.concatenate([query_fold, np.arange(len(cross_queries)) % FOLD_COUNT])
is_cross = np.arange(total_count) >= original_count

GATED_GROUP_NAMES = (("image", "pdf") + (("image+pdf-v2",) if len(cross_queries) >= MIN_GATE_QUERIES else ()))
DIAGNOSTIC_GROUP_NAMES = tuple(name for name in COLUMN_NAMES if name not in GATED_GROUP_NAMES)

# ---- features for every query by the deployed code path (search.document_features), placed in setup_v2's document column order
keep_masks = {}
for modality in MODALITIES:
    expected = document_uris[document_modality == modality]
    actual = {"image": search.images.source_uri.values, "video": search.video_uris, "pdf": search.pdf_uris}[modality]
    keep_masks[modality] = np.isin(actual, expected)  # test documents added by ingest.py are dropped
    assert (expected == actual[keep_masks[modality]]).all(), modality
features = {name: np.zeros((total_count, document_count), dtype=np.float32) for name in ("clip", "clip_window", "clip_pdf_all", "bm25", "bm25_per_idf")}
for number, text in enumerate(all_query_texts):
    document_features, _, _ = search.document_features(text)
    for modality in MODALITIES:
        columns = document_modality == modality
        for name, values in document_features[modality].items():
            features[name][number, columns] = values[keep_masks[modality]]
assert np.allclose(features["clip"][:original_count][:, document_modality == "image"], best_unit_scores[:, document_modality == "image"], atol=1e-4)
print("features done", round(time.time() - run_start), "s", flush=True)

# ---- extended labels, groups, oracle masks (setup_v2 functions read these shared dicts)
for scheme in SCHEMES:
    extended = np.zeros((total_count, document_count), dtype=bool)
    extended[:original_count] = relevant[scheme]
    for number, query in enumerate(cross_queries):
        extended[original_count + number, [document_index[uri] for uri in query["relevant_ids"]]] = True
    relevant[scheme] = extended
group_queries["image+pdf-v2"] = list(range(original_count, total_count))
allowed_extended = np.zeros((total_count, document_count), dtype=bool)
allowed_extended[:original_count] = allowed_documents
allowed_extended[original_count:] = (document_modality == "image") | (document_modality == "pdf")
all_groups = [group for group in GROUPS if group[0] in COLUMN_NAMES] + [CROSS_GROUP]


def fused(video_scheme, cross_in_fit, rescale_video):
    probabilities = np.zeros((total_count, document_count), dtype=np.float32)
    for fold in range(FOLD_COUNT):
        fit_rows = (extended_fold != fold) & (cross_in_fit | ~is_cross)
        target_rows = extended_fold == fold
        for modality in MODALITIES:
            columns = document_modality == modality
            scheme = video_scheme if modality == "video" else "strict"
            fit_block = np.ix_(fit_rows, columns)
            target_block = np.ix_(target_rows, columns)
            names = FEATURES_BY_MODALITY[modality]
            fit_features = np.stack([features[name][fit_block].ravel() for name in names], axis=1).astype(np.float64)
            target_features = np.stack([features[name][target_block].ravel() for name in names], axis=1).astype(np.float64)
            fitted = fit_logistic(fit_features, relevant[scheme][fit_block].ravel().astype(np.float64))
            block_probabilities = logistic_probabilities(target_features, *fitted).reshape(target_rows.sum(), columns.sum())
            if modality == "video" and rescale_video:
                fit_video_queries = [number for number in group_queries["video-class"] if fit_rows[number]]
                video_block = np.ix_(fit_video_queries, columns)
                block_probabilities = block_probabilities * relevant["strict"][video_block].sum(axis=1).mean() / relevant["class"][video_block].sum(axis=1).mean()
            probabilities[target_block] = block_probabilities
    return probabilities


rows = {
    "1. current rule (video: class-label fit; fit on original queries)": fused("class", False, False),
    "2. video probability fitted with strict labels": fused("strict", False, False),
    "3. video class-fit probability x (mean strict / mean class relevant per video query, from the fit fold)": fused("class", False, True),
    "4. current features, cross-modal queries added to the fit (other fold)": fused("class", True, False),
    "5. row 2 (strict video fit) + cross-modal queries added to the fit (other fold)": fused("strict", True, False),
}
REFERENCE_ROW = list(rows)[1]
VARIANT_ROW = list(rows)[4]

results = {}
for row_name, matrix in rows.items():
    for group in all_groups:
        recalls, ndcgs, intrusion = evaluate_group(matrix, group)
        oracle_recalls, _, _ = evaluate_group(np.where(allowed_extended, matrix, MASKED_SCORE), group)
        results[(row_name, group[0])] = (recalls, intrusion, oracle_recalls)

cross_rows = np.arange(original_count, total_count)
image_columns_mask = document_modality == "image"
pdf_columns_mask = document_modality == "pdf"


def relevant_in_top_ten(score_matrix, restrict_to, target):
    scores = np.where(restrict_to, score_matrix[cross_rows], MASKED_SCORE)
    top = np.argsort(-scores, axis=1)[:, :TOP_K]
    return np.take_along_axis(relevant["strict"][cross_rows] & target, top, axis=1).any(axis=1)


everything = np.ones(document_count, dtype=bool)
cross_rates = {}
for row_name, matrix in rows.items():
    cross_rates[row_name] = dict(
        pdf_single=relevant_in_top_ten(matrix, everything, pdf_columns_mask),
        pdf_oracle=relevant_in_top_ten(matrix, pdf_columns_mask, pdf_columns_mask),
        image_single=relevant_in_top_ten(matrix, everything, image_columns_mask),
        image_oracle=relevant_in_top_ten(matrix, image_columns_mask, image_columns_mask),
    )

lines = ["", "## P3b/P3c fusion variants on the gated groups", "",
         "Every query is predicted by a fit on the other fold (original queries by original folds, cross-modal queries by position parity). The numbers differ slightly from the deployed rule, which is fitted on all 713 queries. "
         f"Gated groups: {', '.join(GATED_GROUP_NAMES)}. Diagnostics: {', '.join(DIAGNOSTIC_GROUP_NAMES)}. image+pdf-v2 has {len(cross_queries)} queries (the 80 COCO category names that are also PDF titles; labels = caption match on the category name or its plural), fewer than {MIN_GATE_QUERIES}, so it is a diagnostic, not a gate. Its cell shows two gaps from the single ranking, each against the matching single-modality oracle ranking (same probabilities, only that modality's documents): the relevant PDF is in the top 10, and at least one relevant image is in the top 10. Other cells = gap to the row's own oracle / gap to the fixed raw oracle (" + ", ".join(f"{name} {value:.3f}" for name, value in FIXED_ORACLE_RECALL.items() if name != "image+pdf-v2") + "). "
         "Label caveat for image+pdf-v2: a category name can have another sense in a caption (for example mouse, bear, orange, apple) and images that show the object without the word are unlabelled; not hand-checked.", "",
         "| row | " + " | ".join(COLUMN_NAMES) + " | worst gated gap (group) | Recall@10 drop vs row 2 (positive = worse) | verdict |", "|---" * (len(COLUMN_NAMES) + 4) + "|"]
worst_by_row = {}
verdict_by_row = {}
for row_name in rows:
    cells = []
    gated = []
    for name in COLUMN_NAMES:
        if name == "image+pdf-v2":
            rates = cross_rates[row_name]
            pdf_gap = rates["pdf_oracle"].mean() - rates["pdf_single"].mean()
            image_gap = rates["image_oracle"].mean() - rates["image_single"].mean()
            cells.append(f"pdf {pdf_gap:+.3f} / image {image_gap:+.3f}")
            if name in GATED_GROUP_NAMES:
                gated.append((max(pdf_gap, image_gap), name))
            continue
        recalls, _, oracle_recalls = results[(row_name, name)]
        own_gap = oracle_recalls.mean() - recalls.mean()
        fixed_gap = FIXED_ORACLE_RECALL[name] - recalls.mean()
        cells.append(f"{own_gap:+.3f} / {fixed_gap:+.3f}")
        if name in GATED_GROUP_NAMES:
            gated.append((max(own_gap, fixed_gap), name))
    worst_by_row[row_name] = max(gated)
    drops = {name: results[(REFERENCE_ROW, name)][0].mean() - results[(row_name, name)][0].mean() for name in GATED_GROUP_NAMES}
    verdict_by_row[row_name] = "rejected (a gated group drops > 0.02 vs row 2)" if any(drop > MAX_DROP_VS_REFERENCE for drop in drops.values()) else "ok"
    lines.append(f"| {row_name} | " + " | ".join(cells) + f" | {max(gated)[0]:+.3f} ({max(gated)[1]}) | " + ", ".join(f"{name} {drop:+.3f}" for name, drop in drops.items()) + f" | {verdict_by_row[row_name]} |")
variant_kept = verdict_by_row[VARIANT_ROW] == "ok" and worst_by_row[VARIANT_ROW][0] < worst_by_row[REFERENCE_ROW][0]
kept_row = VARIANT_ROW if variant_kept else REFERENCE_ROW
lines += ["", f"Deployed rule: row 2 (one merged ranking, video probability fitted with strict labels), per the user decision. Variant 5 is kept only if no gated group (the gated groups) drops more than {MAX_DROP_VS_REFERENCE} and the worst gated gap improves: **{'kept' if variant_kept else 'not kept'}** (worst gated gap {worst_by_row[VARIANT_ROW][0]:+.3f} vs {worst_by_row[REFERENCE_ROW][0]:+.3f}). video-class and video-strict are diagnostics: videos rarely surface under this rule. Rows 1, 3 and 4 are the earlier P3b rows, shown for history (row 1 = the class-fit video rule that was deployed before).", "",
          "### Recall@10 [95% CI] / video intrusion (video clips in top-10 slots / all slots) by group", "", "| row | " + " | ".join(COLUMN_NAMES) + " |", "|---" * (len(COLUMN_NAMES) + 1) + "|"]
for row_name in rows:
    cells = []
    for name in COLUMN_NAMES:
        recalls, intrusion, _ = results[(row_name, name)]
        cells.append(f"{mean_with_interval(recalls)} / {intrusion:.3f}")
    lines.append(f"| {row_name} | " + " | ".join(cells) + " |")
lines += ["", f"### image+pdf-v2 diagnostic (n = {len(cross_queries)}): share of queries with the relevant PDF / at least one relevant image in the top 10 (single ranking vs single-modality oracle ranking)", "",
          "| row | PDF in top 10 (ranking / pdf-only oracle) | relevant image in top 10 (ranking / image-only oracle) |", "|---|---|---|"]
for row_name in rows:
    rates = cross_rates[row_name]
    lines.append(f"| {row_name} | {mean_with_interval(rates['pdf_single'].astype(float))} / {rates['pdf_oracle'].mean():.3f} | {mean_with_interval(rates['image_single'].astype(float))} / {rates['image_oracle'].mean():.3f} |")
lines += ["", "Note: intrusion in this table counts slots outside the group's allowed modalities (video-class: non-video; image+pdf-v2: video slots).",
          "", f"run time of eval_p3b.py: {time.time() - run_start:.0f} s (after model and table loading)"]

report = open(DATA_DIR + "results_p2.md").read().split("<!-- P3b -->")[0]
open(DATA_DIR + "results_p2.md", "w").write(report + "<!-- P3b -->" + "\n".join(lines) + "\n")
print("\n".join(lines))
