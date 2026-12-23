"""P2a calibrated fusion on raw features. Every query is scored against every document of every modality (no per-query z-score).
One logistic regression per modality, fitted on the other query fold, probabilities merged across modalities. Writes data/eval/results_p2.md.
Optional argument `with-bge`: adds a bge cosine feature for pdf documents (needs data/eval/emb_bge complete)."""
import re
import sys
import lancedb
from collections import Counter
from setup_v2 import *

TABLE_NAME = "pdf_all_pages_250w_laion2b"
BM25_CHUNK_LIMIT = 2000
WINDOW_FRAMES = 8
WINDOW_STRIDE = 2
ECE_BINS = 10
RELIABILITY_BINS = 5
CONFIDENCE_LINE = 0.5
MIN_GATE_QUERIES = 100
FIT_SCHEMES = ("strict",)  # one fusion rule: strict labels for every modality, one merged ranking for all groups
DIAGNOSTIC_GROUPS = ("video-strict", "video-class", "image+pdf")
# fixed true-modality-only raw oracle per group (P1: image/video-class/image+pdf from v1 CLIP scores, pdf from the P1b hybrid z-average pdf-only pool)
FIXED_ORACLE_RECALL = {"image": 0.950, "pdf": 0.980, "video-strict": 0.117, "video-class": 0.435, "image+pdf": 0.644}
USE_BGE = len(sys.argv) > 1 and sys.argv[1] == "with-bge"

pdf_columns = np.where(document_modality == "pdf")[0]
pdf_column_of_uri = {uri: position for position, uri in enumerate(document_uris[pdf_columns])}

# ---- pdf features for all queries: CLIP over all pages, BM25 raw, BM25 divided by the sum of the query terms' IDF
table = lancedb.connect(DATA_DIR + "lance").open_table(TABLE_NAME)
chunks = table.to_pandas()
chunks["document_column"] = chunks.source_uri.map(pdf_column_of_uri)
chunks = chunks.sort_values(["document_column", "chunk_index"]).reset_index(drop=True)
document_start = np.searchsorted(chunks.document_column.values, np.arange(len(pdf_columns)))
chunk_vectors = np.stack(chunks.vector.values)
clip_all_pages = np.maximum.reduceat(query_vectors @ chunk_vectors.T, document_start, axis=1)

# IDF from chunk document frequency (assumption: simple lowercase word tokens, not LanceDB's stemmer and stop word list)
word_pattern = re.compile(r"\w+")
chunk_frequency = Counter()
for text in chunks.text:
    chunk_frequency.update(set(word_pattern.findall(text.lower())))
chunk_total = len(chunks)

bm25 = np.zeros((query_count, len(pdf_columns)), dtype=np.float32)
idf_sum = np.zeros(query_count, dtype=np.float32)
for query_number, query in enumerate(queries):
    text = re.sub(r"[^\w\s]", " ", query["query"])
    for term in set(word_pattern.findall(text.lower())):
        document_count_of_term = chunk_frequency.get(term, 0)
        idf_sum[query_number] += np.log(1 + (chunk_total - document_count_of_term + 0.5) / (document_count_of_term + 0.5))
    hits = table.search(text, query_type="fts").limit(BM25_CHUNK_LIMIT).to_pandas()
    for uri, score in zip(hits.source_uri, hits["_score"]):
        column = pdf_column_of_uri[uri]
        bm25[query_number, column] = max(bm25[query_number, column], score)

# ---- video feature: best 8-frame window (mean of frame vectors, re-normalised, stride 2)
video_columns = np.where(document_modality == "video")[0]
clip_window = np.zeros((query_count, len(video_columns)), dtype=np.float32)
for position, column in enumerate(video_columns):
    frames = item_vectors[first_unit[column]:document_end[column]]
    windows = np.array([frames[start:start + WINDOW_FRAMES].mean(axis=0) for start in range(0, max(len(frames) - WINDOW_FRAMES, 0) + 1, WINDOW_STRIDE)])
    windows /= np.linalg.norm(windows, axis=1, keepdims=True)
    clip_window[:, position] = (query_vectors @ windows.T).max(axis=1)

features = {name: np.zeros((query_count, document_count), dtype=np.float32) for name in ("clip", "clip_window", "clip_pdf_all", "bm25", "bm25_per_idf")}
features["clip"] = best_unit_scores
features["clip_window"][:, video_columns] = clip_window
features["clip_pdf_all"][:, pdf_columns] = clip_all_pages
features["bm25"][:, pdf_columns] = bm25
features["bm25_per_idf"][:, pdf_columns] = bm25 / idf_sum[:, None]
# query-level context: the query's best raw CLIP score inside each modality (same value for every document of the query)
for modality in MODALITIES:
    modality_best = (clip_all_pages.max(axis=1) if modality == "pdf" else best_unit_scores[:, document_modality == modality].max(axis=1))
    features["query_best_" + modality] = np.repeat(modality_best[:, None], document_count, axis=1).astype(np.float32)
if USE_BGE:
    features["bge"] = np.load(DATA_DIR + "p2_bge_feature.npy")

FEATURES_CLIP_ONLY = {"image": ["clip"], "video": ["clip", "clip_window"], "pdf": ["clip_pdf_all"]}
FEATURES_FULL = {"image": ["clip"], "video": ["clip", "clip_window"], "pdf": ["clip_pdf_all", "bm25", "bm25_per_idf"] + (["bge"] if USE_BGE else [])}


QUERY_CONTEXT = ["query_best_image", "query_best_pdf", "query_best_video"]
FEATURES_WITH_CONTEXT = {modality: names + QUERY_CONTEXT for modality, names in FEATURES_FULL.items()}


def logistic_by_modality(feature_names_by_modality, scheme):
    probabilities = np.zeros((query_count, document_count), dtype=np.float32)
    for fold in range(FOLD_COUNT):
        fit_rows = query_fold != fold
        target_rows = query_fold == fold
        for modality in MODALITIES:
            columns = document_modality == modality
            fit_block = np.ix_(fit_rows, columns)
            target_block = np.ix_(target_rows, columns)
            names = feature_names_by_modality[modality]
            fit_features = np.stack([features[name][fit_block].ravel() for name in names], axis=1).astype(np.float64)
            target_features = np.stack([features[name][target_block].ravel() for name in names], axis=1).astype(np.float64)
            fit_labels = relevant[scheme][fit_block].ravel().astype(np.float64)
            fitted = fit_logistic(fit_features, fit_labels)
            probabilities[target_block] = logistic_probabilities(target_features, *fitted).reshape(target_rows.sum(), columns.sum())
    return probabilities


standardized_by_fold, _ = standardize_by_fold(best_unit_scores)
def sigmoid(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -30, 30)))


rows = {
    "Platt, CLIP only (P1 reference: v1 3-page pdf)": {scheme: sigmoid(platt_scores_for(standardized_by_fold, scheme, False)) for scheme in FIT_SCHEMES},
    "Platt on raw CLIP cosine (no z-score)": {scheme: sigmoid(platt_scores_for(best_unit_scores, scheme, False)) for scheme in FIT_SCHEMES},
    "logistic, CLIP features only (image: clip; video: frame + 8 s window; pdf: all-pages clip)": {scheme: logistic_by_modality(FEATURES_CLIP_ONLY, scheme) for scheme in FIT_SCHEMES},
    "logistic, full features (pdf adds BM25 raw and BM25 / sum of query-term IDF" + (" and bge)" if USE_BGE else ")"): {scheme: logistic_by_modality(FEATURES_FULL, scheme) for scheme in FIT_SCHEMES},
    "logistic, full features + query-level modality maxima (best raw CLIP score of the query in each modality)": {scheme: logistic_by_modality(FEATURES_WITH_CONTEXT, scheme) for scheme in FIT_SCHEMES},
}

# ---- gap table. Oracle of each row = the same probabilities, but the query may only return documents of its true modality(ies).
gap_group_names = [group[0] for group in GROUPS]
lines = ["## P2a summary: Recall@10 gap to oracle (smaller is better). Cell = gap to the row's own oracle / gap to the fixed raw oracle", "",
         "Own oracle = the same probabilities restricted to the true modality(ies). Fixed oracle = P1 true-modality-only values: " + ", ".join(f"{name} {value:.3f}" for name, value in FIXED_ORACLE_RECALL.items()) + ". One merged ranking per row (video probability fitted with strict labels), every group is scored from it. Gate = worst of both gaps over image and pdf here (image+pdf-v2 is gated in the P3 sections). Diagnostics: video-strict and video-class (videos rarely surface under this rule) and image+pdf (13 queries).", "",
         "| row | " + " | ".join(gap_group_names) + " | worst gated gap (group) |", "|---" * (len(gap_group_names) + 2) + "|"]
group_results = {}
worst_gap = {}
for row_name, matrices in rows.items():
    cells = []
    gated = []
    for group in GROUPS:
        matrix = matrices["strict"]
        recalls, ndcgs, intrusion = evaluate_group(matrix, group)
        oracle_recalls, _, _ = evaluate_group(np.where(allowed_documents, matrix, MASKED_SCORE), group)
        group_results[(row_name, group[0])] = (recalls, ndcgs, intrusion, oracle_recalls)
        own_gap = oracle_recalls.mean() - recalls.mean()
        fixed_gap = FIXED_ORACLE_RECALL[group[0]] - recalls.mean()
        cells.append(f"{own_gap:+.3f} / {fixed_gap:+.3f}")
        if group[0] not in DIAGNOSTIC_GROUPS and len(group_queries[group[0]]) >= MIN_GATE_QUERIES:
            gated.append((max(own_gap, fixed_gap), group[0]))
    worst_gap[row_name] = max(gated)[0]
    lines.append(f"| {row_name} | " + " | ".join(cells) + f" | {max(gated)[0]:+.3f} ({max(gated)[1]}) |")
best_row = min(worst_gap, key=worst_gap.get)
lines += ["", f"Best row: **{best_row}**, worst gated-group gap {worst_gap[best_row]:+.3f} (acceptance <= 0.03, report if <= 0.05). video-class and video-strict are diagnostics (video-strict: about 1 relevant clip among many that match the sentence).", ""]

lines += ["## Per group: Recall@10 [95% CI] / own oracle / intrusion", "", "| row | " + " | ".join(gap_group_names) + " |", "|---" * (len(gap_group_names) + 1) + "|"]
for row_name in rows:
    cells = []
    for group_name in gap_group_names:
        recalls, _, intrusion, oracle_recalls = group_results[(row_name, group_name)]
        cells.append(f"{mean_with_interval(recalls)} / {oracle_recalls.mean():.3f} / {intrusion:.3f}")
    lines.append(f"| {row_name} | " + " | ".join(cells) + " |")

# ---- ECE of the top-10 probabilities (groups image, pdf, video-class, image+pdf; each with its own label scheme)
lines += ["", f"## ECE ({ECE_BINS} bins) of the probabilities of the top-10 results", "",
          "Pooled over the image, pdf and video-strict queries (image+pdf is only 13 queries, video-class repeats the video queries) scored from the one merged ranking, strict labels. Confidence = merged probability of a top-10 result, outcome = relevant (1) or not (0). ECE = sum over bins of (share of results in the bin) x |mean probability - share relevant|.", "",
          "| row | ECE | mean probability | share relevant | top-10 slots per bin (0.0-0.1, 0.1-0.2, ..., 0.9-1.0) |", "|---|---|---|---|---|"]
for row_name, matrices in rows.items():
    confidences = []
    outcomes = []
    for group in GROUPS:
        if group[0] in ("video-class", "image+pdf"):
            continue
        query_numbers = group_queries[group[0]]
        block = matrices["strict"][query_numbers]
        top = np.argsort(-block, axis=1)[:, :TOP_K]
        confidences.append(np.take_along_axis(block, top, axis=1).ravel())
        outcomes.append(np.take_along_axis(relevant["strict"][query_numbers], top, axis=1).ravel())
    confidences = np.concatenate(confidences)
    outcomes = np.concatenate(outcomes).astype(float)
    bin_index = np.minimum((confidences * ECE_BINS).astype(int), ECE_BINS - 1)
    ece = 0.0
    for bin_number in range(ECE_BINS):
        in_bin = bin_index == bin_number
        if in_bin.any():
            ece += in_bin.mean() * abs(confidences[in_bin].mean() - outcomes[in_bin].mean())
    slots_per_bin = np.bincount(bin_index, minlength=ECE_BINS)
    lines.append(f"| {row_name} | {ece:.3f} | {confidences.mean():.3f} | {outcomes.mean():.3f} | {' / '.join(str(count) for count in slots_per_bin)} |")


# ---- fusion parameters (final fit on all 713 queries) and the "no confident match" threshold, for the full-feature rule
if not USE_BGE:
    full_row = [name for name in rows if name.startswith("logistic, full features (")][0]
    parameters = {}
    for modality in MODALITIES:
        columns = document_modality == modality
        names = FEATURES_FULL[modality]
        feature_matrix = np.stack([features[name][:, columns].ravel() for name in names], axis=1).astype(np.float64)
        for scheme in FIT_SCHEMES:
            mean, std, coefficients = fit_logistic(feature_matrix, relevant[scheme][:, columns].ravel().astype(np.float64))
            parameters[modality + "|" + scheme] = dict(features=names, mean=mean.tolist(), std=std.tolist(), coefficients=coefficients.tolist())
    merged = rows[full_row]["strict"]
    merged_relevant = relevant["strict"]
    top_five = -np.sort(-merged, axis=1)[:, :5]
    top_five_hits = np.take_along_axis(merged_relevant, np.argsort(-merged, axis=1)[:, :5], axis=1).any(axis=1)
    confidence_features = np.stack([top_five[:, 0], top_five[:, 0] - top_five[:, 4]], axis=1)
    out_of_fold_confidence = np.zeros(query_count)
    for fold in range(FOLD_COUNT):
        confidence_fit = fit_logistic(confidence_features[query_fold != fold], top_five_hits[query_fold != fold].astype(float))
        out_of_fold_confidence[query_fold == fold] = logistic_probabilities(confidence_features[query_fold == fold], *confidence_fit)

    lines += ["", "## Confidence: probability that the top-5 list contains a relevant result", "",
              "Query-level logistic on (top-1 merged probability, top-1 minus top-5 merged probability), fitted on the other fold; merged probabilities are out of fold (one ranking, strict labels for every modality). Abstain line: confidence < 0.5 -> low confidence. Coverage = queries with confidence >= 0.5 / queries of the fold. Hit rate = queries whose top 5 contain a relevant result / queries in the group.", "",
              "| fold | queries | coverage | top-5 hit rate at or above the line | top-5 hit rate below the line | overall top-5 hit rate | mean confidence |", "|---|---|---|---|---|---|---|"]
    for fold, name in [(0, "0"), (1, "1"), (None, "both")]:
        in_fold = np.ones(query_count, dtype=bool) if fold is None else query_fold == fold
        above = in_fold & (out_of_fold_confidence >= CONFIDENCE_LINE)
        below = in_fold & (out_of_fold_confidence < CONFIDENCE_LINE)
        above_rate = f"{top_five_hits[above].mean():.3f} ({above.sum()})" if above.any() else "n/a (0)"
        below_rate = f"{top_five_hits[below].mean():.3f} ({below.sum()})" if below.any() else "n/a (0)"
        lines.append(f"| {name} | {in_fold.sum()} | {above.sum() / in_fold.sum():.3f} | {above_rate} | {below_rate} | {top_five_hits[in_fold].mean():.3f} | {out_of_fold_confidence[in_fold].mean():.3f} |")
    lines += ["", "Per query group (both folds):", "", "| group | queries | coverage | hit rate at or above the line | hit rate below the line | mean confidence |", "|---|---|---|---|---|---|"]
    for group_name, modality_label in [("image", "image"), ("pdf", "pdf"), ("video-class", "video"), ("image+pdf", "image,pdf")]:
        in_group = np.zeros(query_count, dtype=bool)
        in_group[group_queries[group_name]] = True
        above = in_group & (out_of_fold_confidence >= CONFIDENCE_LINE)
        below = in_group & (out_of_fold_confidence < CONFIDENCE_LINE)
        above_rate = f"{top_five_hits[above].mean():.3f} ({above.sum()})" if above.any() else "n/a (0)"
        below_rate = f"{top_five_hits[below].mean():.3f} ({below.sum()})" if below.any() else "n/a (0)"
        lines.append(f"| {group_name} | {in_group.sum()} | {above.sum() / in_group.sum():.3f} | {above_rate} | {below_rate} | {out_of_fold_confidence[in_group].mean():.3f} |")
    top_ten_slots = np.argsort(-merged, axis=1)[:, :TOP_K]
    video_slots = document_modality[top_ten_slots] == "video"
    lines += ["", "## Video baseline in the one merged ranking (out of fold, strict labels)", "",
              "Share of queries with at least one video in the top 10, and share of all top-10 slots held by video clips. The 300 Charades queries are the baseline for a stronger video model.", "",
              "| query group | queries | at least one video in top 10 | share of top-10 slots that are video | video Recall@10 (strict) |", "|---|---|---|---|---|"]
    for group_name, modality_label in [("video-strict", "300 Charades queries"), ("image", "image queries"), ("pdf", "pdf queries")]:
        query_numbers = group_queries[group_name]
        group_recall = evaluate_group(merged, [group for group in GROUPS if group[0] == group_name][0], query_numbers)[0].mean()
        lines.append(f"| {modality_label} | {len(query_numbers)} | {video_slots[query_numbers].any(axis=1).mean():.3f} | {video_slots[query_numbers].mean():.3f} | {group_recall:.3f} |")
    lines += ["", "### Reliability of the top-5 confidence model (out of fold, 5 equal-width bins of the predicted probability)", "",
              "| predicted bin | queries | mean predicted | actual top-5 hit rate |", "|---|---|---|---|"]
    for bin_number in range(RELIABILITY_BINS):
        low = bin_number / RELIABILITY_BINS
        high = (bin_number + 1) / RELIABILITY_BINS
        in_bin = (out_of_fold_confidence >= low) & ((out_of_fold_confidence < high) | (bin_number == RELIABILITY_BINS - 1))
        if in_bin.any():
            lines.append(f"| {low:.1f}-{high:.1f} | {in_bin.sum()} | {out_of_fold_confidence[in_bin].mean():.3f} | {top_five_hits[in_bin].mean():.3f} |")
        else:
            lines.append(f"| {low:.1f}-{high:.1f} | 0 | n/a | n/a |")
    lines += ["", "Assumption: coverage and hit rates depend on this 713-query mix (200 image, 200 pdf, 300 video, 13 cross); video-class queries without a class label (19) fall back to strict labels here.", ""]

    mean, std, coefficients = fit_logistic(confidence_features, top_five_hits.astype(float))
    parameters["top5_confidence"] = dict(features=["top-1 probability", "top-1 minus top-5 probability"], mean=mean.tolist(), std=std.tolist(), coefficients=coefficients.tolist(), line=CONFIDENCE_LINE)
    json.dump(dict(parameters=parameters, chunk_frequency=chunk_frequency, chunk_total=chunk_total), open(DATA_DIR + "p2_fusion_params.json", "w"))

lines += ["", f"features: pdf BM25 normaliser = sum over the query's unique terms of ln(1 + (N - df + 0.5)/(df + 0.5)), N = {chunk_total} chunks, df from lowercase word tokens (assumption: differs slightly from LanceDB's stemmer and stop words).",
          f"run time of eval_p2.py: {time.time() - start_time:.0f} s"]
previous_report = open(DATA_DIR + "results_p2.md").read()
status_block = previous_report.split("## P2a summary")[0]
cross_modal_section = "<!-- P3a -->" + previous_report.split("<!-- P3a -->")[1] if "<!-- P3a -->" in previous_report else "<!-- P3a -->\n"
open(DATA_DIR + "results_p2.md", "w").write(status_block + "\n".join(lines) + "\n" + cross_modal_section)
print("\n".join(lines))
