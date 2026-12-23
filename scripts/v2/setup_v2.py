"""Shared setup for the v2 evals (imported with `from setup_v2 import *`): vectors, documents, labels, group metrics, calibration helpers."""
import glob
import json
import time
import numpy as np
import pandas as pd
import torch
import open_clip

DATA_DIR = "data/eval/"
TOP_K = 10
FOLD_COUNT = 2
BOOTSTRAP_RESAMPLES = 1000
MASKED_SCORE = -1e9
NEWTON_STEPS = 30
RIDGE = 1e-3
MAX_STEP_HALVINGS = 10
MODALITIES = ("image", "pdf", "video")
SCHEMES = ("strict", "class", "class-overlap")
# (group name, query gt_modality, label scheme, modalities allowed in the top 10)
GROUPS = (
    ("image", "image", "strict", ("image",)),
    ("pdf", "pdf", "strict", ("pdf",)),
    ("video-strict", "video", "strict", ("video",)),
    ("video-class", "video", "class", ("video",)),
    ("image+pdf", "image,pdf", "strict", ("image", "pdf")),
)
OLD_LABEL_GROUP = ("video-class (old overlap labels)", "video", "class-overlap", ("video",))
# same image and pdf queries, scored by a rule fitted on class labels: shows what the video-class fit costs the other modalities
CLASS_FIT_GROUPS = (
    ("image (Platt fitted on class labels)", "image", "class", ("image",)),
    ("pdf (Platt fitted on class labels)", "pdf", "class", ("pdf",)),
)

start_time = time.time()
queries = [json.loads(line) for line in open(DATA_DIR + "queries_v2.jsonl")]
query_count = len(queries)
query_fold = np.arange(query_count) % FOLD_COUNT

# ---- vectors: image and pdf from the v1 cache, video frames from the 256-px cache
records = pd.read_parquet(DATA_DIR + "records.parquet")
records = records.sort_values(["modality", "source_uri", "offset_ms"]).reset_index(drop=True)
item_vectors = np.zeros((len(records), 512), dtype=np.float32)
for cache_dir, cached_modalities in (("emb/", ["image", "pdf"]), ("emb_v2/", ["video"])):
    cached_ids = []
    cached_vectors = []
    for path in glob.glob(DATA_DIR + cache_dir + "*.npz"):
        cache = np.load(path)
        cached_ids += list(cache["ids"])
        cached_vectors.append(cache["v"])
    cached_vectors = np.concatenate(cached_vectors)
    rows = np.where(records.modality.isin(cached_modalities))[0]
    positions = pd.Index(cached_ids).get_indexer(records.record_id.values[rows])
    assert (positions >= 0).all(), "missing vectors in " + cache_dir
    item_vectors[rows] = cached_vectors[positions]

unit_modality = np.array(records.modality.tolist())
document_uris, first_unit = np.unique(records.source_uri.values, return_index=True)
document_end = np.append(first_unit[1:], len(records))
document_modality = unit_modality[first_unit]
document_index = {uri: index for index, uri in enumerate(document_uris)}
document_count = len(document_uris)

model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
tokenizer = open_clip.get_tokenizer("ViT-B-32")
with torch.no_grad():
    query_vectors = model.encode_text(tokenizer([query["query"] for query in queries]))
query_vectors = torch.nn.functional.normalize(query_vectors, dim=-1).numpy()
unit_scores = query_vectors @ item_vectors.T
best_unit_scores = np.maximum.reduceat(unit_scores, first_unit, axis=1)

# ---- labels: relevant[scheme][query, document]. A video query without a class label falls back to its strict label (it is left out of video-class).
relevant = {scheme: np.zeros((query_count, document_count), dtype=bool) for scheme in SCHEMES}
for query_number, query in enumerate(queries):
    for scheme in SCHEMES:
        ids = query["relevant_ids"]
        if query["gt_modality"] == "video" and scheme == "class":
            ids = query["class_ids"] or query["strict_ids"]
        if query["gt_modality"] == "video" and scheme == "class-overlap":
            ids = query["class_overlap_ids"] or query["strict_ids"]
        relevant[scheme][query_number, [document_index[uri] for uri in ids]] = True

group_queries = {}
for group_name, gt_modality, scheme, _ in GROUPS + (OLD_LABEL_GROUP,) + CLASS_FIT_GROUPS:
    group_queries[group_name] = [
        number for number, query in enumerate(queries)
        if query["gt_modality"] == gt_modality and not (gt_modality == "video" and scheme == "class" and query["class_ids"] is None)
    ]

# oracle allowed set: each query may only return documents of its own modality(ies)
allowed_documents = np.zeros((query_count, document_count), dtype=bool)
for query_number, query in enumerate(queries):
    for modality in query["gt_modality"].split(","):
        allowed_documents[query_number] |= document_modality == modality

random_generator = np.random.default_rng(0)
discounts = 1 / np.log2(np.arange(TOP_K) + 2)


def mean_with_interval(values):
    resampled_means = random_generator.choice(values, (BOOTSTRAP_RESAMPLES, len(values))).mean(axis=1)
    low, high = np.percentile(resampled_means, [2.5, 97.5])
    return f"{values.mean():.3f} [{low:.3f}-{high:.3f}]"


def evaluate_group(score_matrix, group, query_numbers=None):
    """Per-query Recall@10 and NDCG@10 of the group's queries, plus intrusion (share of top-10 slots of a wrong modality)."""
    group_name, _, scheme, allowed_modalities = group
    query_numbers = group_queries[group_name] if query_numbers is None else query_numbers
    block = score_matrix[query_numbers]
    candidates = np.argpartition(-block, TOP_K - 1, axis=1)[:, :TOP_K]
    candidate_scores = np.take_along_axis(block, candidates, axis=1)
    top = np.take_along_axis(candidates, np.argsort(-candidate_scores, axis=1), axis=1)
    relevant_block = relevant[scheme][query_numbers]
    hits = np.take_along_axis(relevant_block, top, axis=1)
    relevant_counts = relevant_block.sum(axis=1)
    recalls = hits.sum(axis=1) / np.minimum(relevant_counts, TOP_K)
    ndcgs = (hits * discounts).sum(axis=1) / np.cumsum(discounts)[np.minimum(relevant_counts, TOP_K) - 1]
    intrusion = (~np.isin(document_modality[top], allowed_modalities)).mean()
    return recalls, ndcgs, intrusion


def standardize_by_fold(matrix):
    """Per-modality z-score. Each query uses the mean and std of the other fold's queries."""
    standardized = matrix.copy()
    statistics = {}
    for fold in range(FOLD_COUNT):
        for modality in MODALITIES:
            columns = document_modality == modality
            fit_values = matrix[np.ix_(query_fold != fold, columns)]
            statistics[(fold, modality)] = (fit_values.mean(), fit_values.std())
            target = np.ix_(query_fold == fold, columns)
            standardized[target] = (matrix[target] - fit_values.mean()) / fit_values.std()
    return standardized, statistics


def fit_platt(feature, labels, sample_weights=None):
    """One-feature logistic regression by Newton steps (optionally weighted). Returns weight and intercept."""
    if sample_weights is None:
        sample_weights = np.ones(len(labels))
    weight = 0.0
    positive_share = (sample_weights * labels).sum() / sample_weights.sum()
    intercept = np.log(positive_share / (1 - positive_share))
    for _ in range(NEWTON_STEPS):
        probability = 1 / (1 + np.exp(-(weight * feature + intercept)))
        error = sample_weights * (probability - labels)
        curvature = sample_weights * probability * (1 - probability) + 1e-12
        gradient = np.array([(error * feature).sum(), error.sum()])
        hessian = np.array([
            [(curvature * feature * feature).sum(), (curvature * feature).sum()],
            [(curvature * feature).sum(), curvature.sum()],
        ])
        weight_step, intercept_step = np.linalg.solve(hessian, gradient)
        weight -= weight_step
        intercept -= intercept_step
    return weight, intercept


query_group_key = np.array([query["gt_modality"] for query in queries])


def platt_scores_for(score_matrix, scheme, balanced):
    platt_scores = score_matrix.copy()
    for fold in range(FOLD_COUNT):
        fit_rows = query_fold != fold
        row_weights = np.ones(query_count)
        if balanced:
            for key in np.unique(query_group_key):
                in_group = query_group_key == key
                row_weights[in_group] = 1 / (in_group & fit_rows).sum()
        for modality in MODALITIES:
            columns = document_modality == modality
            fit_block = np.ix_(fit_rows, columns)
            fit_weights = np.broadcast_to(row_weights[fit_rows][:, None], (fit_rows.sum(), columns.sum())).ravel()
            weight, intercept = fit_platt(score_matrix[fit_block].ravel().astype(np.float64), relevant[scheme][fit_block].ravel().astype(np.float64), fit_weights)
            target = np.ix_(query_fold == fold, columns)
            platt_scores[target] = weight * score_matrix[target] + intercept
    return platt_scores


def logistic_loss(design, labels, coefficients):
    logits = np.clip(design @ coefficients, -30, 30)
    return (np.logaddexp(0, logits) - labels * logits).sum() + RIDGE * (coefficients ** 2).sum() / 2


def fit_logistic(fit_features, fit_labels):
    """Logistic regression by Newton steps with step halving and a small ridge. Features are standardized with the fit data. Returns (mean, std, coefficients); the last coefficient is the intercept."""
    mean = fit_features.mean(axis=0)
    std = fit_features.std(axis=0) + 1e-9
    design = np.hstack([(fit_features - mean) / std, np.ones((len(fit_labels), 1))])
    coefficients = np.zeros(design.shape[1])
    coefficients[-1] = np.log(fit_labels.mean() / (1 - fit_labels.mean()))
    for _ in range(NEWTON_STEPS):
        probability = 1 / (1 + np.exp(-np.clip(design @ coefficients, -30, 30)))
        gradient = design.T @ (probability - fit_labels) + RIDGE * coefficients
        hessian = design.T @ (design * (probability * (1 - probability) + 1e-12)[:, None]) + RIDGE * np.eye(design.shape[1])
        step = np.linalg.solve(hessian, gradient)
        current_loss = logistic_loss(design, fit_labels, coefficients)
        for _ in range(MAX_STEP_HALVINGS):
            if logistic_loss(design, fit_labels, coefficients - step) <= current_loss:
                break
            step /= 2
        coefficients -= step
    return mean, std, coefficients


def logistic_probabilities(target_features, mean, std, coefficients):
    logits = ((target_features - mean) / std) @ coefficients[:-1] + coefficients[-1]
    return 1 / (1 + np.exp(-np.clip(logits, -30, 30)))


# v1 method: z-score with mean and std taken over units (chunks, frames), then the best unit per document
v1_unit_standardized = best_unit_scores.copy()
for fold in range(FOLD_COUNT):
    for modality in MODALITIES:
        fit_values = unit_scores[np.ix_(query_fold != fold, unit_modality == modality)]
        target = np.ix_(query_fold == fold, document_modality == modality)
        v1_unit_standardized[target] = (best_unit_scores[target] - fit_values.mean()) / fit_values.std()


def per_query_z(document_scores, top_count=None):
    """Standardize inside each query and modality: z = (score - mean over that modality's documents) / std. top_count: use only the top documents for mean and std."""
    standardized = document_scores.copy()
    for modality in MODALITIES:
        columns = document_modality == modality
        block = document_scores[:, columns]
        statistics_block = block if top_count is None else np.sort(block, axis=1)[:, -top_count:]
        mean = statistics_block.mean(axis=1, keepdims=True)
        std = statistics_block.std(axis=1, keepdims=True)
        standardized[:, columns] = (block - mean) / std
    return standardized


def add_fitted_offsets(standardized, offset_grid):
    """One offset per modality (pdf fixed at 0), fitted on the other fold to maximise the mean Recall@10 over groups, equal weight per group."""
    shifted_scores = standardized.copy()
    offsets_by_fold = {}
    for fold in range(FOLD_COUNT):
        fit_queries = set(np.where(query_fold != fold)[0])
        best_objective = -1.0
        for image_offset in offset_grid:
            for video_offset in offset_grid:
                column_offsets = np.select([document_modality == "image", document_modality == "video"], [image_offset, video_offset], 0.0)
                group_recalls = []
                for group in GROUPS:
                    fit_group_queries = [number for number in group_queries[group[0]] if number in fit_queries]
                    group_recalls.append(evaluate_group(standardized + column_offsets, group, fit_group_queries)[0].mean())
                if np.mean(group_recalls) > best_objective:
                    best_objective = np.mean(group_recalls)
                    best_offsets = column_offsets
                    offsets_by_fold[fold] = (float(image_offset), float(video_offset))
        apply_rows = query_fold == fold
        shifted_scores[apply_rows] = standardized[apply_rows] + best_offsets
    return shifted_scores, offsets_by_fold
