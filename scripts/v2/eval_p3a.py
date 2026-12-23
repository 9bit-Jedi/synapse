"""P3a: the kept fusion rule (data/eval/p2_fusion_params.json, fitted on the original 713 queries) on the real cross-modal queries (group image+pdf-v2, strict labels).
These queries were not used in any fit. Appends a section after <!-- P3a --> in data/eval/results_p2.md."""
import json
import time
import numpy as np
import search

DATA_DIR = "data/eval/"
TOP_K = 10
BOOTSTRAP_RESAMPLES = 1000
SAMPLE_COUNT = 13
MIN_GATE_QUERIES = 100
run_start = time.time()

queries = [json.loads(line) for line in open(DATA_DIR + "queries_cross_v2.jsonl")]
ingested_uris = {entry["uri"] for entry in json.load(open(DATA_DIR + "ingested_files.json")).values()}  # test documents added by ingest.py are not part of the frozen corpus
image_keep = ~np.isin(search.images.source_uri.values, list(ingested_uris))
video_keep = ~np.isin(search.video_uris, list(ingested_uris))
pdf_keep = ~np.isin(search.pdf_uris, list(ingested_uris))
document_keep = np.concatenate([image_keep, video_keep, pdf_keep])
document_ids = list(search.images.source_uri[image_keep]) + list(search.video_uris[video_keep]) + list(search.pdf_uris[pdf_keep])
image_count = int(image_keep.sum())
video_count = int(video_keep.sum())
document_index = {document_id: position for position, document_id in enumerate(document_ids)}
discounts = 1 / np.log2(np.arange(TOP_K) + 2)

probability_rows = []
raw_image_rows = []
raw_pdf_rows = []
for query in queries:
    probabilities, image_cosines, best_chunk_per_pdf, _, _ = search.score_documents(query["query"])
    probability_rows.append(probabilities)
    raw_image_rows.append(image_cosines)
    raw_pdf_rows.append(best_chunk_per_pdf)
probabilities = np.array(probability_rows)[:, document_keep]
raw_image = np.array(raw_image_rows)[:, image_keep]
raw_pdf = np.array(raw_pdf_rows)[:, pdf_keep]

relevant = np.zeros(probabilities.shape, dtype=bool)
for row, query in enumerate(queries):
    relevant[row, [document_index[document_id] for document_id in query["relevant_ids"]]] = True

# true-modality-only: videos masked out
video_mask = np.zeros(probabilities.shape[1], dtype=bool)
video_mask[image_count:image_count + video_count] = True
own_oracle_scores = np.where(video_mask, -1e9, probabilities)
# fixed raw oracle: raw CLIP cosines, z-scored per modality over all documents and queries of this set (assumption: no fold, no labels used), pdf = all-pages chunk max
raw_scores = np.full(probabilities.shape, -1e9)
raw_scores[:, :image_count] = (raw_image - raw_image.mean()) / raw_image.std()
raw_scores[:, image_count + video_count:] = (raw_pdf - raw_pdf.mean()) / raw_pdf.std()


def recall_and_ndcg(scores):
    top = np.argsort(-scores, axis=1)[:, :TOP_K]
    hits = np.take_along_axis(relevant, top, axis=1)
    relevant_counts = relevant.sum(axis=1)
    recalls = hits.sum(axis=1) / np.minimum(relevant_counts, TOP_K)
    ndcgs = (hits * discounts).sum(axis=1) / np.cumsum(discounts)[np.minimum(relevant_counts, TOP_K) - 1]
    return recalls, ndcgs, top


random_generator = np.random.default_rng(0)
resample_rows = random_generator.integers(0, len(queries), (BOOTSTRAP_RESAMPLES, len(queries)))


def with_interval(values):
    means = values[resample_rows].mean(axis=1)
    return f"{values.mean():.3f} [{np.percentile(means, 2.5):.3f}-{np.percentile(means, 97.5):.3f}]"


rule_recalls, rule_ndcgs, rule_top = recall_and_ndcg(probabilities)
own_recalls, own_ndcgs, _ = recall_and_ndcg(own_oracle_scores)
raw_recalls, raw_ndcgs, _ = recall_and_ndcg(raw_scores)
is_video_slot = (rule_top >= image_count) & (rule_top < image_count + video_count)
intrusion = is_video_slot.mean()
image_counts = relevant[:, :image_count].sum(axis=1)

image_slots = np.zeros(probabilities.shape[1], dtype=bool)
image_slots[:image_count] = True
pdf_slots = np.zeros(probabilities.shape[1], dtype=bool)
pdf_slots[image_count + video_count:] = True


def relevant_in_top_ten(restrict_to, target):
    scores = np.where(restrict_to, probabilities, -1e9)
    top = np.argsort(-scores, axis=1)[:, :TOP_K]
    return np.take_along_axis(relevant & target, top, axis=1).any(axis=1)


pdf_single = relevant_in_top_ten(np.ones(probabilities.shape[1], dtype=bool), pdf_slots)
pdf_oracle = relevant_in_top_ten(pdf_slots, pdf_slots)
image_single = relevant_in_top_ten(np.ones(probabilities.shape[1], dtype=bool), image_slots)
image_oracle = relevant_in_top_ten(image_slots, image_slots)
pdf_gap = pdf_oracle.mean() - pdf_single.mean()
image_gap = image_oracle.mean() - image_single.mean()

lines = ["", "## P3a real cross-modal queries (group image+pdf-v2, strict labels)", "",
         f"{len(queries)} queries from make_cross_queries.py: the 80 COCO object category names (hard-coded) that are also Wikipedia titles among our 999 PDFs; 4 fixed templates by position in the sorted category list. "
         f"Relevant = that PDF + every image whose captions contain the category name or its plural (name + s/es): {relevant.sum(axis=1).mean():.1f} relevant documents per query on average (min {relevant.sum(axis=1).min()}, max {relevant.sum(axis=1).max()}). "
         "No query equals a caption. The queries were not used in any fit: the rule was fitted on the original 713 queries. "
         "Caveats: a category name can have another sense in a caption (mouse, bear, orange, apple) and images that show the object without the word are unlabelled (recall is understated); labels were not hand-checked. "
         "This replaces the first 139-query word-match set (queries_cross_v2_wordmatch139.jsonl), whose labels were weak in a reviewer's hand check (4 of 10 on topic).", "",
         "| row | Recall@10 [95% CI] | NDCG@10 [95% CI] |", "|---|---|---|",
         f"| deployed rule (full-feature logistic, strict video fit), mixed pool | {with_interval(rule_recalls)} | {with_interval(rule_ndcgs)} |",
         f"| own oracle: same probabilities, image + pdf documents only | {with_interval(own_recalls)} | {with_interval(own_ndcgs)} |",
         f"| fixed raw oracle: raw CLIP cosines z-scored per modality, image + pdf only | {with_interval(raw_recalls)} | {with_interval(raw_ndcgs)} |", "",
         "Gate metric (replaces Recall@10 gap, which could not fail because the oracle only removes video): two shares from the single ranking, each against the single-modality oracle ranking (same probabilities, only that modality's documents):",
         f"- relevant PDF in the top 10: {pdf_single.mean():.3f} (pdf-only oracle {pdf_oracle.mean():.3f}), gap {pdf_gap:+.3f}",
         f"- at least one relevant image in the top 10: {image_single.mean():.3f} (image-only oracle {image_oracle.mean():.3f}), gap {image_gap:+.3f}",
         f"Worst of the two gaps: {max(pdf_gap, image_gap):+.3f}. n = {len(queries)} {'>=' if len(queries) >= MIN_GATE_QUERIES else '<'} {MIN_GATE_QUERIES}, so this group {'is' if len(queries) >= MIN_GATE_QUERIES else 'is not'} gated (diagnostic only).",
         f"Intrusion (video clips in the rule's top 10 / all top-10 slots): {intrusion:.3f}.", "",
         f"### {SAMPLE_COUNT} queries (all of them) with relevant counts, to check by eye", "", "| query | relevant PDF | relevant images | Recall@10 (rule) |", "|---|---|---|---|"]
for row in np.random.default_rng(0).choice(len(queries), SAMPLE_COUNT, replace=False):
    lines.append(f"| {queries[row]['query']} | {queries[row]['relevant_ids'][0]} | {image_counts[row]} | {rule_recalls[row]:.2f} |")
lines += ["", f"run time of eval_p3a.py: {time.time() - run_start:.0f} s (after model and table loading)"]

previous_report = open(DATA_DIR + "results_p2.md").read()
report = previous_report.split("<!-- P3a -->")[0]
later_sections = "<!-- P3b -->" + previous_report.split("<!-- P3b -->")[1] if "<!-- P3b -->" in previous_report else ""
open(DATA_DIR + "results_p2.md", "w").write(report + "<!-- P3a -->" + "\n".join(lines) + "\n" + later_sections)
print("\n".join(lines))
