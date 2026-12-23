"""P1b PDF retrieval: BM25 (LanceDB full-text), CLIP over all pages, bge-small dense text, and hybrids. Appends to data/eval/results_p1.md after the <!-- P1b --> marker."""
import glob
import re
import sys
import lancedb
from transformers import AutoModel, AutoTokenizer
from setup_v2 import *

TABLE_NAME = "pdf_all_pages_250w_laion2b"
BGE_NAME = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BM25_CHUNK_LIMIT = 2000
RRF_CONSTANT = 60
USE_BGE = len(sys.argv) > 1 and sys.argv[1] == "with-bge"
chosen_rule = json.load(open(DATA_DIR + "p1_chosen_rule.json"))["variant"]
assert chosen_rule == "Platt scaling (fitted on other fold)", chosen_rule

pdf_columns = np.where(document_modality == "pdf")[0]
pdf_uris = document_uris[pdf_columns]
pdf_column_of_uri = {uri: position for position, uri in enumerate(pdf_uris)}
pdf_query_numbers = sorted(set(group_queries["pdf"]) | set(group_queries["image+pdf"]))

table = lancedb.connect(DATA_DIR + "lance").open_table(TABLE_NAME)
chunks = table.to_pandas()
chunks["document_column"] = chunks.source_uri.map(pdf_column_of_uri)
chunks = chunks.sort_values(["document_column", "chunk_index"]).reset_index(drop=True)
chunk_document = chunks.document_column.values
document_start = np.searchsorted(chunk_document, np.arange(len(pdf_uris)))


def best_chunk_per_document(chunk_scores):
    """chunk_scores: (queries x chunks), chunks sorted by document. Returns (queries x pdf documents)."""
    return np.maximum.reduceat(chunk_scores, document_start, axis=1)


# ---- CLIP over all pages (first 77 tokens of each 250-word chunk)
chunk_vectors = np.stack(chunks.vector.values)
clip_all_pages = np.zeros((query_count, len(pdf_uris)), dtype=np.float32)
clip_all_pages[pdf_query_numbers] = best_chunk_per_document(query_vectors[pdf_query_numbers] @ chunk_vectors.T)

# ---- v1 reference: CLIP over first three pages (best_unit_scores of the pdf columns)
clip_first_pages = best_unit_scores[:, pdf_columns]

# ---- BM25, document score = best chunk, documents not returned = 0
bm25 = np.zeros((query_count, len(pdf_uris)), dtype=np.float32)
for query_number in pdf_query_numbers:
    text = re.sub(r"[^\w\s]", " ", queries[query_number]["query"])
    hits = table.search(text, query_type="fts").limit(BM25_CHUNK_LIMIT).to_pandas()
    for uri, score in zip(hits.source_uri, hits["_score"]):
        column = pdf_column_of_uri[uri]
        bm25[query_number, column] = max(bm25[query_number, column], score)

bge = None
if USE_BGE:
    bge_cache = [np.load(path) for path in glob.glob(DATA_DIR + "emb_bge/*.npz")]
    bge_by_id = dict(zip(np.concatenate([cache["ids"] for cache in bge_cache]), np.concatenate([cache["v"] for cache in bge_cache])))
    bge_chunk_vectors = np.stack([bge_by_id[record_id] for record_id in chunks.record_id])
    bge_tokenizer = AutoTokenizer.from_pretrained(BGE_NAME)
    bge_model = AutoModel.from_pretrained(BGE_NAME).eval()
    query_texts = [BGE_QUERY_PREFIX + queries[number]["query"] for number in pdf_query_numbers]
    with torch.no_grad():
        bge_query_vectors = bge_model(**bge_tokenizer(query_texts, padding=True, truncation=True, max_length=512, return_tensors="pt")).last_hidden_state[:, 0]
    bge_query_vectors = torch.nn.functional.normalize(bge_query_vectors, dim=-1).numpy()
    bge = np.zeros((query_count, len(pdf_uris)), dtype=np.float32)
    bge[pdf_query_numbers] = best_chunk_per_document(bge_query_vectors @ bge_chunk_vectors.T)




def reciprocal_rank_fusion(*score_matrices):
    fused = np.zeros(score_matrices[0].shape, dtype=np.float32)
    for scores in score_matrices:
        ranks = np.argsort(np.argsort(-scores, axis=1), axis=1) + 1
        contribution = 1 / (RRF_CONSTANT + ranks)
        contribution[scores <= 0] = 0
        fused += contribution
    return fused


def per_query_z_pdf(scores):
    return (scores - scores.mean(axis=1, keepdims=True)) / (scores.std(axis=1, keepdims=True) + 1e-9)


pdf_feature_rows = {
    "BM25 only": bm25,
    "CLIP text only, all pages (heads of 250-word chunks)": clip_all_pages,
    "v1 CLIP, first 3 pages (reference)": clip_first_pages,
    "hybrid RRF: BM25 + CLIP all pages": reciprocal_rank_fusion(bm25, clip_all_pages),
}
z_hybrids = {"hybrid z-average: BM25 + CLIP all pages": (per_query_z_pdf(bm25) + per_query_z_pdf(clip_all_pages)) / 2}
if USE_BGE:
    pdf_feature_rows["bge-small only (full 250-word chunks)"] = bge
    pdf_feature_rows["hybrid RRF: BM25 + bge"] = reciprocal_rank_fusion(bm25, bge)
    pdf_feature_rows["hybrid RRF: BM25 + bge + CLIP all pages"] = reciprocal_rank_fusion(bm25, bge, clip_all_pages)
    z_hybrids["hybrid z-average: BM25 + bge"] = (per_query_z_pdf(bm25) + per_query_z_pdf(bge)) / 2
    z_hybrids["hybrid z-average: BM25 + bge + CLIP all pages"] = (per_query_z_pdf(bm25) + per_query_z_pdf(bge) + per_query_z_pdf(clip_all_pages)) / 3
pdf_feature_rows.update(z_hybrids)

# ---- pdf-only pool: other modalities masked
pdf_group = [group for group in GROUPS if group[0] == "pdf"][0]
lines = ["## P1b PDF retrieval", "",
         "The exact sentence of every pdf query was removed from the indexed text of its own document (200 of 200 removed in build_pdf_index.py), so no query is found verbatim. "
         f"All-pages index: {len(chunks)} chunks of 250 words (50 overlap) over {len(pdf_uris)} documents. Document score = best chunk. "
         "CLIP reads only the first 77 tokens of each chunk (about the first 60 words); bge reads the whole chunk (512 tokens). BM25 = LanceDB native full-text (English stemming, stop words removed); documents without a BM25 hit score 0.", "",
         "### pdf group, pdf-only pool (oracle modality, 999 documents)", "",
         "| row | Recall@10 [95% CI] | NDCG@10 [95% CI] |", "|---|---|---|"]
pdf_recalls = {}
for row_name, scores in pdf_feature_rows.items():
    pool_scores = np.full((query_count, document_count), MASKED_SCORE, dtype=np.float32)
    pool_scores[:, pdf_columns] = scores
    recalls, ndcgs, _ = evaluate_group(pool_scores, pdf_group)
    pdf_recalls[row_name] = recalls.mean()
    lines.append(f"| {row_name} | {mean_with_interval(recalls)} | {mean_with_interval(ndcgs)} |")
best_pdf_row = max(pdf_recalls, key=pdf_recalls.get)
lines += ["", f"Best pdf-only row: **{best_pdf_row}** ({pdf_recalls[best_pdf_row]:.3f}). Target pdf oracle Recall@10 >= 0.95: {'pass' if pdf_recalls[best_pdf_row] >= 0.95 else 'fail'}.", ""]

# ---- mixed pool: image and video columns as in the chosen rule, pdf columns replaced by the pdf feature (then z-scored per modality on the other fold, like every other modality), Platt fitted on the other fold
standardized_by_fold, _ = standardize_by_fold(best_unit_scores)
mixed_rows = {
    "CLIP v1 first 3 pages + rule (P1a baseline)": None,
    "CLIP all pages + rule": per_query_z_pdf(clip_all_pages),
    "BM25 + rule": per_query_z_pdf(bm25),
    "hybrid z-average BM25 + CLIP all pages + rule": z_hybrids["hybrid z-average: BM25 + CLIP all pages"],
}
if USE_BGE:
    mixed_rows["hybrid z-average BM25 + bge + rule"] = z_hybrids["hybrid z-average: BM25 + bge"]
    mixed_rows["hybrid z-average BM25 + bge + CLIP all pages + rule"] = z_hybrids["hybrid z-average: BM25 + bge + CLIP all pages"]
oracle_scores = np.where(allowed_documents, standardized_by_fold, MASKED_SCORE)
mixed_group_names = [group[0] for group in GROUPS]
lines += ["### mixed pool (images + pdfs + videos), Recall@10 [95% CI] and intrusion", "",
          "| row | " + " | ".join(mixed_group_names) + " |", "|---" * (len(mixed_group_names) + 1) + "|"]
for row_name, pdf_feature in mixed_rows.items():
    raw_matrix = best_unit_scores.copy()
    if pdf_feature is not None:
        raw_matrix[:, pdf_columns] = pdf_feature
    feature_matrix, _ = standardize_by_fold(raw_matrix)
    rule_scores = platt_scores_for(feature_matrix, "strict", False)
    cells = []
    for group in GROUPS:
        scheme_scores = platt_scores_for(feature_matrix, group[2], False) if group[2] != "strict" else rule_scores
        recalls, _, intrusion = evaluate_group(scheme_scores, group)
        cells.append(f"{mean_with_interval(recalls)} / {intrusion:.3f}")
    lines.append(f"| {row_name} | " + " | ".join(cells) + " |")
oracle_cells = [f"{mean_with_interval(evaluate_group(oracle_scores, group)[0])} / 0.000" for group in GROUPS]
lines.append("| oracle (true modality only, v1 CLIP) | " + " | ".join(oracle_cells) + " |")
lines += ["", "Cells: Recall@10 [95% CI] / intrusion (wrong-modality top-10 slots / all top-10 slots).", "", f"run time of eval_p1b.py: {time.time() - start_time:.0f} s"]

report = open(DATA_DIR + "results_p1.md").read().split("<!-- P1b -->")[0]
open(DATA_DIR + "results_p1.md", "w").write(report + "<!-- P1b -->\n" + "\n".join(lines) + "\n")
print("\n".join(lines))
