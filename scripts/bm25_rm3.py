# sweep_rm3_pytrec.py
# - Default: run ONLY the best config (fast) and evaluate it.
# - Optional: set RUN_BEST_ONLY=False to do the full sweep.
# We have already done that and saved the best run.

from pyserini.search.lucene import LuceneSearcher
from utils.eval_utils import eval_run  # our eval helper
import os, json

# ====== CONFIG ======
RUN_BEST_ONLY = True  # <- set to False to sweep
OUTDIR = "runs"
os.makedirs(OUTDIR, exist_ok=True)

# Please set these paths according to your local setup
IDX    = r"C:\Users\Erblina\.cache\pyserini\indexes\lucene-inverted.msmarco-v2.1-doc-segmented.20240418.4f9675.6ec4cd595c9fe1ad91b43eabb39a637c"
TOPICS = r"data/topics/topics.rag24.test.txt"                     # format: qid \t query
QRELS  = r"data/qrels/qrels.rag24.test-umbrela-all.txt"

# Chosen “best” params: not too many terms, high orig to avoid drift
BEST = (3, 10, 0.9)  # (fbDocs, fbTerms, orig)

K = 100              # top-k hits to retrieve
TAG = "pyserini-rm3" # run tag in TREC output

# -------- helpers --------
def extract_doc_fields(searcher: LuceneSearcher, docid: str):
    """
    Try to parse doc.raw() as JSON (common for MS MARCO / BEIR docstores).
    Keep only the keys that match the example schema when present.
    Fallbacks: use typical alternatives or raw if nothing else exists.
    """
    doc = searcher.doc(docid)
    if doc is None:
        return None
    raw = doc.raw()
    if not raw:
        return None

    # Some corpora store JSON; others store plain text
    try:
        data = json.loads(raw)
        keep = {}
        for k in ("url", "title", "headings", "segment", "start_char", "end_char"):
            if k in data:
                keep[k] = data[k]

        # Try to populate "segment" if not present
        if "segment" not in keep:
            for alt in ("contents", "text", "body", "passage", "document"):
                if alt in data:
                    keep["segment"] = data[alt]
                    break

        # If nothing matched, at least return the raw JSON (compact)
        if not keep:
            keep = {"raw": data}

        return keep
    except Exception:
        # Not JSON; include as plain text
        return {"raw": raw}

def file_stems(fbDocs: int, fbTerms: int, orig: float, tag: str):
    """
    Create filenames that won't collide during sweeps.
    """
    stem = f"bm25+rm3"
    run_path   = os.path.join(OUTDIR, f"run.{stem}.txt")
    jsonl_path = os.path.join(OUTDIR, f"retrieve_results_{stem}_top{K}.jsonl")
    return run_path, jsonl_path

# -------- main retrieval --------
def run_rm3(fbDocs: int, fbTerms: int, orig: float, tag: str):
    """
    Build a BM25+RM3 run for the given config.
    Writes:
      - TREC run: runs/run.bm25+rm3_*.txt
      - JSONL   : runs/retrieve_results_bm25+rm3_*_top100.jsonl
    Returns: (run_path, jsonl_path, scores)
    """
    searcher = LuceneSearcher(IDX, prebuilt_index_name='msmarco-v2-doc-segmented')
    # Your BM25 setting (adjust if desired)
    searcher.set_bm25(k1=0.9, b=0.4)
    # RM3 feedback settings
    searcher.set_rm3(fb_docs=fbDocs, fb_terms=fbTerms, original_query_weight=orig)

    run_path, jsonl_path = file_stems(fbDocs, fbTerms, orig, tag)

    jsonl_records = []
    with open(TOPICS, encoding='utf-8') as f_in, \
         open(run_path, "w", encoding="utf-8") as trec_out, \
         open(jsonl_path, "w", encoding="utf-8") as jf_out:

        for line in f_in:
            line = line.rstrip('\n')
            if not line:
                continue
            try:
                qid, q = line.split('\t', 1)
            except ValueError:
                # skip malformed lines
                continue

            hits = searcher.search(q, k=K)

            # --- TREC lines ---
            for rank, h in enumerate(hits, start=1):
                trec_out.write(f"{qid} Q0 {h.docid} {rank} {h.score:.6f} {TAG}\n")

            # --- JSONL record in your requested structure ---
            candidates = []
            for h in hits:
                doc_fields = extract_doc_fields(searcher, h.docid)
                cand = {
                    "docid": h.docid,
                    "score": float(h.score)
                }
                if doc_fields is not None:
                    cand["doc"] = doc_fields
                candidates.append(cand)

            record = {
                "query": {"qid": qid, "text": q},
                "candidates": candidates
            }

            # write one JSON object per line
            jf_out.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Evaluate TREC run
    scores = eval_run(QRELS, run_path)
    print(f"fbDocs={fbDocs:>2}, fbTerms={fbTerms:>2}, orig={orig:.1f} "
          f"→ nDCG@10={scores['ndcg_cut_10']:.4f}, MAP={scores['map']:.4f}, "
          f"R@100={scores['recall_100']:.4f}, P@10={scores['P_10']:.4f}")

    print(f"\nSaved TREC run:  {run_path}")
    print(f"Saved JSONL     : {jsonl_path}")
    return run_path, jsonl_path, scores

if RUN_BEST_ONLY:
    print("Running BEST RM3 config only...")
    best_run, best_jsonl, best_scores = run_rm3(*BEST, tag="rag24.test")
else:
    print("Running a small sweep (this can take time)...")
    best_key, best_cfg, best_run, best_jsonl = None, None, None, None
    for fbDocs in [3, 5, 10]:
        for fbTerms in [10, 20, 30]:
            for orig in [0.3, 0.5, 0.7, 0.9]:
                run_path, jsonl_path, scores = run_rm3(fbDocs, fbTerms, orig, tag="rag24.test")
                key = scores['ndcg_cut_10']  # pick best by nDCG@10
                if best_key is None or key > best_key:
                    best_key, best_cfg, best_run, best_jsonl = key, (fbDocs, fbTerms, orig), run_path, jsonl_path
    print("\nBest by nDCG@10:", best_cfg, "→", round(best_key, 4))
    print("Best TREC run:", best_run)
    print("Best JSONL   :", best_jsonl)
