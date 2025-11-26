import collections

# CONFIG

BM25_RUN = "runs/run.rag24_umbrela.bm25.txt"              # <-- change if needed
DENSE_RUN = "runs/arctic_flat_streaming_top100.txt"  # Arctic run file
OUT_RUN = "runs/rrf_bm25_arctic_weighted.txt"
SYSTEM_NAME = "BM25ArcticRRF"

K = 60        
TOPK = 100   # how many docs per query to keep in fused run

ALPHA_BM25 = 0.25  # downweight BM25 (try 0.25, 0.5, 1.0)

def read_run(path):
    """
    Read a TREC run file.

    Returns:
      runs[qid][docid] = rank (int, 1-based)
    """
    runs = collections.defaultdict(dict)

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            qid, _, docid, rank_str, score_str, tag = parts
            try:
                rank = int(rank_str)
            except ValueError:
                continue

            # Keep the best (lowest) rank if doc appears multiple times for some reason
            if docid not in runs[qid] or rank < runs[qid][docid]:
                runs[qid][docid] = rank

    return runs


def rrf_fuse(run_dicts, k=60, topk=3000):
    """
    run_dicts: list of runs, each like run[qid][docid] = rank

    Returns:
      fused[qid] = list of (docid, fused_score) sorted by fused_score desc,
                   truncated to topk.
    """
    # Get union of all qids
    all_qids = set()
    for r in run_dicts:
        all_qids.update(r.keys())

    fused = {}

    for qid in all_qids:
        scores = collections.defaultdict(float)

        for run in run_dicts:
            if qid not in run:
                continue
            for docid, rank in run[qid].items():
                # RRF contribution for this system
                scores[docid] += 1.0 / (k + rank)

        # Sort docs by fused score desc
        sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        fused[qid] = sorted_docs[:topk]

    return fused
    
def rrf_fuse_weighted(bm25, dense, k=60, topk=3000, alpha_bm25=0.25):
    """
    bm25, dense: run dicts -> run[qid][docid] = rank
    weighted RRF: alpha * bm25 + 1.0 * dense
    """
    all_qids = set(bm25.keys()) | set(dense.keys())
    fused = {}

    for qid in all_qids:
        scores = collections.defaultdict(float)

        # BM25 contribution (downweighted)
        if qid in bm25:
            for docid, rank in bm25[qid].items():
                scores[docid] += alpha_bm25 * (1.0 / (k + rank))

        # Dense contribution
        if qid in dense:
            for docid, rank in dense[qid].items():
                scores[docid] += 1.0 * (1.0 / (k + rank))

        sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        fused[qid] = sorted_docs[:topk]

    return fused


def write_run(fused, out_path, system_name):
    """
    Write fused rankings in TREC run format.

      qid Q0 docid rank score SYSTEM_NAME
    """
    with open(out_path, "w", encoding="utf-8") as f:
        for qid in sorted(fused.keys()):
            docs = fused[qid]
            for rank, (docid, score) in enumerate(docs, start=1):
                f.write(f"{qid} Q0 {docid} {rank} {score:.6f} {system_name}\n")

# MAIN

def main():
    print(f"Reading BM25 run from {BM25_RUN}")
    bm25 = read_run(BM25_RUN)
    print(f"Reading dense run from {DENSE_RUN}")
    dense = read_run(DENSE_RUN)

    print("Fusing with Reciprocal Rank Fusion (RRF)...")
    fused = rrf_fuse_weighted(bm25, dense, k=K, topk=TOPK, alpha_bm25=ALPHA_BM25)

    print(f"Writing fused run to {OUT_RUN}")
    write_run(fused, OUT_RUN, SYSTEM_NAME)


if __name__ == "__main__":
    main()
