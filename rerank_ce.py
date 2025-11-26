import argparse, json, sys, os
from pathlib import Path
from tqdm import tqdm
from sentence_transformers import CrossEncoder

# ---------- utilities ----------
def to_str(x):
    if x is None:
        return ""
    if isinstance(x, (list, tuple)):
        return " ".join(map(str, x))
    return str(x)

def first(obj, *keys):
    if isinstance(obj, dict):
        for k in keys:
            if k in obj and obj[k] not in (None, ""):
                return obj[k]
    return None

def deep_find_candidates(obj):
    """Find the first list under a key named 'candidates' anywhere in obj."""
    if isinstance(obj, dict):
        if "candidates" in obj and isinstance(obj["candidates"], list):
            return obj["candidates"]
        for v in obj.values():
            res = deep_find_candidates(v)
            if res is not None:
                return res
    elif isinstance(obj, list):
        for it in obj:
            res = deep_find_candidates(it)
            if res is not None:
                return res
    return None

def deep_extract_query(obj):
    """
    Extract (qid, qtext) by probing common spots and nested {query:{id/text}}.
    Works for dicts or lists.
    """
    def probe(rec):
        qid  = first(rec, "qid", "id", "query_id", "topicid", "topic_id", "QID", "qid_str")
        qtxt = first(rec, "text", "query", "title", "question", "contents")
        qobj = first(rec, "query", "topic", "meta") if isinstance(rec, dict) else None
        if isinstance(qobj, dict):
            qid = qid or first(qobj, "qid", "id", "query_id", "topicid", "topic_id", "QID", "qid_str")
            qtxt = qtxt or first(qobj, "text", "query", "title", "question", "contents")
        return qid, qtxt

    if isinstance(obj, dict):
        qid, qtxt = probe(obj)
        return to_str(qid) if qid else None, to_str(qtxt) if qtxt else ""
    elif isinstance(obj, list):
        for it in obj:
            if isinstance(it, dict):
                qid, qtxt = probe(it)
                if qid:
                    return to_str(qid), to_str(qtxt) if qtxt else ""
        for it in obj:
            if isinstance(it, dict) and "query" in it and isinstance(it["query"], dict):
                qid  = first(it["query"], "qid", "id", "query_id")
                qtxt = first(it["query"], "text", "query", "title")
                if qid:
                    return to_str(qid), to_str(qtxt) if qtxt else ""
    return None, ""

def passage_text_from_candidate(c):
    # direct text fields on candidate
    ptxt = first(c, "text", "passage", "content", "contents")
    if ptxt: return to_str(ptxt)
    # nested doc object
    doc = first(c, "doc")
    if isinstance(doc, dict):
        ptxt = first(doc, "raw", "contents", "segment", "body", "text")
        if ptxt: return to_str(ptxt)
        title = first(doc, "title") or ""
        seg   = first(doc, "segment") or ""
        combo = (to_str(title) + " " + to_str(seg)).strip()
        if combo: return combo
    # sometimes text is oddly placed
    ptxt = first(c, "body")
    if ptxt: return to_str(ptxt)
    return None

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="BM25 candidates JSONL (each line: qid, text, candidates)")
    ap.add_argument("--output_run", required=True, help="TREC run .txt output")
    ap.add_argument("--output_ag", required=False, help="AG-ready JSONL output (top-k with passage text)")
    ap.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--run_tag", default="CE-MiniLM-L6-v2")
    args = ap.parse_args()

    model = CrossEncoder(args.model, trust_remote_code=True)

    total, used, skipped = 0, 0, 0
    trec_lines = []

    # open AG output lazily if requested
    ag_fp = open(args.output_ag, "w", encoding="utf-8") if args.output_ag else None

    with open(args.input, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Reranking queries"):
            total += 1
            obj = json.loads(line)

            qid, qtext = deep_extract_query(obj)
            if not qid:
                skipped += 1
                continue

            candidates = deep_find_candidates(obj) or []
            pairs, meta = [], []
            # Build a local index for docid -> passage text (from the SAME input line)
            cidx = {}

            for c in candidates:
                if not isinstance(c, dict):
                    continue
                # docid can live at candidate or inside candidate.doc
                docid = first(c, "docid", "doc_id", "docno")
                if not docid:
                    doc = first(c, "doc")
                    if isinstance(doc, dict):
                        docid = first(doc, "docid", "docno")
                ptxt = passage_text_from_candidate(c)
                if docid:
                    cidx[to_str(docid)] = to_str(ptxt) if ptxt else ""
                if docid and ptxt:
                    pairs.append((to_str(qtext), to_str(ptxt)))
                    meta.append(to_str(docid))

            if not pairs:
                skipped += 1
                continue

            scores = model.predict(pairs, batch_size=args.batch_size, convert_to_numpy=True)
            ranked = sorted(zip(meta, scores), key=lambda x: x[1], reverse=True)[:args.topk]

            # Write TREC run lines
            for rank, (docid, score) in enumerate(ranked, start=1):
                trec_lines.append(f"{qid} Q0 {docid} {rank} {float(score):.6f} {args.run_tag}")

            # Write AG JSONL line (one per query) if requested
            if ag_fp:
                topk_docids = [d for d, _ in ranked]
                ag_record = {
                    "qid": to_str(qid),
                    "text": to_str(qtext),
                    "candidates": [
                        {"docid": to_str(did), "doc": {"segment": cidx.get(to_str(did), "")}}
                        for did in topk_docids
                    ]
                }
                ag_fp.write(json.dumps(ag_record, ensure_ascii=False) + "\n")

            used += 1

    os.makedirs(Path(args.output_run).parent, exist_ok=True)
    with open(args.output_run, "w", encoding="utf-8") as out:
        out.write("\n".join(trec_lines) + "\n")

    if ag_fp:
        ag_fp.close()

    print(f"\nProcessed queries: {used}/{total} | skipped: {skipped}", file=sys.stderr)

if __name__ == "__main__":
    main()
