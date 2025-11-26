# utils/rerank_utils.py
from sentence_transformers import CrossEncoder
from tqdm import tqdm
import json
from pathlib import Path

def rerank_jsonl(input_jsonl,
                 output_run,
                 output_ag=None,
                 model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
                 batch_size=64,
                 topk=100,
                 tag="CE-MiniLM-L6-v2"):
    """
    Rerank a BM25 JSONL file and write:
      - TREC run .txt (output_run)
      - AG-ready JSONL with top-k candidates including passage text (output_ag, optional)
    """
    model = CrossEncoder(model_name, trust_remote_code=True)
    trec_lines = []
    ag_fp = open(output_ag, "w", encoding="utf-8") if output_ag else None

    with open(input_jsonl, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Reranking"):
            obj = json.loads(line)
            query = obj.get("text") or obj.get("query", {}).get("text", "") or obj.get("title", "")
            qid   = (obj.get("qid")
                     or obj.get("query", {}).get("id")
                     or obj.get("query_id")
                     or obj.get("topic_id")
                     or obj.get("id"))
            qid = str(qid) if qid is not None else None
            cands = obj.get("candidates", [])

            pairs, docids = [], []
            cidx = {}
            for c in cands:
                if not isinstance(c, dict):
                    continue
                did = (c.get("docid")
                       or (c.get("doc") or {}).get("docid")
                       or (c.get("doc") or {}).get("docno")
                       or c.get("docno"))
                seg = (c.get("text")
                       or (c.get("doc") or {}).get("segment")
                       or (c.get("doc") or {}).get("contents")
                       or (c.get("doc") or {}).get("raw")
                       or c.get("body") or "")
                if did is not None:
                    did = str(did)
                    cidx[did] = seg
                if did and seg:
                    pairs.append((query, seg))
                    docids.append(did)

            if not qid or not pairs:
                continue

            scores = model.predict(pairs, batch_size=batch_size, convert_to_numpy=True)
            ranked = sorted(zip(docids, scores), key=lambda x: x[1], reverse=True)[:topk]

            for rank, (did, score) in enumerate(ranked, 1):
                trec_lines.append(f"{qid} Q0 {did} {rank} {float(score):.6f} {tag}")

            if ag_fp:
                topk_docids = [d for d, _ in ranked]
                ag_record = {
                    "qid": str(qid),
                    "text": str(query),
                    "candidates": [{"docid": d, "doc": {"segment": cidx.get(d, "")}} for d in topk_docids]
                }
                ag_fp.write(json.dumps(ag_record, ensure_ascii=False) + "\n")

    Path(output_run).parent.mkdir(parents=True, exist_ok=True)
    with open(output_run, "w", encoding="utf-8") as out:
        out.write("\n".join(trec_lines) + "\n")

    if ag_fp:
        ag_fp.close()
