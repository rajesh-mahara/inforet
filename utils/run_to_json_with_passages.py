# Helpers to convert a TREC run file (txt) into JSONL with passages from Lucene index
import argparse
import json
from collections import defaultdict


try:
    
    from pyserini.search.lucene import LuceneSearcher
except ImportError:
    
    from pyserini.search import LuceneSearcher


def load_topics(path):
    """
    topics.rag24.test.txt format (your file):
    2024-145979<TAB>what is vicarious trauma and how can it be coped with?
    """
    qid2text = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if "\t" in line:
                qid, text = line.split("\t", 1)
            else:
                qid, text = line.split(" ", 1)

            qid2text[qid] = text
    return qid2text


def parse_run(run_path):
    """
    TREC run: qid Q0 docid rank score tag
    """
    runs = defaultdict(list)
    with open(run_path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            qid, _q0, docid, rank, score, _tag = line.split()
            runs[qid].append((docid, float(score)))
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True,
                        help="Path to Lucene msmarco-v2.1-doc-segmented index.")
    parser.add_argument("--run", required=True,
                        help="TREC run file (your ArcticFlat / BM25 / fused run).")
    parser.add_argument("--topics", required=True,
                        help="Path to topics.rag24.test.txt.")
    parser.add_argument("--output", required=True,
                        help="Output JSONL file.")
    args = parser.parse_args()

    # 1. Open Lucene index
    searcher = LuceneSearcher(args.index)

    # 2. Load topics and run file
    qid2text = load_topics(args.topics)
    runs = parse_run(args.run)

    with open(args.output, "w", encoding="utf-8", errors="strict") as out_f:
        for qid, docs in runs.items():
            query_text = qid2text.get(qid, "")

            query_obj = {
                "qid": qid,
                "text": query_text,
            }

            candidates = []
            for docid, score in docs:
                lucene_doc = searcher.doc(docid)
                if lucene_doc is None:
                    doc_json = None
                    doc_id = docid  # fallback
                else:
                    # msmarco-v2.1-doc-segmented raw is JSON with:
                    # docid, url, title, headings, segment, start_char, end_char, ...
                    raw = json.loads(lucene_doc.raw())

                    # Pull docid out and remove it from the inner doc
                    doc_id = raw.get("docid", docid)
                    raw.pop("docid", None)

                    doc_json = raw

                candidates.append({
                    "docid": doc_id,
                    "score": score,
                    "doc": doc_json,
                })

            obj = {
                "query": query_obj,
                "candidates": candidates,
            }
            out_f.write(json.dumps(obj, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
