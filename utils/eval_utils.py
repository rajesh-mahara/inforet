# utils/eval_utils.py
import pytrec_eval
from typing import Dict
from collections import defaultdict


def eval_run(qrels_path: str, run_path: str) -> Dict[str, float]:
    """Compute MAP, nDCG@10, Recall@100, and P@10."""
    with open(qrels_path, 'r', encoding='utf-8') as f:
        qrels = pytrec_eval.parse_qrel(f)
    with open(run_path, 'r', encoding='utf-8') as f:
        run = pytrec_eval.parse_run(f)

    evaluator = pytrec_eval.RelevanceEvaluator(
        qrels, {'map', 'ndcg_cut.10', 'recall.100', 'P.10'}
    )
    results = evaluator.evaluate(run)
    agg = {m: sum(d[m] for d in results.values()) / len(results)
           for m in ['map', 'ndcg_cut_10', 'recall_100', 'P_10']}
    return agg


def _doc_level_run(run_raw):
    """Collapse segment-level docids to doc-level (strip after '#')."""
    run_doc = {}
    for qid, docs in run_raw.items():
        agg = defaultdict(float)
        for docid, score in docs.items():
            base = docid.split('#')[0]  # keep only part before '#'
            # if multiple segments for same base doc, keep max score
            if base in agg:
                agg[base] = max(agg[base], score)
            else:
                agg[base] = score
        run_doc[qid] = dict(agg)
    return run_doc

def eval_run_doc_level(qrels_path: str, run_path: str) -> Dict[str, float]:
    """Compute MAP, nDCG@10, Recall@100, and P@10 for doc-level qrels."""
    with open(qrels_path, 'r', encoding='utf-8') as f:
        qrels = pytrec_eval.parse_qrel(f)
    with open(run_path, 'r', encoding='utf-8') as f:
        run_raw = pytrec_eval.parse_run(f)

    # NEW: normalize from segment-level to doc-level
    run = _doc_level_run(run_raw)

    evaluator = pytrec_eval.RelevanceEvaluator(
        qrels, {'map', 'ndcg_cut.10', 'recall.100', 'P.10'}
    )
    results = evaluator.evaluate(run)
    agg = {m: sum(d[m] for d in results.values()) / len(results)
           for m in ['map', 'ndcg_cut_10', 'recall_100', 'P_10']}
    return agg
