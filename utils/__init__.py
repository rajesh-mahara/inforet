# utils/__init__.py
"""
Utility package for RAG baseline experiments
Contains:
- eval_utils: evaluation with pytrec_eval
- rerank_utils: cross-encoder reranking
"""

from .eval_utils import eval_run
from .rerank_utils import rerank_jsonl

__all__ = ["eval_run", "rerank_jsonl"]