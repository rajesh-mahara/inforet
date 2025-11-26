#!/usr/bin/env python3
"""
AG generation script for TREC RAG24-style data using an Ollama model.

Input:
  - retrieval JSONL in the Ragnarök "retrieve_results_*.jsonl" format,
    containing query + ~100 candidate segments with text.

Output:
  - JSONL in TREC AG format (one line per topic), ready to be checked
    by check_trec_rag24_gen.py (which will write a .fixed file).

Usage example:
  python ag_generate.py \
      --model llama3.1:70b \
      --retrieval ragnarok_data/rag24/retrieve_results/RANK_ZEPHYR_RHO/retrieve_results_msmarco-v2.1-doc-segmented.bm25.rank_zephyr_rho.rag24.test_top100.jsonl \
      --output ag_llama31_70b_top20.jsonl
"""

import argparse
import json
import sys
from collections import defaultdict
from typing import Dict, List, Any

import requests


# ---------- Ollama chat wrapper ----------

def call_ollama(
    model: str,
    system_msg: str,
    user_msg: str,
    base_url: str = "" # default Ollama server URL,
    temperature: float = 0.0,
    timeout: int = 600,
) -> str:
    """
    Call Ollama /api/chat and return the assistant content as a string.
    We use non-streaming mode for simplicity.
    """
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        "options": {"temperature": temperature},
    }

    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    msg = data.get("message", {})
    return msg.get("content", "")


# ---------- Loading retrieval results ----------

def load_retrieval(path: str) -> Dict[str, Dict[str, Any]]:
    """
    Load Ragnarök-style retrieve_results_*.jsonl.

    Returns:
      data[qid] = {
         "query": <text>,
         "candidates": [
             { "docid": ..., "score": ..., "segment": ..., "title": ... }, ...
         ]
      }
    """
    per_qid: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"query": None, "candidates": []}
    )

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)

            query_obj = obj["query"]
            qid = str(query_obj.get("id") or query_obj.get("qid"))
            qtext = query_obj["text"]
            per_qid[qid]["query"] = qtext

            for cand in obj["candidates"]:
                docid = cand["docid"]
                score = float(cand.get("score", 0.0))

                seg = None
                title = None
                if "doc" in cand and isinstance(cand["doc"], dict):
                    seg = cand["doc"].get("segment")
                    title = cand["doc"].get("title")
                if seg is None:
                    seg = cand.get("segment")
                if title is None:
                    title = cand.get("title")

                if seg is None:
                    continue

                per_qid[qid]["candidates"].append(
                    {
                        "docid": docid,
                        "score": score,
                        "segment": seg,
                        "title": title,
                    }
                )

    # sort candidates by score descending
    for qid, entry in per_qid.items():
        entry["candidates"].sort(key=lambda x: -x["score"])

    return per_qid


# ---------- Prompt construction (ChatQA + Ragnarök Fig. 2 + JSON) ----------

def build_system_prompt() -> str:
    """
    System message exactly in the spirit of Fig. 2 / ChatQA,
    with a small note that we will output JSON.
    """
    return (
        "This is a chat between a user and an artificial intelligence assistant. "
        "The assistant gives helpful, detailed, and polite answers to the user's "
        "questions based on the provided context. The assistant should also "
        "indicate when the answer cannot be found in the context.\n\n"
        "The assistant must follow the output format instructions given by the user."
    )


def build_user_prompt(question: str, titles: List[str], segments: List[str]) -> str:
    """
    User message modeled after Ragnarök Fig. 2 (ChatQA template),
    but instead of asking for JSON we ask for a simple SENT/CITES format
    which we will convert to JSON ourselves.
    """
    assert len(titles) == len(segments)
    k = len(segments)

    header = (
        "INSTRUCTION: Please give a complete answer to the question. "
        "Use the context documents to support every sentence of your answer.\n\n"
        f"QUESTION: {question}\n\n"
        "CONTEXTS:\n"
    )

    ctx_lines = []
    for i, (title, seg) in enumerate(zip(titles, segments)):
        title_str = title if title else f"Document {i}"
        ctx_lines.append(f"[{i}] {title_str}: {seg}")

    footer = (
        "\n\nINSTRUCTION (OUTPUT FORMAT, VERY IMPORTANT):\n"
        "Write your answer as a sequence of blocks. Each block describes ONE sentence.\n"
        "Each block MUST have exactly two lines:\n"
        "  SENT: <one sentence of the answer, without any square brackets>\n"
        "  CITES: i,j,k\n"
        "where i,j,k are 0-based indices of the CONTEXTS above (between 0 and "
        f"{k-1}). Use 1–3 citations per sentence.\n\n"
        "Rules:\n"
        "- Do NOT write any '[' or ']' characters in the SENT text.\n"
        "- The CITES line must contain only integers separated by commas.\n"
        "- Every sentence must have at least one citation.\n"
        "- Put a blank line between blocks.\n"
        "- Do NOT write anything before the first 'SENT:' line or after the last 'CITES:' line.\n"
        "- Do NOT output JSON; only use this SENT/CITES format.\n"
    )

    return header + "\n".join(ctx_lines) + footer



# ---------- Parsing model output ----------

def parse_sent_blocks(raw: str, topk: int) -> List[dict]:
    """
    Parse model output in the format:

      SENT: <sentence>
      CITES: i,j,k

    (blank line between blocks)

    and return a list of {"text": ..., "citations": [...]} dicts.
    """
    lines = [l.strip() for l in raw.splitlines()]
    answers = []

    current_sent = None
    current_cites = None

    def flush_block():
        nonlocal current_sent, current_cites
        if current_sent is None or current_cites is None:
            return
        # parse citations
        cite_idxs = []
        for tok in current_cites.split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                idx = int(tok)
            except ValueError:
                continue
            if 0 <= idx < topk:
                cite_idxs.append(idx)
        if cite_idxs and current_sent:
            answers.append({"text": current_sent, "citations": cite_idxs})
        current_sent = None
        current_cites = None

    for line in lines:
        if not line:
            # blank line → end of block
            flush_block()
            continue
        if line.startswith("SENT:"):
            # starting a new block, flush previous if needed
            flush_block()
            current_sent = line[len("SENT:"):].strip()
        elif line.startswith("CITES:"):
            current_cites = line[len("CITES:"):].strip()
        else:
            # if the model wrapped a long sentence onto multiple lines, append it
            if current_sent is not None and current_cites is None:
                # still in SENT line; extend sentence
                current_sent = (current_sent + " " + line).strip()
            else:
                # otherwise ignore weird extra lines
                continue

    # flush last block
    flush_block()
    return answers



def normalize_answer_list(answer_list: List[dict], topk: int) -> List[dict]:
    """
    Ensure each item has 'text' and 'citations' as a list of valid indices.
    Drop sentences without valid citations.
    """
    normalized = []
    for item in answer_list:
        text = str(item.get("text", "")).strip()
        if not text:
            continue

        cits = item.get("citations", [])
        if isinstance(cits, int):
            cits = [cits]

        clean_cits = []
        for c in cits:
            try:
                idx = int(c)
            except Exception:
                continue
            if 0 <= idx < topk:
                clean_cits.append(idx)

        # remove duplicates, keep order
        seen = set()
        clean_cits_unique = []
        for idx in clean_cits:
            if idx not in seen:
                seen.add(idx)
                clean_cits_unique.append(idx)

        if not clean_cits_unique:
            # If model failed to cite, drop this sentence; the checker script
            # will complain less if we just avoid bad citations altogether.
            continue

        normalized.append({"text": text, "citations": clean_cits_unique})

    return normalized


# ---------- Main AG generation ----------

def run_ag(
    model: str,
    retrieval_path: str,
    output_path: str,
    ollama_url: str,
    topk: int = 20,
    max_seg_chars: int = 1200,
    temperature: float = 0.0,
):
    data = load_retrieval(retrieval_path)
    sys_prompt = build_system_prompt()

    print(f"Loaded retrieval for {len(data)} topics.")
    print(f"Generating answers with model '{model}', topk={topk} ...")

    with open(output_path, "w", encoding="utf-8") as out_f:
        for idx, (qid, entry) in enumerate(sorted(data.items(), key=lambda x: x[0])):
            query = entry["query"]
            cands = entry["candidates"][:topk]

            if not cands:
                print(f"[WARN] No candidates for qid={qid}, skipping.", file=sys.stderr)
                continue

            references = [c["docid"] for c in cands]
            titles = [c.get("title") for c in cands]
            seg_texts = [(c["segment"] or "")[:max_seg_chars] for c in cands]

            user_prompt = build_user_prompt(query, titles, seg_texts)

            try:
                raw = call_ollama(
                    model=model,
                    system_msg=sys_prompt,
                    user_msg=user_prompt,
                    base_url=ollama_url,
                    temperature=temperature,
                )

                answer_array = parse_sent_blocks(raw, topk)
                answer_array = normalize_answer_list(answer_array, topk)


                if not answer_array:
                    print(
                        f"[WARN] Empty / invalid answer for qid={qid}, skipping.",
                        file=sys.stderr,
                    )
                    continue

                response_length = sum(len(s["text"].split()) for s in answer_array)

                record = {
                    "run_id": model.replace(":", "_"),
                    "topic_id": qid,
                    "topic": query,
                    "references": references,
                    "response_length": response_length,
                    "answer": answer_array,
                }

                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

                if (idx + 1) % 10 == 0:
                    print(f"Done {idx + 1} topics...")

            except Exception as e:
                print(f"[ERROR] qid={qid}: {e}", file=sys.stderr)
                continue

    print(f"Finished. Wrote AG output to: {output_path}")


# ---------- CLI ----------

def main():
    parser = argparse.ArgumentParser(description="AG generator using Ollama.")
    parser.add_argument("--model", required=True, help="Ollama model name, e.g. 'llama3.1:70b'")
    parser.add_argument(
        "--retrieval",
        required=True,
        help="Path to retrieve_results_*.jsonl (Ragnarök format).",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to write AG output JSONL (TREC AG format).",
    )
    parser.add_argument(
        "--ollama-url",
        default="http://h2001.rz.uni-mannheim.de:11434",
        help="Base URL of Ollama server.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=20,
        help="Number of top segments to use per query (max 20 for TREC AG).",
    )
    parser.add_argument(
        "--max-seg-chars",
        type=int,
        default=1200,
        help="Truncate each segment to at most this many characters.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default 0.0 for deterministic behaviour).",
    )

    args = parser.parse_args()

    if args.topk > 20:
        print("[WARN] topk > 20 is not allowed in official TREC AG. Forcing to 20.")
        args.topk = 20

    run_ag(
        model=args.model,
        retrieval_path=args.retrieval,
        output_path=args.output,
        ollama_url=args.ollama_url,
        topk=args.topk,
        max_seg_chars=args.max_seg_chars,
        temperature=args.temperature,
    )


if __name__ == "__main__":
    main()
