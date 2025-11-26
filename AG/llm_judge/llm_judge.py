#!/usr/bin/env python3
"""
llm_judge_pairwise.py

Use an LLM as a judge to compare two RAG AG systems (A vs B) per topic.

Input:
  - Retrieval JSONL with candidates + segments (Ragnarök-style)
  - AG run A JSONL (TREC RAG24 AG / RAG output format)
  - AG run B JSONL (same format)

Output:
  - JSONL file where each line is a judgment:
    {
      "topic_id": "...",
      "topic": "...",
      "run_id_A": "...",
      "run_id_B": "...",
      "winner": "A" | "B" | "tie",
      "score_A": int,
      "score_B": int,
      "justification": "...",
      "judge_model": "...",
    }
"""

import argparse
import json
import logging
import time
from collections import defaultdict
from typing import Dict, List, Any

from openai import OpenAI


# ------------- IO helpers -------------------------------------------------


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


def load_retrieval_segments(path: str) -> Dict[str, Dict[str, str]]:
    """
    Map qid -> {docid -> segment text}.
    Expects Ragnarök-style retrieval_results JSONL.
    """
    qid2docs: Dict[str, Dict[str, str]] = defaultdict(dict)
    for rec in read_jsonl(path):
        q = rec["query"]
        qid = str(q["qid"])
        for cand in rec["candidates"]:
            docid = cand["docid"]
            seg = cand["doc"]["segment"]
            qid2docs[qid][docid] = seg
    return qid2docs


def load_ag_run(path: str) -> Dict[str, Dict[str, Any]]:
    """
    Map topic_id -> AG record.
    """
    out = {}
    for rec in read_jsonl(path):
        tid = str(rec["topic_id"])
        out[tid] = rec
    return out


def answer_to_text(rec: Dict[str, Any]) -> str:
    """
    Join sentence-level answer array into one string.
    """
    sentences = [s["text"].strip() for s in rec.get("answer", [])]
    return " ".join(sentences)


def build_context(
    topic_id: str,
    refs: List[str],
    qid2docs: Dict[str, Dict[str, str]],
    max_docs: int = 20,
) -> str:
    """
    Build a numbered context block from the referenced docids.
    """
    docs_for_q = qid2docs.get(topic_id, {})
    lines = []
    for i, docid in enumerate(refs[:max_docs]):
        seg = docs_for_q.get(docid)
        if not seg:
            continue
        lines.append(f"[{i}] {docid}: {seg}")
    return "\n\n".join(lines)


# ------------- LLM judge --------------------------------------------------


def build_judge_prompt(
    topic: str, question: str, context: str, answer_a: str, answer_b: str
) -> str:
    """
    Build a prompt for pairwise LLM judging that strongly emphasizes
    using ONLY the provided context and produces a JSON verdict.
    """
    return f"""You are an impartial judge evaluating two answers in a Retrieval-Augmented Generation (RAG) question answering task.

You are given:
1. A QUESTION asked by a user.
2. A set of CONTEXT PASSAGES retrieved from a corpus. These passages are the ONLY source of truth you may use.
3. Two candidate answers:
   - SYSTEM A ANSWER
   - SYSTEM B ANSWER

### Your evaluation rules

You MUST:
- Carefully read the CONTEXT PASSAGES **before** judging the answers.
- Evaluate each answer **only based on whether it is supported by the CONTEXT PASSAGES**.
- Completely ignore any prior knowledge or outside information you may have.
- Treat any statement that is not clearly supported by the CONTEXT PASSAGES as a hallucination or speculation.

When judging, consider for each system:
1. **Factual grounding**: Are the statements supported by one or more passages in the CONTEXT?
2. **Coverage**: Does the answer address the main aspects of the QUESTION that are present in the CONTEXT?
3. **Contradictions / hallucinations**: Does the answer contradict the CONTEXT or add unsupported claims?
4. **Clarity and directness**: Is the answer understandable and focused on answering the QUESTION?

### Scoring rubric (0–5)

Assign an integer score from 0 to 5 to each answer:

- 5 = Fully grounded, accurate, and comprehensive answer; no major omissions or hallucinations.
- 4 = Mostly grounded answer with good coverage; minor issues or small omissions.
- 3 = Partially grounded; mixes supported information with some missing pieces or mild speculation.
- 2 = Weak answer; limited grounding, important parts missing, or noticeable unsupported content.
- 1 = Very poor; mostly unsupported, confusing, or barely answers the question.
- 0 = No meaningful answer, completely off-topic, or entirely hallucinated.

### Winner selection

After scoring:
- If SYSTEM A is clearly better, set "winner" = "A".
- If SYSTEM B is clearly better, set "winner" = "B".
- If their quality is very similar (within 1 point and no clear preference), set "winner" = "tie".

### Output format (IMPORTANT)

You MUST output **only** a single JSON object, with no explanations, no markdown, and no backticks.
The JSON object MUST have exactly these keys:

- "winner": "A", "B", or "tie"
- "score_A": integer 0–5
- "score_B": integer 0–5
- "justification": 1–3 concise sentences explaining your decision, explicitly referring to the CONTEXT and the QUESTION

Do not include any other keys. Do not wrap the JSON in a code block.

--------------------
QUESTION:
{question}

TOPIC_ID:
{topic}

CONTEXT PASSAGES:
{context}

SYSTEM A ANSWER:
{answer_a}

SYSTEM B ANSWER:
{answer_b}
"""


def call_judge(
    client: OpenAI, model: str, prompt: str, max_retries: int = 3, sleep_sec: float = 2.0
) -> Dict[str, Any]:
    import json
    import time
    import logging

    for attempt in range(1, max_retries + 1):

        # ---- DEBUG: print full prompt ----
        logging.debug(
            "\n================ FULL PROMPT SENT TO LLM ================\n"
            + prompt +
            "\n==========================================================\n"
        )

        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a strict JSON generator. "
                            "You MUST output only valid JSON, no explanation."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
            )
            content = resp.choices[0].message.content.strip()
            return json.loads(content)

        except Exception as e:
            logging.warning(
                "Judge call failed (attempt %d/%d): %s",
                attempt, max_retries, e,
            )
            if attempt == max_retries:
                raise
            time.sleep(sleep_sec)




# ------------- main -------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(
        description="LLM-as-a-Judge pairwise evaluator for two AG runs."
    )
    ap.add_argument(
        "--retrieval",
        required=True,
        help="Retrieval JSONL with candidates and segments "
        "(e.g. retrieve_results_..._top100.jsonl)",
    )
    ap.add_argument(
        "--ag_a",
        required=True,
        help="AG run file for System A (JSONL, .fixed format from TREC checker)",
    )
    ap.add_argument(
        "--ag_b",
        required=True,
        help="AG run file for System B (JSONL, .fixed format from TREC checker)",
    )
    ap.add_argument(
        "--model",
        default="gpt-4.1-mini",
        help="Judge model (OpenAI). E.g. gpt-4.1, gpt-4.1-mini, gpt-4o-mini",
    )
    ap.add_argument(
        "--output",
        required=True,
        help="Output judgments JSONL file",
    )
    ap.add_argument(
        "--log_level",
        type=int,
        default=1,
        choices=[0, 1, 2],
        help="0=WARNING, 1=INFO, 2=DEBUG",
    )
    args = ap.parse_args()

    log_level = logging.WARNING
    if args.log_level == 1:
        log_level = logging.INFO
    elif args.log_level == 2:
        log_level = logging.DEBUG
    logging.basicConfig(
        level=log_level, format="%(asctime)s - %(levelname)s - %(message)s"
    )

    logging.info("Loading retrieval segments from %s", args.retrieval)
    qid2docs = load_retrieval_segments(args.retrieval)

    logging.info("Loading AG runs A=%s, B=%s", args.ag_a, args.ag_b)
    ag_a = load_ag_run(args.ag_a)
    ag_b = load_ag_run(args.ag_b)

    shared_ids = sorted(set(ag_a.keys()) & set(ag_b.keys()))
    logging.info("Found %d shared topics", len(shared_ids))

    client = OpenAI()

    wins = {"A": 0, "B": 0, "tie": 0}
    total = 0

    with open(args.output, "w", encoding="utf-8") as out_fp:
        for tid in shared_ids:
            rec_a = ag_a[tid]
            rec_b = ag_b[tid]

            topic = tid
            question = rec_a.get("topic", "")

            ans_a = answer_to_text(rec_a)
            ans_b = answer_to_text(rec_b)

            refs_a = rec_a.get("references", [])
            refs_b = rec_b.get("references", [])
            # Use union of references (for fairness), but keep deterministic order
            ref_union = list(dict.fromkeys(refs_a + refs_b))
            context = build_context(topic, ref_union, qid2docs, max_docs=20)

            prompt = build_judge_prompt(
                topic=topic,
                question=question,
                context=context,
                answer_a=ans_a,
                answer_b=ans_b,
            )

            logging.info("Judging topic %s", tid)
            try:
                judgment = call_judge(client, args.model, prompt)
            except Exception as e:
                logging.error("Failed to get judgment for %s: %s", tid, e)
                continue

            winner = judgment.get("winner", "tie")
            score_a = judgment.get("score_A", None)
            score_b = judgment.get("score_B", None)
            justification = judgment.get("justification", "")

            wins[winner] = wins.get(winner, 0) + 1
            total += 1

            out_obj = {
                "topic_id": tid,
                "topic": question,
                "run_id_A": rec_a["run_id"],
                "run_id_B": rec_b["run_id"],
                "winner": winner,
                "score_A": score_a,
                "score_B": score_b,
                "justification": justification,
                "judge_model": args.model,
            }
            out_fp.write(json.dumps(out_obj) + "\n")

    logging.info("Done. Judged %d topics.", total)
    logging.info(
        "Wins: A=%d, B=%d, tie=%d",
        wins.get("A", 0),
        wins.get("B", 0),
        wins.get("tie", 0),
    )


if __name__ == "__main__":
    main()
