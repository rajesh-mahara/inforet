#!/usr/bin/env python3
"""
summarize_judgments.py

Summarize LLM-as-a-judge pairwise judgments between two AG runs.

Input: a JSONL file where each line looks like:
{
  "topic_id": "...",
  "topic": "...",
  "run_id_A": "...",
  "run_id_B": "...",
  "winner": "A" | "B" | "tie",
  "score_A": int,
  "score_B": int,
  "justification": "...",
  "judge_model": "..."
}
"""

import argparse
import json
import statistics as st
from typing import List, Dict, Any


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


def main():
    parser = argparse.ArgumentParser(
        description="Summarize LLM-as-a-judge pairwise judgments."
    )
    parser.add_argument(
        "--judgments",
        type=str,
        default="llm_judgments_llama_vs_mistral_refined.jsonl",
        help="Path to judgments JSONL file",
    )
    args = parser.parse_args()

    judgments = read_jsonl(args.judgments)
    if not judgments:
        print("No judgments found in file:", args.judgments)
        return

    N = len(judgments)

    # Get run IDs from the first record
    first = judgments[0]
    run_id_A = first.get("run_id_A", "System_A")
    run_id_B = first.get("run_id_B", "System_B")

    # Optional pretty-name mapping for report
    label_map = {
        "mistral-small3.2_latest": "Mistral-small 3.2",
        "mistral-small3.2:latest": "Mistral-small 3.2",
        "llama3.1_70b": "Llama-3.1 70B",
        "llama3.1:70b": "Llama-3.1 70B",
    }
    runA_name = label_map.get(run_id_A, run_id_A)
    runB_name = label_map.get(run_id_B, run_id_B)

    # Basic counts
    A_wins = sum(1 for j in judgments if j.get("winner") == "A")
    B_wins = sum(1 for j in judgments if j.get("winner") == "B")
    ties = sum(1 for j in judgments if j.get("winner") == "tie")

    # Scores & margins (ignore entries without numeric scores)
    scores_A = [
        j["score_A"]
        for j in judgments
        if isinstance(j.get("score_A"), (int, float))
    ]
    scores_B = [
        j["score_B"]
        for j in judgments
        if isinstance(j.get("score_B"), (int, float))
    ]
    margins = [
        j["score_A"] - j["score_B"]
        for j in judgments
        if isinstance(j.get("score_A"), (int, float))
        and isinstance(j.get("score_B"), (int, float))
    ]

    print(f"Total topics judged: {N}\n")

    print(f"Wins A ({runA_name}): {A_wins}")
    print(f"Wins B ({runB_name}): {B_wins}")
    print(f"Ties               : {ties}\n")

    print(f"Win rate A ({runA_name}): {A_wins / N:.3f}")
    print(f"Win rate B ({runB_name}): {B_wins / N:.3f}")
    print(f"Tie rate              : {ties / N:.3f}\n")

    if scores_A:
        print(
            f"Avg score A ({runA_name}): "
            f"{st.mean(scores_A):.3f} ± {st.pstdev(scores_A):.3f}"
        )
    else:
        print(f"Avg score A ({runA_name}): N/A")

    if scores_B:
        print(
            f"Avg score B ({runB_name}): "
            f"{st.mean(scores_B):.3f} ± {st.pstdev(scores_B):.3f}"
        )
    else:
        print(f"Avg score B ({runB_name}): N/A")

    if margins:
        print(
            f"Avg margin (A - B)     : "
            f"{st.mean(margins):.3f} ± {st.pstdev(margins):.3f}"
        )
    else:
        print("Avg margin (A - B)     : N/A")

    # Decide "winner" model
    if A_wins > B_wins:
        overall_winner = runA_name
    elif B_wins > A_wins:
        overall_winner = runB_name
    else:
        overall_winner = "Tie"

    print("\n====================")
    print(" FINAL WINNER ")
    print("====================")
    print(f"Winner model: {overall_winner}")
    print(f"{runA_name} wins: {A_wins}")
    print(f"{runB_name} wins: {B_wins}")
    print(f"Ties: {ties}")
    print("====================")


if __name__ == "__main__":
    main()
