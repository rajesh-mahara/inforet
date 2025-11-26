#!/usr/bin/env python3
import argparse
import json

import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend (no Tk needed)

import matplotlib.pyplot as plt
from collections import Counter
import statistics as st


def read_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def main():
    ap = argparse.ArgumentParser(description="Plot LLM-as-a-Judge results.")
    ap.add_argument("--judgments", required=True)
    args = ap.parse_args()

    data = read_jsonl(args.judgments)

    winners = [d["winner"] for d in data]
    scores_A = [d["score_A"] for d in data]
    scores_B = [d["score_B"] for d in data]
    margins = [a - b for a, b in zip(scores_A, scores_B)]

    runA_name = data[0]["run_id_A"]
    runB_name = data[0]["run_id_B"]

    # ---------- Plot 1: Win Counts ----------
    win_counts = Counter(winners)

    runA_name = data[0]["run_id_A"]
    runB_name = data[0]["run_id_B"]

    labels = [runA_name, runB_name, "Tie"]
    values = [
        win_counts.get("A", 0),
        win_counts.get("B", 0),
        win_counts.get("tie", 0)
    ]

    plt.figure(figsize=(8, 5))
    plt.bar(labels, values, color=["#1f77b4", "#ff7f0e", "#2ca02c"])
    plt.title("LLM-as-a-Judge: Win Counts")
    plt.ylabel("# Topics")
    plt.xlabel("Winner")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig("judge_win_counts.png", dpi=200)
    plt.close()


    # ---------- Plot 2: Score Distributions ----------
    plt.figure(figsize=(8, 5))
    plt.hist(scores_A, bins=10, alpha=0.6, label=f"{runA_name}")
    plt.hist(scores_B, bins=10, alpha=0.6, label=f"{runB_name}")
    plt.title("Score Distribution per System")
    plt.xlabel("Score (0–5)")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig("judge_score_distributions.png", dpi=200)
    plt.close()

    # ---------- Plot 3: Margin Histogram ----------
    plt.figure(figsize=(8, 5))
    plt.hist(margins, bins=15, alpha=0.8)
    plt.title("Score Margin Distribution (A - B)")
    plt.xlabel("Margin (score_A - score_B)")
    plt.ylabel("Frequency")
    plt.axvline(0, linestyle="--")
    plt.tight_layout()
    plt.savefig("judge_margin_hist.png", dpi=200)
    plt.close()

    print("Plots saved:")
    print("  judge_win_counts.png")
    print("  judge_score_distributions.png")
    print("  judge_margin_hist.png")
    print("  judge_margin_violin.png")


if __name__ == "__main__":
    main()
