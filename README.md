# TREC RAG 2025

TREC RAG (Retrieval-Augmented Generation) Track is a benchmark for evaluating systems that combine retrieval (finding relevant information) and generation (producing answers with LLMs).

It uses the MS MARCO Segment v2.1 dataset and includes three tasks:

(R) Retrieval Task: Retrieve and rank the most relevant text segments for queries.

(AG) Augmented Generation Task: Generate answers using a fixed set of top-k retrieved segments, with attributions.

(RAG) Retrieval-Augmented Generation Task: Generate answers with attributions using participants’ own retrieval and chunking methods, mapped to MS MARCO for evaluation.

The goal is to create a unified benchmark to analyze and compare end-to-end RAG systems.

## Usage (quick)

1. Download the dataset from [RAG](https://trec-rag.github.io/)
2. Download the RAG 2024 UMBRELA qrels: qrels.rag24.test-umbrela-all.txt & RAG 2024 Topics: topics.rag24.test.txt under this [Link](https://trec-rag.github.io/annoucements/umbrela-qrels/)
3. Install dependencies:

   - pip install -r [requirements.txt](requirements.txt)

4. Download the Inverted Index of MS Marco
   To do: Check the baseline notebook to see how

# Baseline Results

| System                    | Model                      | #Params (M) | MAP        | nDCG@10    | Recall@100 | P@10       | Notes                                                                |
| ------------------------- | -------------------------- | ----------- | ---------- | ---------- | ---------- | ---------- | -------------------------------------------------------------------- |
| **BM25 Baseline**         | Anserini BM25 (v0.36.1)    | –           | **0.1302** | **0.3290** | **0.1395** | **0.5379** | First-stage sparse retrieval over MSMARCO V2.1 segmented index       |
| **BM25 + Reranker**       | Cross-Encoder MiniLM-L6-v2 | 33M         | **0.1002** | **0.4239** | **0.1395** | **0.6518** | Re-ranked top-100 BM25 hits using a cross-encoder reranker           |
| **BM25 + RM3**            | Anserini BM25 + RM3        | –           | **0.0957** | **0.3349** | **0.1482** | **0.5442** | Pseudo-relevance feedback (fbDocs = 3, fbTerms = 10, orig = 0.9)     |
| **BM25 + RM3 + Reranker** | Cross-Encoder MiniLM-L6-v2 | 33M         | **0.1184** | **0.4235** | **0.1482** | **0.6491** | Re-ranked top-100 BM25 + RM3 hits using the same cross-encoder model |

> _Evaluated with `trec_eval -c -m ndcg_cut.10 -m recall.100 -m map -m P.10`  
> using official RAG24 UMBRELA qrels (`qrels.rag24.test-umbrela-all.txt`)._

## Dense Retrieval Experiments

This project implemented a full dense-retrieval pipeline using **Snowflake Arctic Embed M v1.5** over the entire MS MARCO V2.1 segmented corpus.

### Pipeline Summary

#### **1. Download Arctic Embeddings (≈620GB HF dataset)**

- Stored locally in parquet shards (60 shards ≈327GB downloaded).
- Each document segment has a 768-dim embedding.

#### **2. Build Full FAISS Index (Shard-Based)**

- Converted all embeddings to 256-dim .
- Build index.

#### **3. Query Encoding and Retrieval**

- Applied Snowflake’s retrieval prefix:  
  _"Represent this sentence for searching relevant passages: "_
- Used CLS token → 768-dim → truncated to 256-dim.
- For each query retrieve top k docs per qery\*\* → sort by cosine similarity.

---

## Dense Retrieval Results

| System                                 | MAP       | nDCG@10   | Recall@100 | P@10      | Notes                       |
| -------------------------------------- | --------- | --------- | ---------- | --------- | --------------------------- |
| **Arctic Dense (CLS + prefix + 256d)** | **0.320** | **0.515** | **0.225**  | **0.760** | Strong dense-only retrieval |

---

## Weighted Fusion: BM25 + Arctic (RRF-Weighted)

We implemented **weighted Reciprocal Rank Fusion**:

\[ RRF(d) = α·RRF*{BM25}(d) + RRF*{Arctic}(d) \]

Using **α = 0.25** (downweight BM25), we observed the strongest results.

### Final Combined Results

| System                           | MAP       | nDCG@10   | Recall@100 | P@10      | Notes                         |
| -------------------------------- | --------- | --------- | ---------- | --------- | ----------------------------- |
| **BM25 + Arctic (Weighted RRF)** | **0.341** | **0.520** | **0.247**  | **0.767** | Best-performing configuration |

This system outperforms BM25 alone and Arctic-alone in both early precision and deep recall.

## Augmented Generation (AG) Evaluation Pipeline

We evaluate two AG systems (LLaMA-3.1-70B and Mistral-Small-3.2) on the **TREC-RAG 2024 RAGgy-dev** set using the organizers’ retrieval and the `nuggetizer` toolkit.

### 1. Input: Retrieval

- We use the official **BM25 + RankZephyr** retrieval results:
  `ragnarok_data/retrieve_results_msmarco-v2.1-doc-segmented.bm25.rank_zephyr_rho.rag24.raggy-dev_top100.jsonl`
- For AG we keep **top-20 segments per query** (as required by the task).

### 2. Answer Generation (AG)

For each topic:

1. Take the query + top-20 segments.
2. Build a **ChatQA-style prompt** listing the 20 passages as `[1] title: text`, …, `[20] …`.
3. Ask the model to output a **JSON array of sentences**
   `[{ "text": "...", "citations": [0, 3, ...] }, …]`
   where `citations` are 0-indexed references into the 20 passages.
4. Wrap this into the official AG JSONL format:

```json
{
  "run_id": "llama3.1_70b",
  "topic_id": "2027497",
  "topic": "...",
  "references": ["msmarco_v2.1_doc_...#..."],
  "response_length": 192,
  "answer": [ { "text": "...", "citations": [0,1] }, ... ]
}
```

5. Run the TREC checker to fix minor format issues:

```bash
python check_trec_rag24_gen.py \
  -f ragnarok_data/topics.rag24.raggy-dev.txt \
  ag_llama31_70b_top20.jsonl
# produces ag_llama31_70b_top20.jsonl.fixed
```

We repeat the same pipeline for **System A** (LLaMA-3.1-70B) and **System B** (Mistral-Small-3.2).

### 3. Nugget Creation (ground-truth facts)

We use [nuggetizer] (https://github.com/castorini/nuggetizer/tree/main) with **gpt-4o-mini** to create atomic “nuggets” of information from the **pooled retrieved segments** (not from our answers):

```bash
python scripts/create_nuggets.py \
  --input_file  ../pool_raggy-dev_top100.jsonl \
  --output_file ../nuggets_raggy-dev.jsonl \
  --model gpt-4o-mini \
  --log_level 1
```

- Input per query: question + up to 100 retrieved segments.
- Output: `nuggets_raggy-dev.jsonl` where each line contains:

  - `query`, `qid`
  - list of nuggets with text + **importance** (`vital` / `okay`).

This step defines the **reference facts** that answers should cover.

### 4. Nugget Assignment (LLM-as-Judge)

For each AG run we then ask `nuggetizer` to judge how well the answer covers each nugget:

```bash
python scripts/assign_nuggets.py \
  --nugget_file ../nuggets_raggy-dev.jsonl \
  --answer_file ../z_AG/ag_llama31_70b_top20.jsonl.fixed \
  --output_file ../assignments_llama31_70b.jsonl \
  --model gpt-4o-mini \
  --log_level 1
```

- `answer_text` is formed by concatenating all answer sentences.
- For every nugget, the judge assigns one of:

  - `support`
  - `partial_support`
  - `not_support`.

We run the same command for the Mistral run to get `assignments_mistral_small32.jsonl`.

### 5. Metrics

Finally we compute nugget-level recall scores:

```bash
python scripts/calculate_metrics.py \
  --input_file ../assignments_llama31_70b.jsonl \
  --output_file ../metrics_llama31_70b.jsonl
```

Metrics (per query and globally for `qid == "all"`):

- **strict_vital_score** – fraction of _vital_ nuggets with **full support**.
- **strict_all_score** – fraction of _all_ nuggets with **full support**.
- **vital_score** – like strict, but partial support counts as 0.5.
- **all_score** – same as above for all nuggets.

For the RAGgy-dev set, our global scores are:

| System                   | strict_vital | strict_all | vital_score | all_score |
| ------------------------ | -----------: | ---------: | ----------: | --------: |
| LLaMA-3.1-70B (AG-A)     |        0.377 |      0.279 |       0.456 |     0.356 |
| Mistral-Small-3.2 (AG-B) |        0.411 |      0.314 |       0.489 |     0.393 |

### 6. Summary Diagram

```text
BM25 + RankZephyr retrieval (top100)
            |
            v
   pool_raggy-dev_top100.jsonl
            |
   +----------------------+
   |  Nuggetizer create   |  (gpt-4o-mini)
   +----------------------+
            |
            v
   nuggets_raggy-dev.jsonl   <-- reference nuggets

Official BM25+RZ top20           AG models (LLaMA3.1-70B, Mistral-small3.2)
        |                                         |
        v                                         v
ragnarok_top100.jsonl  ---->  ag_*_top20.jsonl  --checker-->  ag_*_top20.jsonl.fixed
                                           |
                                           v
                         Nuggetizer assign_nuggets.py (gpt-4o-mini)
                                           |
                                           v
                           assignments_*.jsonl  --> calculate_metrics.py
                                                         |
                                                         v
                                                nugget-level scores
```

Here is a concise, polished section you can paste directly into your README under **LLM-as-a-Judge Evaluation**.

## LLM-as-a-Judge Evaluation (Pairwise AG Comparison)

To complement the nugget-based evaluation, we implemented an **LLM-as-a-Judge** framework that directly compares the _quality of final answers_ generated by two AG systems.

We evaluate:

- **System A** → _Mistral-Small-3.2_
- **System B** → _LLaMA-3.1-70B_

on the same 120 RAGgy-dev topics.

### How It Works

For each topic, we create a judge prompt that contains:

1. **The question**
2. **A shared context block** (up to 20 reference passages retrieved for that topic)
3. **System A’s answer**
4. **System B’s answer**

The judge model (GPT-4.1-mini) is instructed to:

- Evaluate **each answer strictly based on the provided context**
- Score both answers from **0–5**
- Choose a **winner** (A / B / tie)
- Provide a short justification
- Output _pure JSON_ for easy parsing

### Running the Judge

```bash
python llm_judge.py \
  --retrieval ragnarok_data/retrieve_results_...top100.jsonl \
  --ag_a AG/ag_llama31_70b_top20.jsonl.fixed \
  --ag_b AG/ag_mistral_small32_top20.jsonl.fixed \
  --model gpt-4.1-mini \
  --output llm_judgments_llama_vs_mistral_refined.jsonl \
  --log_level 1
```

### Summarizing the Results

```bash
python summarize_judgments.py \
  --judgments llm_judgments_llama_vs_mistral_refined.jsonl
```

### LLM-as-a-Judge Results

Across **120 topics**:

| Metric                     | Value          |
| -------------------------- | -------------- |
| **Mistral-small 3.2 wins** | **42**         |
| **LLaMA-3.1 70B wins**     | **27**         |
| **Ties**                   | **51**         |
| Win rate A (Mistral)       | 35.0%          |
| Win rate B (LLaMA)         | 22.5%          |
| Tie rate                   | 42.5%          |
| Avg score A                | 4.383 ± 0.985  |
| Avg score B                | 4.217 ± 0.905  |
| Avg score margin (A–B)     | +0.167 ± 1.404 |

### Final Verdict

**Mistral-Small-3.2 is preferred more often than LLaMA-3.1-70B**, winning 42 vs. 27 topics, with 51 ties.
This agrees with the Nuggetizer evaluation, suggesting Mistral’s answers are more consistently grounded and complete relative to the provided context.

---

# Full RAG System

After evaluating retrieval and answer generation (AG) separately, we built our **final RAG system** by combining:

- **Best retrieval system** → **BM25 + Arctic (Weighted RRF)**
- **Best AG model** (from Nuggetizer + LLM-as-a-Judge results) → **Mistral-Small-3.2**

This forms our **full RAG pipeline**, where the system retrieves its own evidence and generates attributed answers based on that evidence.

### **Evaluation: Nuggetizer over Our Own Retrieved Evidence**

To score the end-to-end RAG system, we:

1. **Created nuggets** from the top-100 retrieved segments (our RRF retrieval).
2. **Generated answers** using Mistral-Small-3.2 on the top-20 RRF segments.
3. **Assigned nuggets** to answers to measure factual grounding and coverage.

### **Final RAG Scores (Our System)**

| Metric                 | Score      |
| ---------------------- | ---------- |
| **strict_vital_score** | **0.4535** |
| **strict_all_score**   | **0.4007** |
| **vital_score**        | **0.5918** |
| **all_score**          | **0.5291** |

## Example: How Our Full RAG System Answers a Real Query

**Query:** _“Can someone become lactose intolerant over a period of time?”_

### Generated Answer (Mistral-Small-3.2)

The model produces the following structured, citation-aware output:

```
1. Lactose intolerance can develop at any age, including adulthood.        [15,17]
2. It is possible to become lactose intolerant suddenly due to conditions. [16,18]
3. Symptoms include bloating, cramps, diarrhea, gas, and nausea.           [16,18]
4. Injury, illness, medication, or surgery may trigger the condition.      [19]
5. A hydrogen breath test can help diagnose it.                            [14,19]
6. Temporary intolerance may appear after antibiotics or diarrhea.         [19]
7. Hard cheeses and yogurt are easier to digest.                           [13]
8. Lactase enzyme levels can decline with age.                             [12,17]
9. ~65% of people show lactase decline after infancy.                      [12]
```

When we run Nuggetizer on this topic and get these metrics:

| Metric                 | Score    |
| ---------------------- | -------- |
| **strict_vital_score** | **0.5**  |
| **strict_all_score**   | **0.35** |
| **vital_score**        | **0.65** |
| **all_score**          | **0.52** |
