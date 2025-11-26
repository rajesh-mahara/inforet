#!/usr/bin/env python3
import os

import faiss
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

# CONFIG

MODEL_ID = "Snowflake/snowflake-arctic-embed-m-v1.5"

# Official Snowflake-style query prefix for retrieval
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# Where the shard indices + docids live
SHARD_DIR = "shards"
INDEX_PREFIX = "msmarco_flat256"
SHARD_IDS = list(range(60))  # 00..59

# Topics + output run file
TOPICS_PATH = "topics.rag24.test.txt"
RUN_PATH = "runs/arctic_flat_streaming.run"
SYSTEM_NAME = "ArcticFlat"

# Retrieval depths
TOPK_GLOBAL = 3000      # final number of hits per query in the run file
TOPK_PER_SHARD = 3000   # must be >= TOPK_GLOBAL for correctness


# TOPICS

def read_topics(path: str):
    """
    Read topics from a file where each line is:
      qid<TAB>query
    or
      qid<SPACE>query

    Returns list of (qid, text).
    """
    topics = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if "\t" in line:
                qid, text = line.split("\t", 1)
            else:
                parts = line.split(" ", 1)
                if len(parts) != 2:
                    continue
                qid, text = parts

            topics.append((qid, text))

    print(f"Read {len(topics)} topics from {path}")
    return topics


# MODEL / ENCODING

def load_model():
    """
    Load ArcticEmbed-M in a way that exposes the last_hidden_state
    (no pooling layer). We'll use CLS token as the embedding.
    """
    print("Loading tokenizer and model (ArcticEmbed-M v1.5)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID, add_pooling_layer=False)
    model.eval()
    return tokenizer, model


def embed_queries(texts, tokenizer, model):
    """
    Embed a list of query texts using official Arctic guidance:

      - Add retrieval prefix (QUERY_PREFIX)
      - Encode with tokenizer (batch)
      - Use CLS token embedding (position 0) from last_hidden_state
      - 768-dim -> truncate to 256 dims (Matryoshka)
      - L2-normalize for cosine-sim via inner product

    Returns: numpy array of shape (N, 256), C-contiguous.
    """
    device = torch.device("cpu")

    # Add prefix to all queries
    prefixed = [QUERY_PREFIX + t for t in texts]
    print(f"Encoding {len(prefixed)} queries with Arctic CLS embeddings...")

    enc = tokenizer(
        prefixed,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )

    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        outputs = model(**enc)
        # CLS token at position 0: shape (N, 768)
        cls_embeddings = outputs.last_hidden_state[:, 0, :]

    qvecs = cls_embeddings.cpu().numpy().astype("float32")   # (N, 768)

    # use first 256 dims (to match our existing FAISS index)
    qvecs = qvecs[:, :256]                                   # (N, 256)

    # Ensure C-contiguous because it complains otherwise
    qvecs = np.ascontiguousarray(qvecs, dtype="float32")

    # L2-normalize for cosine similarity with IndexFlatIP
    faiss.normalize_L2(qvecs)

    print(f"Query embeddings shape: {qvecs.shape}")
    return qvecs


# MAIN

def main():
    os.makedirs(os.path.dirname(RUN_PATH), exist_ok=True)

    # 1) Read topics
    topics = read_topics(TOPICS_PATH)
    qids = [qid for (qid, _) in topics]
    texts = [txt for (_, txt) in topics]
    num_queries = len(qids)

    # 2) Load model and embed all queries once
    tokenizer, model = load_model()
    qvecs = embed_queries(texts, tokenizer, model)  # (N, 256)

    # 3) For each query, maintain list of candidate (score, docid)
    candidates = {qid: [] for qid in qids}

    # 4) Stream over shards (outer loop = shards, inner loop = all queries)
    for sid in SHARD_IDS:
        idx_path = os.path.join(SHARD_DIR, f"{INDEX_PREFIX}_shard{sid:02d}.index")
        doc_path = os.path.join(SHARD_DIR, f"{INDEX_PREFIX}_shard{sid:02d}_docids.npy")

        print("\n" + "=" * 80)
        print(f"[Shard {sid:02d}] Loading index: {idx_path}")
        index = faiss.read_index(idx_path)
        print(f"  index.ntotal = {index.ntotal}")

        print(f"[Shard {sid:02d}] Loading docids: {doc_path}")
        docids = np.load(doc_path, allow_pickle=True)
        print(f"  docids = {len(docids)}")

        # 5) Search all queries on this shard
        print(f"[Shard {sid:02d}] Searching {num_queries} queries with k={TOPK_PER_SHARD}...")
        D, I = index.search(qvecs, TOPK_PER_SHARD)   # shapes: (N, TOPK_PER_SHARD)

        for qi in range(num_queries):
            qid = qids[qi]
            for k in range(TOPK_PER_SHARD):
                local_idx = I[qi, k]
                score = D[qi, k]
                if local_idx < 0:
                    continue
                doc_id = docids[local_idx]
                candidates[qid].append((float(score), doc_id))

        # Free shard memory 
        del index
        del docids

    # 6) Write TREC run file with global top-K per query
    print("\nWriting TREC run file...")
    with open(RUN_PATH, "w", encoding="utf-8") as fout:
        for qid in qids:
            cand_list = candidates[qid]
            # sort by score descendin
            cand_list.sort(key=lambda x: x[0], reverse=True)
            top = cand_list[:TOPK_GLOBAL]
            for rank, (score, doc_id) in enumerate(top, start=1):
                fout.write(f"{qid} Q0 {doc_id} {rank} {score:.6f} {SYSTEM_NAME}\n")

    print(f"Done. Run file written to: {RUN_PATH}")


if __name__ == "__main__":
    main()
