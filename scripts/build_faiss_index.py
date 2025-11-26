#!/usr/bin/env python

import os
import glob
import argparse

import faiss
import numpy as np
import pyarrow.parquet as pq


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--parquet-root",
        type=str,
        required=True,
        help="Directory containing *.parquet shards (the corpus dir).",
    )
    ap.add_argument(
        "--output-prefix",
        type=str,
        required=True,
        help="Prefix for output files, e.g. msmarco_flat_1m_256",
    )
    ap.add_argument(
        "--max-docs",
        type=int,
        default=1_000_000,
        help="Maximum number of documents to index.",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=10_000,
        help="How many rows to process per parquet batch.",
    )
    return ap.parse_args()


def main():
    args = parse_args()

    dim_full = 768
    dim = 256  # we truncate to 256D
    max_docs = args.max_docs
    batch_size = args.batch_size

    parquet_files = sorted(glob.glob(os.path.join(args.parquet_root, "*.parquet")))
    if not parquet_files:
        raise RuntimeError(f"No parquet files found under {args.parquet_root}")

    print(f"Found {len(parquet_files)} parquet files.")
    print(f"Target: index up to {max_docs} docs (dim={dim}).")

    # FAISS index
    index = faiss.IndexFlatIP(dim)
    print("IndexFlatIP created.")
    assert index.is_trained

    docids = []
    n_total = 0

    for shard_idx, path in enumerate(parquet_files):
        if n_total >= max_docs:
            break

        print(f"\n=== Processing shard {shard_idx} : {path} ===")
        pf = pq.ParquetFile(path)

        # Stream in batches to control memory
        for batch in pf.iter_batches(columns=["doc_id", "embedding"], batch_size=batch_size):
            if n_total >= max_docs:
                break

            ids_col = batch.column("doc_id").to_pylist()          # list[str]
            emb_col = batch.column("embedding").to_pylist()       # list[...] (nested lists)

            # Convert to numpy
            embs = np.array(emb_col, dtype="float32")

            # Handle possible shapes: (N, 768) or (N, 1, 768)
            if embs.ndim == 3:
                # e.g. (N, 1, 768) -> (N, 768)
                embs = embs.reshape(embs.shape[0], embs.shape[-1])
            elif embs.ndim != 2:
                raise RuntimeError(f"Unexpected embedding shape: {embs.shape}")

            if embs.shape[1] != dim_full:
                raise RuntimeError(f"Expected {dim_full} dims, got {embs.shape[1]}")

            # Truncate to 256D
            embs = embs[:, :dim]  # (N, 256)
            
            # If adding this whole batch would exceed max_docs, cut it
            remaining = max_docs - n_total
            if embs.shape[0] > remaining:
                embs = embs[:remaining]
                ids_col = ids_col[:remaining]
            
            # Ensure C-contiguous float32 (FAISS requirement)
            embs = np.ascontiguousarray(embs, dtype="float32")
            
            # L2 normalize in-place
            faiss.normalize_L2(embs)


            # Add to index
            index.add(embs)
            docids.extend(ids_col)
            n_total += embs.shape[0]

            print(f"  Added {embs.shape[0]} docs from batch, total so far: {n_total}")

            if n_total >= max_docs:
                break

    print(f"\nFinished. Total indexed docs: {n_total}")
    print("Writing index and docids...")

    index_path = f"{args.output_prefix}.index"
    docids_path = f"{args.output_prefix}_docids.npy"

    faiss.write_index(index, index_path)
    np.save(docids_path, np.array(docids, dtype=object))

    print(f"Saved index to   {index_path}")
    print(f"Saved docids to  {docids_path}")


if __name__ == "__main__":
    main()
