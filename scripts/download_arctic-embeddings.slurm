#!/bin/bash
#SBATCH -J dl_arctic_ms
#SBATCH -p cpu
#SBATCH -N 1
#SBATCH -t 04:00:00
#SBATCH --mem=8000
#SBATCH --output=dl_arctic_ms.%j.out

set -e

VENV_PY=/pfs/data6/home/ma/ma_ma/ma_eqeli/IR/venv/bin/python

# Workspace
export WS_DIR=/pfs/work9/workspace/scratch/ma_eqeli-msmarco
mkdir -p $WS_DIR

# ---------------------------------------------
# FIX: redirect ALL temp/cache paths away from /tmp
# ---------------------------------------------
export TMPDIR=$WS_DIR/tmp
mkdir -p $TMPDIR

export HF_HOME=$WS_DIR/hf-home
mkdir -p $HF_HOME

export HF_DATASETS_CACHE=$WS_DIR/hf-cache
export TRANSFORMERS_CACHE=$WS_DIR/hf-cache
export HF_HUB_CACHE=$WS_DIR/hf-cache

mkdir -p "$HF_DATASETS_CACHE"

# Disable HF transfer backend
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_HUB_DOWNLOAD_THREADS=1

# PyArrow temp storage fix
export ARROW_TMP_DIR=$WS_DIR/arrow-tmp
mkdir -p $ARROW_TMP_DIR

echo "Job running on: $(hostname)"
echo "Start time: $(date)"
echo "TMPDIR: $TMPDIR"
echo "HF cache: $HF_DATASETS_CACHE"

$VENV_PY << 'EOF'
from datasets import load_dataset
import os

print("HF cache:", os.environ["HF_DATASETS_CACHE"])
print("TMPDIR:", os.environ["TMPDIR"])

ds = load_dataset(
    "Snowflake/msmarco-v2.1-snowflake-arctic-embed-m-v1.5",
    split="train",
    cache_dir=os.environ["HF_DATASETS_CACHE"],
)

print("Loaded dataset object.")
EOF

echo "Job finished at $(date)"
