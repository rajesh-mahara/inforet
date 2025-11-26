#!/bin/bash
#SBATCH --job-name=faiss_flat_all
#SBATCH --output=logs/faiss_flat_all_%j.out
#SBATCH --error=logs/faiss_flat_all_%j.err
#SBATCH --time=24:00:00
#SBATCH --mem=200G
#SBATCH --cpus-per-task=16
#SBATCH --partition=cpu

set -e
set -x  #echo each command as it runs

cd /pfs/work9/workspace/scratch/ma_eqeli-msmarco

echo "DEBUG: PWD is $(pwd)"
echo "DEBUG: Listing current directory:"
ls

# Activate your existing virtualenv (change the paths as needed)
echo "DEBUG: Activating venv..."
source /pfs/data6/home/ma/ma_ma/ma_eqeli/IR/venv/bin/activate

echo "DEBUG: Python is $(which python)"
python --version

# Make sure FAISS (site package) is on PYTHONPATH
export PYTHONPATH=/pfs/work9/workspace/scratch/ma_eqeli-msmarco/faiss-site:$PYTHONPATH
echo "DEBUG: PYTHONPATH=$PYTHONPATH"

# HF path
export HF_HOME=/pfs/work9/workspace/scratch/ma_eqeli-msmarco/hf-home
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_HUB_CACHE=$HF_HOME/hub

# Point this to the corpus dir containing *.parquet
PARQUET_ROOT=$(ls -d hf-cache/datasets--Snowflake--msmarco-v2.1-snowflake-arctic-embed-m-v1.5/snapshots/*/corpus | head -n 1)

echo "Using PARQUET_ROOT=$PARQUET_ROOT"


python -u build_faiss_index.py \
  --parquet-root "$PARQUET_ROOT" \
  --output-prefix msmarco_flat_all_256 \
  --max-docs 100000000 \
  --batch-size 10000
