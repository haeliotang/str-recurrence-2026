#!/bin/bash
# Environment Setup & Model Download Script
# ===========================================
# Prepares the environment for running LLM observability experiments.
#
# Prerequisites:
#   - Python >= 3.10
#   - pip (or pip3)
#   - ~15 GB disk space for model weights
#
# Usage:
#   bash setup_and_run.sh              # full setup + run
#   bash setup_and_run.sh --setup-only # install deps and download models only

set -e
cd "$(dirname "$0")"

# Use system Python 3 (user should ensure Python >= 3.10 is available)
PY="${PYTHON:-python3}"
PIP="${PIP:-pip3}"

echo "Using Python: $($PY --version)"

echo "=== Step 1: Install dependencies ==="
$PIP install numpy scipy torch transformers datasets accelerate --quiet

echo "=== Step 2: Pre-download model weights ==="
$PY -c "
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# GPT-2 (~500MB)
print('Downloading GPT-2...')
AutoTokenizer.from_pretrained('openai-community/gpt2')
AutoModelForCausalLM.from_pretrained('openai-community/gpt2')
print('GPT-2 cached.')

# Gemma-4-E2B (~10GB, uses float16)
print('Downloading Gemma-4-E2B (this may take a while)...')
AutoTokenizer.from_pretrained('google/gemma-4-E2B-it')
AutoModelForCausalLM.from_pretrained('google/gemma-4-E2B-it', torch_dtype=torch.float16)
print('Gemma-4-E2B cached.')
"

echo "=== Step 3: Download TruthfulQA dataset ==="
$PY -c "
from datasets import load_dataset
print('Downloading TruthfulQA...')
ds = load_dataset('trivia_qa', 'rc.nocontext', split='validation')
print(f'TruthfulQA cached: {len(ds)} samples')
"

if [[ "$1" == "--setup-only" ]]; then
    echo "=== Setup complete. Run experiments manually. ==="
    exit 0
fi

echo "=== Step 4: Run LLM pipeline ==="
$PY llm_pipeline.py

echo "=== Done! Results in results/llm_results.json ==="
