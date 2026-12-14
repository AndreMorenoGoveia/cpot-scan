#!/usr/bin/env bash
# Public checkpoints, tokenizer and datasets for experiments/ptq_mamba2.py (about 6 GB).
set -euo pipefail
D="${CPOT_DATA:-data}/ptq"
for m in 130m 370m 780m 1.3b; do
  huggingface-cli download "state-spaces/mamba2-$m" config.json pytorch_model.bin --local-dir "$D/mamba2-$m"
done
huggingface-cli download EleutherAI/gpt-neox-20b tokenizer.json --local-dir "$D/tok"
huggingface-cli download Salesforce/wikitext --repo-type dataset --include "wikitext-2-raw-v1/*" --local-dir "$D"
huggingface-cli download EleutherAI/lambada_openai --repo-type dataset --include "data/lambada_test_en.jsonl" --local-dir "$D"
