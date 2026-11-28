#!/usr/bin/env bash
# Evaluation demo for an existing RIG-Bench generation run.
#
# Prerequisites:
#   pip install -r requirements.txt
#   python -m pip install -U huggingface_hub
#   export GEMINI_API_KEY=<your key>   # required for step 3 (LLM judge)
#
# Step 1 (generation) must be run separately with your own model adapter.
# Steps 2 and 3 can then be run on its outputs.
#
# Usage:
#   RUN_NAME=my_run bash scripts/run_demo.sh

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

RUN_NAME="${RUN_NAME:-my_run}"

echo "=== Step 0: Download dataset ==="
if [[ ! -f data/RIG-Bench/samples.jsonl ]]; then
    hf download Abbyyyt/RIG-Bench \
        --repo-type dataset \
        --local-dir data/RIG-Bench
else
    echo "  data/RIG-Bench already exists, skipping download."
fi

echo ""
echo "=== Step 1: Generate outputs ==="
echo "  Run your model adapter to populate outputs/${RUN_NAME}/."
echo "  Example:"
echo "    python inference/run_model.py --model <your_model> --run-name ${RUN_NAME}"
echo "  (See inference/run_model.py for the adapter interface.)"
echo ""

if [[ ! -f "outputs/${RUN_NAME}/metadata.jsonl" ]]; then
    echo "  outputs/${RUN_NAME}/metadata.jsonl not found — skipping steps 2 and 3."
    exit 0
fi

echo "=== Step 2: Compute classical metrics ==="
python evaluation/compute_metrics.py \
    --model-run "${RUN_NAME}" \
    --device cpu \
    --no-fid

echo ""
echo "=== Step 3: LLM-as-judge ==="
if [[ -z "${GEMINI_API_KEY:-}" ]]; then
    echo "  GEMINI_API_KEY not set — skipping LLM judge."
    echo "  Set it and re-run:  export GEMINI_API_KEY=<key>"
else
    python evaluation/llm_judge.py \
        --predictions "outputs/${RUN_NAME}/metadata.jsonl" \
        --output      "evaluation/output/${RUN_NAME}/judge_scores.jsonl" \
        --n-runs 3 --workers 2 --skip-existing --verbose
fi

echo ""
echo "=== Done ==="
echo "  Metrics      : evaluation/image_metric_runs/${RUN_NAME}/summary.json"
echo "  Judge scores : evaluation/output/${RUN_NAME}/judge_scores.jsonl"
