#!/usr/bin/env bash
# Re-measure v11 with the weights that were actually evaluated (docs/RELEASE_FIX.md).
# The release check found the Hugging Face main weights differ from v11 rebuilt from its adapters
# (v6 + v8 + v9 + v11), which reproduces the model card. This re-runs, with the rebuilt v11:
#   the unseen-mechanism benchmark, the probe hazards, and the 4B and 9B critics on top of it.
# Needs checkpoints/v11_chain (made by run_strong_critic.sh's release check). Fits a 24 GB GPU.
#
#   bash scripts/rerun_v11_chain.sh 2>&1 | tee -a v11_chain.log
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
M=checkpoints/v11_chain
O=results/v11_chain
mkdir -p $O/preds
[ -f $M/config.json ] || { echo "no $M: run scripts/run_strong_critic.sh first (its release check builds it)"; exit 1; }
for s in v4val probe_val novel probe_test heldout adversarial; do
  [ -f $O/preds/v11_$s.jsonl ] || { python scripts/predict.py --model $M --data critic_inputs/$s.jsonl --out $O/preds/v11_$s.jsonl; sleep 15; }
done
PREDS_DIR=$O/preds R=$O SKIP_RELEASE=1 CRITIC_TAGS="q4 q9" ZIP=results_v11_chain.zip bash scripts/run_strong_critic.sh
