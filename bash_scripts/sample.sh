#!/bin/bash
# Unified WFM sampling script
#
# Usage:
#   bash bash_scripts/sample.sh --mode wfm \
#     --data_dir /path/val --model_path /path/model.pt --output_dir /path/out
#
#   bash bash_scripts/sample.sh --mode prior \
#     --data_dir /path/val --output_dir /path/out --evaluate
#
# SLURM defaults (override via sbatch CLI):
#SBATCH --job-name=wfm_sample
#SBATCH --output=logs/%x_%A.out
#SBATCH --error=logs/%x_%A.err
#SBATCH --time=02:00:00
#SBATCH --partition=universe,asteroids
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH --mail-user=mykhailo.riabets@tum.de
#SBATCH --mail-type=ALL
#SBATCH --qos=master-queuesave

set -euo pipefail

# ─── Defaults ─────────────────────────────────────────────────────────────────
MODE=""
DATA_DIR=""
MODEL_PATH=""
OUTPUT_DIR=""
CONTR="all"
SAMPLING_STEPS=1
EVALUATE=false
USE_MASK=false

usage() {
  cat <<EOF
Unified WFM sampling script.

  --mode wfm            Sample using a trained WFM model
    --data_dir          path to validation data    [required]
    --output_dir        path for sampled outputs   [required]
    --model_path        path to model checkpoint   [required]
    --contr             all | t1n | t1c | t2w | t2f  (default: all)
    --sampling_steps    diffusion steps  (default: 1)

  --mode prior          Sample using the prior (source) baseline
    --data_dir          path to validation data    [required]
    --output_dir        path for sampled outputs   [required]

  Shared options:
    --evaluate          run evaluate.py per modality after sampling
    --use_mask          pass --use_mask to evaluate.py
    --help              show this message
EOF
}

# ─── Argument parsing ─────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)           MODE="$2";           shift 2 ;;
    --data_dir)       DATA_DIR="$2";       shift 2 ;;
    --model_path)     MODEL_PATH="$2";     shift 2 ;;
    --output_dir)     OUTPUT_DIR="$2";     shift 2 ;;
    --contr)          CONTR="$2";          shift 2 ;;
    --sampling_steps) SAMPLING_STEPS="$2"; shift 2 ;;
    --evaluate)       EVALUATE=true;       shift ;;
    --use_mask)       USE_MASK=true;       shift ;;
    --help)           usage; exit 0 ;;
    *) echo "Unknown option: $1"; usage; exit 1 ;;
  esac
done

# ─── Validate ─────────────────────────────────────────────────────────────────
for flag in MODE DATA_DIR OUTPUT_DIR; do
  if [[ -z "${!flag}" ]]; then
    echo "Error: --${flag,,} is required"
    usage; exit 1
  fi
done

mkdir -p logs

# ─── Environment ──────────────────────────────────────────────────────────────
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate MRIComp4Flow

# ─── Helper: run evaluate.py per modality ────────────────────────────────────
_run_evaluate() {
  echo "Running evaluation..."
  local mask_flag=""
  [[ "$USE_MASK" == true ]] && mask_flag="--use_mask"
  for C in t1n t1c t2w t2f; do
    python scripts/evaluate.py \
      --pred_dir "$OUTPUT_DIR" \
      --contr    "$C" \
      --output   "metrics_${C}.txt" \
      $mask_flag
  done
  echo "Evaluation finished."
}

# ─── Sample ───────────────────────────────────────────────────────────────────
case "$MODE" in
  wfm)
    if [[ -z "$MODEL_PATH" ]]; then
      echo "Error: --model_path is required for --mode wfm"
      exit 1
    fi
    echo "Sampling with WFM model (contr=$CONTR, steps=$SAMPLING_STEPS)..."
    python scripts/sample_wfm.py \
      --data_dir       "$DATA_DIR" \
      --model_path     "$MODEL_PATH" \
      --output_dir     "$OUTPUT_DIR" \
      --sampling_steps "$SAMPLING_STEPS" \
      --contr          "$CONTR"
    ;;
  prior)
    echo "Sampling with prior baseline..."
    python scripts/sample_source_baseline.py \
      --data_dir   "$DATA_DIR" \
      --output_dir "$OUTPUT_DIR"
    ;;
  *)
    echo "Error: unknown mode '$MODE'. Choose from: wfm, prior"
    exit 1
    ;;
esac

[[ "$EVALUATE" == true ]] && _run_evaluate

echo "Done."
