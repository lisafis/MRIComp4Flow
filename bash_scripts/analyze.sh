#!/bin/bash
# Unified WFM analysis / metrics script
#
# Usage:
#   bash bash_scripts/analyze.sh --task evaluate --pred_dir /path/results [--use_mask]
#   bash bash_scripts/analyze.sh --task psnr --method_dirs "./JPEG_LS ./JPEG2000" --original ./original
#   bash bash_scripts/analyze.sh --task quantify --original_dir /orig --compressed_dir /comp --codec j2k --levels "50 100"
#   bash bash_scripts/analyze.sh --task size
#
# SLURM defaults (override via sbatch CLI):
#SBATCH --job-name=wfm_analyze
#SBATCH --output=logs/%x_%A.out
#SBATCH --error=logs/%x_%A.err
#SBATCH --time=02:00:00
#SBATCH --partition=universe,asteroids
#SBATCH --cpus-per-task=16
#SBATCH --mem=32GB
#SBATCH --mail-user=mykhailo.riabets@tum.de
#SBATCH --mail-type=ALL
#SBATCH --qos=master-queuesave

set -euo pipefail

# ─── Defaults ─────────────────────────────────────────────────────────────────
TASK=""
# size
DATA_DIR=""
# evaluate
PRED_DIR=""
USE_MASK=false
OUTPUT_PREFIX="metrics"
# psnr
METHOD_DIRS=""
ORIGINAL=""
PSNR_OUTPUT="./slice_psnr.csv"
# quantify
ORIGINAL_DIR=""
COMPRESSED_DIR=""
CODEC="j2k"
LEVELS="50 100"
NUM_PATIENTS=300
WORKERS=16
QUANTIFY_OUTPUT="compression_fidelity.csv"

usage() {
  cat <<EOF
Unified WFM analysis / metrics script.

  --task evaluate         Evaluate model predictions per modality
    --pred_dir            path to predicted NIfTI outputs  [required]
    --use_mask            apply brain mask during evaluation
    --output_prefix       prefix for per-modality output files (default: metrics)

  --task psnr             Measure per-slice PSNR across compression methods
    --method_dirs         space-separated paths to method dirs  [required]
    --original            path to original data directory  [required]
    --output              output CSV path (default: ./slice_psnr.csv)

  --task quantify         Quantify compression fidelity (PSNR / SSIM)
    --original_dir        path to original data  [required]
    --compressed_dir      path to compressed data  [required]
    --codec               j2k | jls  (default: j2k)
    --levels              space-separated compression levels (default: "50 100")
    --num_patients        number of patients to process (default: 300)
    --workers             parallel workers (default: 16)
    --output              output CSV path (default: compression_fidelity.csv)

  --task size             Calculate dataset size on disk
    --data_dir            path to root directory with per-patient subdirectories  [required]

  --help                  show this message
EOF
}

# ─── Argument parsing ─────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case "$1" in
    --task)           TASK="$2";            shift 2 ;;
    --data_dir)       DATA_DIR="$2";        shift 2 ;;
    --pred_dir)       PRED_DIR="$2";        shift 2 ;;
    --use_mask)       USE_MASK=true;        shift ;;
    --output_prefix)  OUTPUT_PREFIX="$2";   shift 2 ;;
    --method_dirs)    METHOD_DIRS="$2";     shift 2 ;;
    --original)       ORIGINAL="$2";        shift 2 ;;
    --original_dir)   ORIGINAL_DIR="$2";    shift 2 ;;
    --compressed_dir) COMPRESSED_DIR="$2";  shift 2 ;;
    --codec)          CODEC="$2";           shift 2 ;;
    --levels)         LEVELS="$2";          shift 2 ;;
    --num_patients)   NUM_PATIENTS="$2";    shift 2 ;;
    --workers)        WORKERS="$2";         shift 2 ;;
    --output)         PSNR_OUTPUT="$2"; QUANTIFY_OUTPUT="$2"; shift 2 ;;
    --help)           usage; exit 0 ;;
    *) echo "Unknown option: $1"; usage; exit 1 ;;
  esac
done

if [[ -z "$TASK" ]]; then
  echo "Error: --task is required"
  usage; exit 1
fi

mkdir -p logs

# ─── Environment ──────────────────────────────────────────────────────────────
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate MRIComp4Flow

# ─── Dispatch ─────────────────────────────────────────────────────────────────
case "$TASK" in
  evaluate)
    if [[ -z "$PRED_DIR" ]]; then
      echo "Error: --pred_dir is required for --task evaluate"
      exit 1
    fi
    local_mask_flag=""
    [[ "$USE_MASK" == true ]] && local_mask_flag="--use_mask"
    echo "Evaluating predictions in $PRED_DIR ..."
    for CONTR in t1n t1c t2w t2f; do
      python ./scripts/evaluate.py \
        --pred_dir "$PRED_DIR" \
        --contr    "$CONTR" \
        --output   "${OUTPUT_PREFIX}_${CONTR}.txt" \
        $local_mask_flag
    done
    echo "Evaluation finished."
    ;;

  psnr)
    if [[ -z "$METHOD_DIRS" || -z "$ORIGINAL" ]]; then
      echo "Error: --method_dirs and --original are required for --task psnr"
      exit 1
    fi
    echo "Measuring per-slice PSNR..."
    # shellcheck disable=SC2086
    python ./scripts/measure_slice_psnr.py \
      --method_dirs $METHOD_DIRS \
      --original    "$ORIGINAL" \
      --output      "$PSNR_OUTPUT"
    echo "PSNR results saved to $PSNR_OUTPUT"
    ;;

  quantify)
    if [[ -z "$ORIGINAL_DIR" || -z "$COMPRESSED_DIR" ]]; then
      echo "Error: --original_dir and --compressed_dir are required for --task quantify"
      exit 1
    fi
    # Keep BLAS/OpenMP single-threaded so worker processes don't oversubscribe cores
    export OMP_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    echo "Quantifying compression fidelity (codec=$CODEC, levels=$LEVELS)..."
    # shellcheck disable=SC2086
    python scripts/quantify_compression.py \
      --original_dir   "$ORIGINAL_DIR" \
      --compressed_dir "$COMPRESSED_DIR" \
      --codec          "$CODEC" \
      --levels         $LEVELS \
      --num_patients   "$NUM_PATIENTS" \
      --workers        "$WORKERS" \
      --output         "$QUANTIFY_OUTPUT"
    echo "Quantification results saved to $QUANTIFY_OUTPUT"
    ;;

  size)
    if [[ -z "$DATA_DIR" ]]; then
      echo "Error: --data_dir is required for --task size"
      exit 1
    fi
    echo "Calculating dataset sizes in $DATA_DIR ..."
    python scripts/calculate_size.py --data_dir "$DATA_DIR"
    echo "Done."
    ;;

  *)
    echo "Error: unknown task '$TASK'. Choose from: evaluate, psnr, quantify, size"
    exit 1
    ;;
esac
