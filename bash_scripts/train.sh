#!/bin/bash
#
# Usage (local):
#   bash bash_scripts/train.sh --codec jpeg_ls --level 5 --data_dir /path/to/data
#
# Usage (SLURM — override directives with sbatch flags):
#   sbatch --job-name=train_jpeg_ls_5 --time=48:00:00 \
#     bash_scripts/train.sh --codec jpeg_ls --level 5 --data_dir /path/to/data
#
# SLURM defaults (override via sbatch CLI):
#SBATCH --job-name=wfm_train
#SBATCH --output=logs/%x_%A.out
#SBATCH --error=logs/%x_%A.err
#SBATCH --time=48:00:00
#SBATCH --partition=universe,asteroids
#SBATCH --gres=gpu:1,gpumem:80G
#SBATCH --cpus-per-task=10
#SBATCH --mem=64GB
#SBATCH --exclude=deinosuchus
#SBATCH --mail-user=mykhailo.riabets@tum.de
#SBATCH --mail-type=ALL
#SBATCH --qos=master-queuesave

set -euo pipefail

# ─── Defaults ────────────────────────────────────────────────────────────────
CODEC="nifti"          # nifti | jpeg2000 | jpeg_ls
LEVEL=""               # compression level: ratio for jpeg2000, near-value for jpeg_ls
DATA_DIR=""
CHECKPOINT_DIR=""
SAMPLES_DIR=""
TENSORBOARD_PATH=""
BATCH_SIZE=2
MAX_ITERATIONS=50000
CONTR="all"
LR="1e-5"
SAVE_INTERVAL=10000
LOG_INTERVAL=100
USE_TENSORBOARD=False
RESUME=false           # auto-resume from latest checkpoint in CHECKPOINT_DIR

# wandb settings (can be left empty to use defaults or set via env vars)
WANDB_ENTITY=""
WANDB_PROJECT=""
# Disable wandb (set to True to turn off wandb initialization)
DISABLE_WANDB=False

usage() {
  cat <<EOF
Unified WFM training script.

Options:
  --codec           nifti | jpeg2000 | jpeg_ls  (default: nifti)
  --level           compression level (ratio for jpeg2000, near-value for jpeg_ls)
  --data_dir        path to training data  [required]
  --checkpoint_dir  where to save checkpoints (default: ./runs/<codec>[_<level>]/checkpoints)
  --samples_dir     where to save sample images (default: ./runs/<codec>[_<level>]/samples)
  --tensorboard_path tensorboard log dir (default: ./runs/<codec>[_<level>])
  --batch_size      (default: 2)
  --max_iterations  (default: 50000)
  --contr           all | t1n | t1c | t2w | t2f  (default: all)
  --lr              learning rate  (default: 1e-5)
  --save_interval   (default: 10000)
  --log_interval    (default: 100)
  --use_tensorboard True | False  (default: False)
  --wandb_entity    wandb entity name (optional)
  --wandb_project   wandb project name (optional)
  --disable_wandb   disable wandb logging entirely
  --resume          auto-resume from latest checkpoint in CHECKPOINT_DIR
  --help            show this message
EOF
}

# ─── Argument parsing ─────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case "$1" in
    --codec)            CODEC="$2";            shift 2 ;;
    --level)            LEVEL="$2";            shift 2 ;;
    --data_dir)         DATA_DIR="$2";         shift 2 ;;
    --checkpoint_dir)   CHECKPOINT_DIR="$2";   shift 2 ;;
    --samples_dir)      SAMPLES_DIR="$2";      shift 2 ;;
    --tensorboard_path) TENSORBOARD_PATH="$2"; shift 2 ;;
    --batch_size)       BATCH_SIZE="$2";       shift 2 ;;
    --max_iterations)   MAX_ITERATIONS="$2";   shift 2 ;;
    --contr)            CONTR="$2";            shift 2 ;;
    --lr)               LR="$2";               shift 2 ;;
    --save_interval)    SAVE_INTERVAL="$2";    shift 2 ;;
    --log_interval)     LOG_INTERVAL="$2";     shift 2 ;;
    --use_tensorboard)  USE_TENSORBOARD="$2";  shift 2 ;;
    --wandb_entity)     WANDB_ENTITY="$2";     shift 2 ;;
    --wandb_project)    WANDB_PROJECT="$2";    shift 2 ;;
    --disable_wandb)    DISABLE_WANDB=True;     shift ;;
    --resume)           RESUME=true;           shift ;;
    --help)             usage; exit 0 ;;
    *) echo "Unknown option: $1"; usage; exit 1 ;;
  esac
done

# ─── Validate ─────────────────────────────────────────────────────────────────
if [[ -z "$DATA_DIR" ]]; then
  echo "Error: --data_dir is required"
  usage; exit 1
fi

case "$CODEC" in
  nifti|nii)        LOADER_TYPE="nifti" ;;
  jpeg2000|j2k)     LOADER_TYPE="jpeg2000" ;;
  jpeg_ls|jls)      LOADER_TYPE="jpeg_ls" ;;
  *) echo "Error: unknown codec '$CODEC'. Choose from: nifti, jpeg2000, jpeg_ls"; exit 1 ;;
esac

# ─── Derive paths from codec+level if not provided ────────────────────────────
RUN_SUFFIX="${CODEC}${LEVEL:+_${LEVEL}}"
[[ -z "$CHECKPOINT_DIR"   ]] && CHECKPOINT_DIR="./runs/${RUN_SUFFIX}/checkpoints"
[[ -z "$SAMPLES_DIR"      ]] && SAMPLES_DIR="./runs/${RUN_SUFFIX}/samples"
[[ -z "$TENSORBOARD_PATH" ]] && TENSORBOARD_PATH="./runs/${RUN_SUFFIX}"

echo "========================================="
echo "  WFM Training"
echo "  codec:          $CODEC  (loader: $LOADER_TYPE)"
[[ -n "$LEVEL" ]] && echo "  level:          $LEVEL"
echo "  data_dir:       $DATA_DIR"
echo "  checkpoint_dir: $CHECKPOINT_DIR"
echo "  samples_dir:    $SAMPLES_DIR"
echo "  batch_size:     $BATCH_SIZE"
echo "  max_iterations: $MAX_ITERATIONS"
echo "  contr:          $CONTR"
echo "  lr:             $LR"
echo "========================================="

# ─── Environment setup ────────────────────────────────────────────────────────
mkdir -p logs

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate MRIComp4Flow

# ─── Auto-resume ──────────────────────────────────────────────────────────────
RESUME_ARGS=""
if [[ "$RESUME" == true ]]; then
  LATEST_CKPT=$(ls -t "${CHECKPOINT_DIR}"/wfm_unified_*.pt 2>/dev/null | grep -v "best" | head -1 || true)
  if [[ -z "$LATEST_CKPT" ]]; then
    echo "No checkpoint found in ${CHECKPOINT_DIR}, starting from scratch"
  else
    STEP=$(basename "$LATEST_CKPT" | grep -o '[0-9]\{6\}' | sed 's/^0*//')
    if [[ -n "$STEP" ]]; then
      echo "Resuming from: $LATEST_CKPT (step $STEP)"
      RESUME_ARGS="--resume_checkpoint ${LATEST_CKPT} --resume_step ${STEP}"
    else
      echo "Could not parse step from checkpoint filename, starting from scratch"
    fi
  fi
fi

# ─── Train ────────────────────────────────────────────────────────────────────
python scripts/train_wfm.py \
  --loader_type     "$LOADER_TYPE" \
  --data_dir        "$DATA_DIR" \
  --batch_size      "$BATCH_SIZE" \
  --max_iterations  "$MAX_ITERATIONS" \
  --contr           "$CONTR" \
  --lr              "$LR" \
  --save_interval   "$SAVE_INTERVAL" \
  --log_interval    "$LOG_INTERVAL" \
  --use_tensorboard "$USE_TENSORBOARD" \
  --tensorboard_path "$TENSORBOARD_PATH" \
  --samples_dir     "$SAMPLES_DIR" \
  --checkpoint_dir  "$CHECKPOINT_DIR" \
  --script_path     "$0" \
  --wandb_entity    "$WANDB_ENTITY" \
  --wandb_project   "$WANDB_PROJECT" \
  --disable_wandb   "$DISABLE_WANDB" \
  $RESUME_ARGS
