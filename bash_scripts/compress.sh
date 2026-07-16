#!/bin/bash
# Unified BraTS compression script
#
# Usage:
#   bash bash_scripts/compress.sh --codec jpeg_ls --input /path/in --output /path/out --level 255
#   bash bash_scripts/compress.sh --codec jpeg2000 --input /path/in --output /path/out --level 100
#   bash bash_scripts/compress.sh --codec jpeg2000 --input /path/in --output /path/out --level "50 100"
#
# SLURM defaults (override via sbatch CLI):
#SBATCH --job-name=wfm_compress
#SBATCH --output=logs/%x_%A.out
#SBATCH --error=logs/%x_%A.err
#SBATCH --time=24:00:00
#SBATCH --partition=universe,asteroids
#SBATCH --cpus-per-task=16
#SBATCH --mem=40GB
#SBATCH --exclude=deinosuchus
#SBATCH --mail-user=mykhailo.riabets@tum.de
#SBATCH --mail-type=ALL

set -euo pipefail

# ─── Defaults ─────────────────────────────────────────────────────────────────
CODEC=""
INPUT=""
OUTPUT=""
LEVEL=""

usage() {
  cat <<EOF
Unified BraTS compression script.

Options:
  --codec   jpeg_ls | jpeg2000  [required]
  --input   input directory     [required]
  --output  output directory    [required]
  --level   near-lossless value (jpeg_ls) or compression ratio(s) (jpeg2000)  [required]
            For jpeg2000, multiple values are accepted: --level "50 100"
  --help    show this message
EOF
}

# ─── Argument parsing ─────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case "$1" in
    --codec)  CODEC="$2";  shift 2 ;;
    --input)  INPUT="$2";  shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    --level)  LEVEL="$2";  shift 2 ;;
    --help)   usage; exit 0 ;;
    *) echo "Unknown option: $1"; usage; exit 1 ;;
  esac
done

# ─── Validate ─────────────────────────────────────────────────────────────────
for flag in CODEC INPUT OUTPUT LEVEL; do
  if [[ -z "${!flag}" ]]; then
    echo "Error: --${flag,,} is required"
    usage; exit 1
  fi
done

mkdir -p logs

# ─── Environment ──────────────────────────────────────────────────────────────
source "$(conda info --base)/etc/profile.d/conda.sh"
export MKL_INTERFACE_LAYER=LP64
conda activate MRIComp4Flow

echo "========================================="
echo "  BraTS Compression"
echo "  codec:  $CODEC"
echo "  input:  $INPUT"
echo "  output: $OUTPUT"
echo "  level:  $LEVEL"
echo "========================================="

# ─── Run ──────────────────────────────────────────────────────────────────────
case "$CODEC" in
  jpeg_ls|jls)
    python ./utils/compress_brats_jpgLS.py \
      -i "$INPUT" \
      -o "$OUTPUT" \
      -n $LEVEL
    ;;
  jpeg2000|j2k)
    python ./utils/compress_brats_j2k.py \
      -i "$INPUT" \
      -o "$OUTPUT" \
      -r $LEVEL
    ;;
  *)
    echo "Error: unknown codec '$CODEC'. Choose from: jpeg_ls, jpeg2000"
    exit 1
    ;;
esac

echo "Compression finished."
