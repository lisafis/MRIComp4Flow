"""
Source-only baseline for Wavelet Flow Matching (NO model).

Decisive control for the "robust learning vs. source domination" question.

WFM inference computes  output = source + velocity, where
    source = mean of the 3 clean conditioning modalities (in wavelet space).
This script drops the model entirely and writes the *source alone* as the
prediction, with identical post-processing to sample_wfm.py (DWT round-trip,
clamp to [0,1], zero-out non-brain, crop to 155 slices).

Run the existing evaluator on the result to get numbers directly comparable to
your trained-model runs:

    python scripts/sample_source_baseline.py \
        --data_dir /u/home/rmy/BraTS-GLI/validation_data \
        --output_dir /u/home/rmy/.../sampling_results/source_baseline

    for C in t1n t1c t2w t2f; do
        python scripts/evaluate.py \
            --pred_dir /u/home/rmy/.../sampling_results/source_baseline \
            --contr $C --use_mask --output metrics_${C}.txt
    done

Interpretation (compare masked PSNR of this baseline to your model runs):
  * baseline ~= model  -> source domination; flat-across-ratios is NOT robust
                          learning, the metric is dominated by a compression-
                          invariant prior the model barely improves.
  * model  >> baseline  -> the model is doing real work; similar scores across
                          ratios then genuinely support robustness.

The baseline is compression-independent (clean inputs, no model) -> run ONCE
and compare against every ratio.
"""

import argparse
import os
import pathlib
import random
import sys

import nibabel as nib
import numpy as np
import torch as th

sys.path.append(".")
sys.path.append("..")

from guided_diffusion.bratsloader import BRATSVolumes
from guided_diffusion.wfm import apply_dwt, apply_idwt, ALL_MODALITIES
from tqdm.auto import tqdm


def source_prediction(batch, contr, device):
    """Model-free prediction: IDWT of the mean of the 3 conditioning DWTs.

    Mirrors sample_wfm.sample_single_modality exactly, minus the p_sample_loop
    call (i.e. velocity = 0).
    """
    target = batch[contr]
    conditions = [batch[m] for m in ALL_MODALITIES if m != contr]
    cond_1, cond_2, cond_3 = conditions

    # Same source the model starts from.
    cond_1_dwt = apply_dwt(cond_1)
    cond_2_dwt = apply_dwt(cond_2)
    cond_3_dwt = apply_dwt(cond_3)
    source_dwt = (cond_1_dwt + cond_2_dwt + cond_3_dwt) / 3.0

    output_img = apply_idwt(source_dwt)

    # Identical post-processing to sample_wfm.py.
    output_img = output_img.clamp(0., 1.)
    output_img[cond_1 == 0] = 0  # zero out non-brain regions

    return output_img, target


def main():
    args = create_argparser().parse_args()

    th.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    target_modalities = ALL_MODALITIES if args.contr == "all" else [args.contr]

    print("=" * 60)
    print("SOURCE-ONLY BASELINE (no model)")
    print(f"Data:   {args.data_dir}")
    print(f"Output: {args.output_dir}")
    print(f"Modalities: {target_modalities}")
    print("=" * 60)

    ds = BRATSVolumes(args.data_dir, mode="eval")
    dataloader = th.utils.data.DataLoader(ds, batch_size=1, num_workers=12, shuffle=False)
    print(f"Dataset size: {len(ds)} volumes")

    for idx, batch in enumerate(tqdm(dataloader, desc="Source baseline")):
        if args.num_samples > 0 and idx >= args.num_samples:
            break

        batch = {k: v.to(device) if isinstance(v, th.Tensor) else v
                 for k, v in batch.items()}

        try:
            subj = batch["subj"][0].split("/")[-2]
        except (KeyError, IndexError):
            subj = f"sample_{idx:04d}"

        if batch.get("missing") not in ("none", None, "seg", ["seg"]):
            continue

        output_subdir = os.path.join(args.output_dir, subj)
        pathlib.Path(output_subdir).mkdir(parents=True, exist_ok=True)

        for contr in target_modalities:
            output_img, target = source_prediction(batch, contr, device)

            output_img = output_img[:, :, :, :, :155]
            target = target[:, :, :, :, :155]
            if output_img.dim() == 5:
                output_img = output_img.squeeze(1)
            if target.dim() == 5:
                target = target.squeeze(1)

            nib.save(
                nib.Nifti1Image(output_img[0].cpu().numpy(), np.eye(4)),
                os.path.join(output_subdir, f"sample_{contr}.nii.gz"),
            )
            nib.save(
                nib.Nifti1Image(target[0].cpu().numpy(), np.eye(4)),
                os.path.join(output_subdir, f"target_{contr}.nii.gz"),
            )

    print(f"\nDone. Now evaluate with:  scripts/evaluate.py --use_mask "
          f"--pred_dir {args.output_dir} --contr <t1n|t1c|t2w|t2f>")


def create_argparser():
    defaults = dict(
        seed=42,
        data_dir="",
        output_dir="./results_source_baseline/",
        num_samples=-1,   # -1 = all
        contr="all",      # 'all' or a single modality
        dataset="brats",
    )
    parser = argparse.ArgumentParser()
    for k, v in defaults.items():
        parser.add_argument(f"--{k}", default=v, type=type(v))
    return parser


if __name__ == "__main__":
    main()
