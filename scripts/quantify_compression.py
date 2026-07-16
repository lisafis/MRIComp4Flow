"""
Quantify what the compression actually did to the training data.

For each compression level it reconstructs the decoded 3D volume from the stored
slices and compares it to the original volume at three levels:

  1. RAW        - decoded uint16 vs original uint16 (true compression fidelity,
                  before any normalization). This is what your eyes see.
  2. RENORM     - after the loader's clip+min-max to [0,1], applied to BOTH
                  volumes (this is what the model is actually fed).
  3. DETAIL     - high-frequency band only (image minus a Gaussian-blurred
                  version). This is where lossy compression does its damage and
                  where the trend should be clearest.

The point of the analysis: RAW fidelity should fall sharply with the
compression level (matching the visible quality drop), while RENORM fidelity
usually falls much less - demonstrating that the per-volume min-max
renormalization in the dataloader masks the damage in the aggregate metrics.

Metrics are reported over the full volume AND over the brain mask (orig > 0),
per modality and aggregated, and written to a CSV.

Expected on-disk layout (produced by utils/compress_brats_j2k.py / _jpgLS.py):
    <compressed_dir>/<prefix><level>/<patient_id>/<modality>/slice_ZZZ.<ext>
where prefix/ext are: j2k -> "ratio_"/".jp2",  jls -> "near_"/".jls".

Original layout (BraTS):
    <original_dir>/<patient_id>/<...>_<modality>.nii.gz

Example:
    python scripts/quantify_compression.py \
        --original_dir  /path/BraTS-GLI/training \
        --compressed_dir /path/BraTS-GLI_compressed/training \
        --codec j2k --levels 10 50 100 \
        --output compression_fidelity.csv
"""

import argparse
import csv
import glob
import os
import random
from multiprocessing import Pool

import nibabel as nib
import numpy as np

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional
    def tqdm(x, **kwargs):
        return x

from skimage.metrics import structural_similarity as sk_ssim

try:
    from scipy.ndimage import gaussian_filter
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


# --------------------------------------------------------------------------- #
# Decoding                                                                     #
# --------------------------------------------------------------------------- #
def decode_slice(path, codec):
    """Decode a single compressed slice to a 2D numpy array (best-effort)."""
    if codec == "j2k":
        # Preferred: glymur (the encoder used for .jp2)
        try:
            import glymur
            return np.asarray(glymur.Jp2k(path)[:])
        except Exception:
            pass
        try:
            import imagecodecs
            with open(path, "rb") as f:
                return np.asarray(imagecodecs.jpeg2k_decode(f.read()))
        except Exception:
            pass
        from PIL import Image
        return np.asarray(Image.open(path))
    elif codec == "jls":
        # Loader uses imagecodecs.jpegls_decode; try it first.
        try:
            import imagecodecs
            with open(path, "rb") as f:
                return np.asarray(imagecodecs.jpegls_decode(f.read()))
        except Exception:
            pass
        try:
            from jpeg_ls import decode as jls_decode
            with open(path, "rb") as f:
                return np.asarray(jls_decode(f.read()))
        except Exception:
            pass
        from PIL import Image
        return np.asarray(Image.open(path))
    raise ValueError(f"Unknown codec: {codec}")


def slice_index(fname):
    """slice_012.jp2 -> 12  (matches the dataloader convention)."""
    return int(os.path.basename(fname).split("_")[-1].split(".")[0])


def reconstruct_decoded(modality_dir, ref_shape, codec):
    """Reassemble a 3D uint16 volume from the stored slices, in ref_shape.

    Slices that were skipped during compression (all-zero background) simply
    stay zero, exactly like the training dataloader.
    """
    ext = ".jp2" if codec == "j2k" else ".jls"
    vol = np.zeros(ref_shape, dtype=np.float64)
    files = [f for f in glob.glob(os.path.join(modality_dir, f"*{ext}"))]
    n_decoded = 0
    for f in files:
        z = slice_index(f)
        if z < 0 or z >= ref_shape[2]:
            continue
        sl = decode_slice(f, codec).astype(np.float64)
        if sl.shape != ref_shape[:2]:
            # Guard against unexpected transposes / shape drift.
            if sl.T.shape == ref_shape[:2]:
                sl = sl.T
            else:
                continue
        vol[:, :, z] = sl
        n_decoded += 1
    return vol, n_decoded


# --------------------------------------------------------------------------- #
# Normalization (identical to the dataloader's _clip_and_normalize)            #
# --------------------------------------------------------------------------- #
def clip_and_normalize(img):
    lo, hi = np.quantile(img, 0.001), np.quantile(img, 0.999)
    clipped = np.clip(img, lo, hi)
    return (clipped - clipped.min()) / (clipped.max() - clipped.min() + 1e-8)


# --------------------------------------------------------------------------- #
# Metrics                                                                      #
# --------------------------------------------------------------------------- #
def _metrics(ref, test, data_range, mask=None, ssim=None):
    """PSNR / MSE / MAE on (optionally masked) voxels. SSIM is precomputed
    (full-volume, needs structure) and just attached to the result."""
    if mask is not None:
        r, t = ref[mask], test[mask]
    else:
        r, t = ref.ravel(), test.ravel()
    if r.size == 0:
        return dict(psnr=float("nan"), ssim=float("nan"),
                    mse=float("nan"), mae=float("nan"))
    mse = float(np.mean((r - t) ** 2))
    mae = float(np.mean(np.abs(r - t)))
    psnr = float("inf") if mse == 0 else 10.0 * np.log10(data_range ** 2 / mse)
    return dict(psnr=psnr, ssim=ssim, mse=mse, mae=mae)


def high_pass(vol, sigma=2.0):
    """Detail band = volume minus its Gaussian-blurred (low-pass) version."""
    if not _HAS_SCIPY:
        return None
    return vol - gaussian_filter(vol, sigma=sigma)


def compare_volume(orig_u16, decoded_u16):
    """Return the three-level metric dict for one modality volume."""
    brain = orig_u16 > 0
    out = {}

    def band(ref, test, dr, tag):
        # SSIM (the expensive part) is computed ONCE per band and shared by
        # both the full-volume and brain-masked rows.
        ss = float(sk_ssim(ref, test, data_range=dr))
        out[f"{tag}_full"] = _metrics(ref, test, dr, None, ssim=ss)
        out[f"{tag}_brain"] = _metrics(ref, test, dr, brain, ssim=ss)

    # 1. RAW fidelity (uint16 domain) -------------------------------------- #
    band(orig_u16, decoded_u16, max(float(orig_u16.max()), 1.0), "raw")

    # 2. RENORM fidelity (what the model is fed) --------------------------- #
    o_n, d_n = clip_and_normalize(orig_u16), clip_and_normalize(decoded_u16)
    band(o_n, d_n, 1.0, "renorm")

    # 3. DETAIL band (high-frequency, on the renormalized volumes) --------- #
    o_h, d_h = high_pass(o_n), high_pass(d_n)
    if o_h is not None:
        band(o_h, d_h, max(float(o_h.max() - o_h.min()), 1e-6), "detail")
    return out


# --------------------------------------------------------------------------- #
# Driver                                                                       #
# --------------------------------------------------------------------------- #
def discover_modality_dirs(patient_path, modalities):
    """Map modality -> subfolder path, mirroring the dataloader's logic.

    The compressor names each modality subfolder after the source filename
    stem (e.g. 'BraTS-GLI-00005-000-t1n'), and the loader recovers the
    modality via split('-')[-1]. We do the same so we match on-disk reality
    regardless of whether folders are 't1n' or 'BraTS-...-t1n'.
    """
    out = {}
    if not os.path.isdir(patient_path):
        return out
    for d in os.listdir(patient_path):
        full = os.path.join(patient_path, d)
        if os.path.isdir(full) and d.split("-")[-1] in modalities:
            out[d.split("-")[-1]] = full
    return out


def find_original(original_dir, patient_id, modality):
    """Locate the original NIfTI for <patient_id>/<modality>."""
    base = os.path.join(original_dir, patient_id)
    for pat in (f"*-{modality}.nii.gz", f"*_{modality}.nii.gz", f"*{modality}*.nii.gz"):
        cand = glob.glob(os.path.join(base, pat))
        if cand:
            return cand[0]
    return None


def _process_patient(job):
    """Worker: decode + compare every modality of one patient.

    Returns (results, skips) where results is a list of (modality, band,
    metrics) and skips is a small reason->count dict.
    """
    pid, level_dir, original_dir, modalities, codec = job
    results, skips = [], {"no_mod_dir": 0, "no_original": 0, "empty_decode": 0}

    mod_dirs = discover_modality_dirs(os.path.join(level_dir, pid), modalities)
    if not mod_dirs:
        skips["no_mod_dir"] += 1
        return results, skips

    for mod, mod_dir in mod_dirs.items():
        orig_path = find_original(original_dir, pid, mod)
        if orig_path is None:
            skips["no_original"] += 1
            continue
        orig = np.clip(nib.load(orig_path).get_fdata(), 0, None).astype(np.float64)
        decoded, n = reconstruct_decoded(mod_dir, orig.shape, codec)
        if n == 0:
            skips["empty_decode"] += 1
            continue
        for band, metrics in compare_volume(orig, decoded).items():
            results.append((mod, band, metrics))
    return results, skips


def main():
    ap = argparse.ArgumentParser(description="Quantify compression damage to training data.")
    ap.add_argument("--original_dir", required=True,
                    help="Dir with original BraTS patient folders (uncompressed NIfTI).")
    ap.add_argument("--compressed_dir", required=True,
                    help="Root holding <prefix><level>/ subfolders.")
    ap.add_argument("--codec", choices=["j2k", "jls"], required=True)
    ap.add_argument("--levels", nargs="+", required=True,
                    help="Compression levels: J2K ratios (10 50 100) or JPEG-LS near values.")
    ap.add_argument("--modalities", nargs="+", default=["t1n", "t1c", "t2w", "t2f"])
    ap.add_argument("--num_patients", type=int, default=-1,
                    help="Random subsample of patients per level (-1 = all). "
                         "A few hundred is plenty for a stable mean+-std.")
    ap.add_argument("--workers", type=int, default=4,
                    help="Parallel worker processes (set to --cpus-per-task).")
    ap.add_argument("--seed", type=int, default=42,
                    help="Seed for the patient subsample (reproducibility).")
    ap.add_argument("--output", default="compression_fidelity.csv")
    args = ap.parse_args()

    prefix = "ratio_" if args.codec == "j2k" else "near_"
    rows = []

    for level in args.levels:
        level_dir = os.path.join(args.compressed_dir, f"{prefix}{level}")
        if not os.path.isdir(level_dir):
            print(f"[warn] missing level dir: {level_dir}")
            continue

        patients = sorted(d for d in os.listdir(level_dir)
                          if os.path.isdir(os.path.join(level_dir, d)))
        if 0 < args.num_patients < len(patients):
            patients = random.Random(args.seed).sample(patients, args.num_patients)

        print(f"\n=== {prefix}{level}: {len(patients)} patients "
              f"({args.workers} workers) ===")
        # accumulate per-modality metric lists for this level
        acc = {}  # (modality, band) -> {metric: [values]}
        skips = {"no_mod_dir": 0, "no_original": 0, "empty_decode": 0}

        mods = set(args.modalities)
        jobs = [(pid, level_dir, args.original_dir, mods, args.codec) for pid in patients]
        with Pool(processes=max(1, args.workers)) as pool:
            for results, sk in tqdm(pool.imap_unordered(_process_patient, jobs),
                                    total=len(jobs), desc=f"{prefix}{level}"):
                for k, v in sk.items():
                    skips[k] += v
                for mod, band, metrics in results:
                    slot = acc.setdefault((mod, band), {m: [] for m in metrics})
                    for m, v in metrics.items():
                        if np.isfinite(v):
                            slot[m].append(v)

        if not acc:
            print(f"  [diagnose] no data for {prefix}{level}. Skips: {skips}")
            probe = os.path.join(level_dir, patients[0]) if patients else None
            if probe:
                subdirs = [d for d in os.listdir(probe)
                           if os.path.isdir(os.path.join(probe, d))]
                print(f"  [diagnose] example patient: {patients[0]}")
                print(f"  [diagnose] its subfolders : {subdirs[:6]}")
                print(f"  [diagnose] modality tags  : {[d.split('-')[-1] for d in subdirs[:6]]}")
                found = discover_modality_dirs(probe, set(args.modalities))
                print(f"  [diagnose] matched modalities: {list(found)}")
                if found:
                    mod0, mdir = next(iter(found.items()))
                    print(f"  [diagnose] original lookup for {patients[0]}/{mod0}: "
                          f"{find_original(args.original_dir, patients[0], mod0)}")
                    print(f"  [diagnose] slice files in {mdir}: "
                          f"{len(os.listdir(mdir))} entries, e.g. {os.listdir(mdir)[:3]}")
            continue

        # summarize this level
        for (mod, band), slot in sorted(acc.items()):
            row = {"level": level, "modality": mod, "band": band,
                   "n": len(slot["psnr"])}
            for m in ("psnr", "ssim", "mse", "mae"):
                vals = slot[m]
                row[f"{m}_mean"] = float(np.mean(vals)) if vals else float("nan")
                row[f"{m}_std"] = float(np.std(vals)) if vals else float("nan")
            rows.append(row)

        # console: show the headline RAW-vs-RENORM contrast (brain region)
        for mod in args.modalities:
            raw = next((r for r in rows if r["level"] == level
                        and r["modality"] == mod and r["band"] == "raw_brain"), None)
            ren = next((r for r in rows if r["level"] == level
                        and r["modality"] == mod and r["band"] == "renorm_brain"), None)
            if raw and ren:
                print(f"  {mod}: brain PSNR  raw={raw['psnr_mean']:6.2f}dB  "
                      f"renorm={ren['psnr_mean']:6.2f}dB   "
                      f"SSIM raw={raw['ssim_mean']:.4f} renorm={ren['ssim_mean']:.4f}")

    if not rows:
        print("No results produced - check paths/layout.")
        return

    fieldnames = ["level", "modality", "band", "n",
                  "psnr_mean", "psnr_std", "ssim_mean", "ssim_std",
                  "mse_mean", "mse_std", "mae_mean", "mae_std"]
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {len(rows)} rows to {args.output}")
    print("Compare band='raw_brain' vs band='renorm_brain' across levels: "
          "a large raw drop with a small renorm drop = renormalization is "
          "masking the damage.")


if __name__ == "__main__":
    main()
