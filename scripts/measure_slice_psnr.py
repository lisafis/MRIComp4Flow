"""
Dataset-scale per-slice PSNR/SSIM of compressed BraTS slices vs originals.

Compressed layout (produced by compress_brats_jpgLS.py / compress_brats_j2k.py):
    <method_dir>/<rate_folder>/<patient_id>/<modality>/slice_ZZZ.<ext>
        rate_folder  : 'near_<N>' (JPEG-LS) or 'ratio_<R>' (JPEG2000)

Original layout:
    <original_dir>/<patient_id>/<patient_id>-<modality>.nii.gz

Output:
    <output>         — per-slice CSV: method, rate, patient, modality, slice, psnr, ssim, mse
    <output>_agg.csv — mean/std per (method, rate, modality)

Example:
    python scripts/measure_slice_psnr.py \\
        --method_dirs /data/JPEG_LS /data/JPEG2000 \\
        --original    /data/BraTS/training \\
        --output      slice_psnr.csv
"""

import argparse
import csv
import glob
import os
import re

import nibabel as nib
import numpy as np

try:
    from skimage.metrics import structural_similarity as sk_ssim
    _HAS_SSIM = True
except ImportError:
    _HAS_SSIM = False


# ─── Decoding ─────────────────────────────────────────────────────────────────

def decode_slice(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".jls":
        import imagecodecs
        try:
            with open(path, "rb") as f:
                return np.asarray(imagecodecs.jpegls_decode(f.read()))
        except imagecodecs.JpeglsError:
            # Slice has MAXVAL too small for the near-lossless value used during
            # compression; it is a nearly-empty background slice — skip it.
            # (Mirrors the behaviour in bratsloader_jpeg_ls.py lines 93-96.)
            return None
    if ext in (".jp2", ".j2k"):
        try:
            import glymur
            return np.asarray(glymur.Jp2k(path)[:])
        except Exception:
            import imagecodecs
            with open(path, "rb") as f:
                return np.asarray(imagecodecs.jpeg2k_decode(f.read()))
    from PIL import Image
    return np.asarray(Image.open(path))


def slice_index(fname):
    """slice_077.jls -> 77"""
    return int(os.path.basename(fname).split("_")[-1].split(".")[0])


def parse_rate(rate_folder):
    """'near_1' -> ('near', 1);  'ratio_50' -> ('ratio', 50)."""
    m = re.match(r"([a-zA-Z]+)_(\d+)", rate_folder)
    if not m:
        return (rate_folder, None)
    return (m.group(1), int(m.group(2)))


# ─── Metrics ──────────────────────────────────────────────────────────────────

def normalized_psnr_ssim(orig_slice, comp_slice):
    """Min-max normalise by the original slice's range, then compute PSNR/SSIM."""
    orig = orig_slice.astype(np.float64)
    comp = comp_slice.astype(np.float64)
    lo, hi = orig.min(), orig.max()
    denom = (hi - lo) + 1e-8
    o = np.clip((orig - lo) / denom, 0.0, 1.0)
    c = np.clip((comp - lo) / denom, 0.0, 1.0)
    mse = float(np.mean((o - c) ** 2))
    psnr = float("inf") if mse == 0 else 10.0 * np.log10(1.0 / mse)
    ssim = float(sk_ssim(o, c, data_range=1.0)) if _HAS_SSIM else float("nan")
    return psnr, ssim, mse


# ─── Original volume cache ────────────────────────────────────────────────────

_vol_cache: dict = {}
_KNOWN_MODALITIES = {'t1n', 't1c', 't2w', 't2f', 't1', 't2', 'flair'}


def short_modality(folder_name):
    """'BraTS-GLI-02943-101-t1c' -> 't1c'  (falls back to last token)."""
    for part in reversed(folder_name.split('-')):
        if part.lower() in _KNOWN_MODALITIES:
            return part.lower()
    return folder_name.split('-')[-1].lower()


def load_original_volume(original_dir, patient_id, modality):
    """
    Load and cache the original NIfTI volume for (patient_id, modality).
    Expected path: <original_dir>/<patient_id>/<patient_id>-<modality>.nii.gz
    Cache is cleared per-patient by the caller to bound memory usage.
    """
    key = (patient_id, modality)
    if key not in _vol_cache:
        pattern = os.path.join(original_dir, patient_id, f"*{modality}*.nii.gz")
        candidates = sorted(glob.glob(pattern))
        if not candidates:
            raise FileNotFoundError(
                f"No original NIfTI for patient={patient_id} modality={modality}\n"
                f"  searched: {pattern}"
            )
        path = candidates[0]
        data = np.clip(nib.load(path).get_fdata(), 0, None).astype(np.uint16)
        _vol_cache[key] = data
    return _vol_cache[key]


# ─── Core comparison ──────────────────────────────────────────────────────────

def compare_modality(method, rate_type, rate, patient_id, modality,
                     modality_dir, original_dir):
    """
    Compare all slices in <modality_dir> against the original volume.
    Returns a list of per-slice result dicts.
    """
    try:
        vol = load_original_volume(original_dir, patient_id, modality)
    except FileNotFoundError as e:
        print(f"  [skip] {e}")
        return []

    n_z = vol.shape[2]
    rows = []

    files = sorted(glob.glob(os.path.join(modality_dir, "slice_*")))
    if not files:
        return []

    for fpath in files:
        z = slice_index(fpath)
        if not (0 <= z < n_z):
            print(f"  [skip] {fpath}: z={z} out of range (0..{n_z-1})")
            continue
        orig_slice = vol[:, :, z]
        comp_slice = decode_slice(fpath)
        if comp_slice is None:
            continue  # background-only slice skipped during compression
        if comp_slice.shape != orig_slice.shape:
            if comp_slice.T.shape == orig_slice.shape:
                comp_slice = comp_slice.T
            else:
                print(f"  [skip] {fpath}: shape mismatch "
                      f"{comp_slice.shape} vs {orig_slice.shape}")
                continue
        psnr, ssim, mse = normalized_psnr_ssim(orig_slice, comp_slice)
        rows.append(dict(
            method=method, rate_type=rate_type, rate=rate,
            patient=patient_id, modality=modality,
            slice=z, psnr=psnr, ssim=ssim, mse=mse,
        ))

    return rows


# ─── Driver ───────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Dataset-scale per-slice PSNR/SSIM of compressed vs original BraTS volumes."
    )
    ap.add_argument("--method_dirs", nargs="+", required=True,
                    help="Method root dirs, each containing rate subfolders "
                         "(e.g. /data/JPEG_LS /data/JPEG2000).")
    ap.add_argument("--original", required=True,
                    help="Root BraTS directory with per-patient subdirectories.")
    ap.add_argument("--output", default="slice_psnr.csv",
                    help="Path for the per-slice CSV output.")
    args = ap.parse_args()

    # Phase 1: enumerate all (method, rate_type, rate, rate_dir, patient_set) tuples
    jobs = []
    all_patients: set = set()

    for method_dir in args.method_dirs:
        method = os.path.basename(os.path.normpath(method_dir))
        rate_folders = sorted(
            (d for d in os.listdir(method_dir)
             if os.path.isdir(os.path.join(method_dir, d))),
            key=lambda d: (parse_rate(d)[1] is None, parse_rate(d)[1] or 0),
        )
        for rf in rate_folders:
            rate_type, rate = parse_rate(rf)
            rate_dir = os.path.join(method_dir, rf)
            patients_here = {
                d for d in os.listdir(rate_dir)
                if os.path.isdir(os.path.join(rate_dir, d))
            }
            if not patients_here:
                print(f"[skip] {rate_dir}: no patient subdirectories found")
                continue
            jobs.append((method, rate_type, rate, rate_dir, patients_here))
            all_patients.update(patients_here)

    if not jobs:
        print("No valid method/rate directories found.")
        return

    print(f"Processing {len(all_patients)} patients across {len(jobs)} method/rate combinations.")

    # Phase 2: patient-outer loop — original volumes loaded once per patient,
    # then the cache is cleared before the next patient to bound memory usage.
    fieldnames = ["method", "rate_type", "rate", "patient", "modality",
                  "slice", "psnr", "ssim", "mse"]
    # Running aggregates: keep sums/sq-sums instead of raw lists to stay O(1) memory.
    agg: dict = {}
    total_rows = 0

    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()

        for patient_id in sorted(all_patients):
            _vol_cache.clear()  # release previous patient's NIfTIs before loading new ones

            for method, rate_type, rate, rate_dir, patients_here in jobs:
                if patient_id not in patients_here:
                    continue
                patient_dir = os.path.join(rate_dir, patient_id)
                modality_folders = sorted(
                    d for d in os.listdir(patient_dir)
                    if os.path.isdir(os.path.join(patient_dir, d))
                )
                for modality_folder in modality_folders:
                    modality_dir = os.path.join(patient_dir, modality_folder)
                    modality = short_modality(modality_folder)
                    rows = compare_modality(
                        method, rate_type, rate,
                        patient_id, modality, modality_dir,
                        args.original,
                    )
                    w.writerows(rows)
                    total_rows += len(rows)

                    key = (method, rate_type, rate, modality)
                    if key not in agg:
                        agg[key] = {
                            "n_psnr": 0, "psnr_sum": 0.0, "psnr_sq_sum": 0.0,
                            "n_ssim": 0, "ssim_sum": 0.0,
                            "n_mse":  0, "mse_sum":  0.0,
                            "patients": set(),
                        }
                    entry = agg[key]
                    entry["patients"].add(patient_id)
                    for r in rows:
                        if np.isfinite(r["psnr"]):
                            entry["n_psnr"] += 1
                            entry["psnr_sum"] += r["psnr"]
                            entry["psnr_sq_sum"] += r["psnr"] ** 2
                        if np.isfinite(r["ssim"]):
                            entry["n_ssim"] += 1
                            entry["ssim_sum"] += r["ssim"]
                        entry["n_mse"] += 1
                        entry["mse_sum"] += r["mse"]

            if total_rows > 0 and total_rows % 50000 < 2000:
                print(f"  {total_rows} slices written so far (last patient: {patient_id})")

    if total_rows == 0:
        print("\nNo slices measured — check paths and layout.")
        return

    print(f"\nWrote {total_rows} slice rows → {args.output}")

    # Phase 3: write aggregated CSV from running stats
    def _std(n, s, sq):
        if n < 2:
            return 0.0
        var = sq / n - (s / n) ** 2
        return float(np.sqrt(max(var, 0.0)))

    agg_path = os.path.splitext(args.output)[0] + "_agg.csv"
    agg_fields = ["method", "rate_type", "rate", "modality", "n_patients",
                  "n_slices", "psnr_mean", "psnr_std", "ssim_mean", "mse_mean"]
    with open(agg_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=agg_fields)
        w.writeheader()
        for (method, rt, rate, modality), entry in sorted(
                agg.items(), key=lambda k: (k[0][0], k[0][2] or 0, k[0][3])):
            n = entry["n_psnr"]
            w.writerow(dict(
                method=method, rate_type=rt, rate=rate, modality=modality,
                n_patients=len(entry["patients"]),
                n_slices=entry["n_mse"],
                psnr_mean=entry["psnr_sum"] / n if n else float("inf"),
                psnr_std=_std(n, entry["psnr_sum"], entry["psnr_sq_sum"]),
                ssim_mean=entry["ssim_sum"] / entry["n_ssim"] if entry["n_ssim"] else float("nan"),
                mse_mean=entry["mse_sum"] / entry["n_mse"] if entry["n_mse"] else float("nan"),
            ))
    print(f"Wrote per-rate/modality summary → {agg_path}")


if __name__ == "__main__":
    main()
