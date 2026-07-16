import os
import glob
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from jpeg_ls import encode


def process_patient(patient_dir, output_root, near_values):
    """
    Reads a BraTS patient directory, extracts 3D NIfTI volumes,
    slices them axially, and compresses them using JPEG-LS.
    """
    patient_id = os.path.basename(patient_dir)

    nifti_files = glob.glob(os.path.join(patient_dir, "*.nii.gz"))

    for nii_path in nifti_files:
        filename = os.path.basename(nii_path)
        modality = filename.replace(".nii.gz", "").split("_")[-1]

        # Skip segmentation masks
        if "seg" in modality.lower() or "mask" in modality.lower():
            continue

        img = nib.load(nii_path)
        data = img.get_fdata()

        # Convert to uint16
        data = np.clip(data, 0, None).astype(np.uint16)

        for near in near_values:

            out_dir = (
                Path(output_root)
                / f"near_{near}"
                / patient_id
                / modality
            )
            out_dir.mkdir(parents=True, exist_ok=True)

            for z in range(data.shape[2]):

                slice_2d = data[:, :, z]

                if np.max(slice_2d) == 0:
                    continue

                out_filepath = out_dir / f"slice_{z:03d}.jls"
                # Change ".jls" to ".jpg" if you prefer.

                encoded = encode(
                    slice_2d,
                    lossy_error=near,
                )

                with open(out_filepath, "wb") as f:
                    f.write(encoded)


def main():

    parser = argparse.ArgumentParser(
        description="Compress BraTS MRI slices using JPEG-LS."
    )

    parser.add_argument(
        "-i",
        "--input_dir",
        required=True,
        help="Path to the BraTS dataset.",
    )

    parser.add_argument(
        "-o",
        "--output_dir",
        required=True,
        help="Output directory.",
    )

    parser.add_argument(
        "-n",
        "--near_values",
        type=int,
        nargs="+",
        default=[0],
        help="JPEG-LS near-lossless values (default: 0).",
    )

    args = parser.parse_args()

    patient_dirs = glob.glob(os.path.join(args.input_dir, "BraTS-GLI-*"))

    if not patient_dirs:
        print(
            f"Error: No directories matching 'BraTS-GoAT-*' found in {args.input_dir}"
        )
        return

    print(f"Found {len(patient_dirs)} patient directories.")
    print(f"Generating NEAR values: {args.near_values}")
    print("-" * 50)

    for idx, patient_dir in enumerate(patient_dirs):
        print(
            f"Processing [{idx+1}/{len(patient_dirs)}]: "
            f"{os.path.basename(patient_dir)}"
        )

        process_patient(
            patient_dir,
            args.output_dir,
            args.near_values,
        )

    print("-" * 50)
    print(f"Compression complete. Files saved to {args.output_dir}")


if __name__ == "__main__":
    main()