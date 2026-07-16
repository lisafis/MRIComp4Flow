import os
import glob
import argparse
import nibabel as nib
import numpy as np
import glymur
from pathlib import Path

def process_patient(patient_dir, output_root, ratios):
    """
    Reads a BraTS patient directory, extracts 3D NIfTI volumes,
    slices them axially, and compresses them using JPEG2000.
    """
    patient_id = os.path.basename(patient_dir)

    # Find all NIfTI files in the patient folder
    nifti_files = glob.glob(os.path.join(patient_dir, '*.nii.gz'))

    for nii_path in nifti_files:
        filename = os.path.basename(nii_path)
        # Extract modality (e.g., 't1', 't1c', 't2', 'flair', 'seg')
        modality = filename.replace('.nii.gz', '').split('_')[-1]

        # CRITICAL: Do not apply lossy compression to categorical segmentation masks.
        if 'seg' in modality.lower() or 'mask' in modality.lower():
            continue

        # Load the 3D volume
        img = nib.load(nii_path)
        data = img.get_fdata()

        # Convert to 16-bit unsigned integer required by J2K encoders.
        # Background is usually 0, so we clip any anomalous negative values.
        data = np.clip(data, 0, None).astype(np.uint16)

        for ratio in ratios:
            # Setup output structure: output_dir/ratio_20/BraTS-GoAT-01647/t1/
            out_dir = Path(output_root) / f"ratio_{ratio}" / patient_id / modality
            out_dir.mkdir(parents=True, exist_ok=True)

            # Iterate through the Z-axis (axial slices)
            for z in range(data.shape[2]):
                slice_2d = data[:, :, z]

                # Optimization: Skip slices that are entirely black background
                if np.max(slice_2d) == 0:
                    continue

                out_filepath = out_dir / f"slice_{z:03d}.jp2"

                # Compress targeting the specific ratio
                # Setting cratios automatically enforces the irreversible 9/7 transform (lossy)
                glymur.Jp2k(str(out_filepath), data=slice_2d, cratios=[ratio])

def main():
    parser = argparse.ArgumentParser(description="Compress BraTS 3D MRI volumes into 2D JPEG2000 slices.")
    parser.add_argument("-i", "--input_dir", type=str, required=True,
                        help="Path to the BraTS dataset (e.g., /vol/miltank/datasets/BraTS/...)")
    parser.add_argument("-o", "--output_dir", type=str, required=True,
                        help="Path to save the compressed .jp2 files")
    parser.add_argument("-r", "--ratios", type=int, nargs='+', default=[2, 5, 10, 20],
                        help="List of compression ratios to generate (default: 2 5 10 20)")

    args = parser.parse_args()

    # Locate all patient subdirectories
    patient_dirs = glob.glob(os.path.join(args.input_dir, "BraTS-GLI-*"))

    if not patient_dirs:
        print(f"Error: No directories matching 'BraTS-GLI-*' found in {args.input_dir}")
        return

    print(f"Found {len(patient_dirs)} patient directories.")
    print(f"Generating compression ratios: {args.ratios}")
    print("-" * 50)

    for idx, p_dir in enumerate(patient_dirs):
        print(f"Processing [{idx+1}/{len(patient_dirs)}]: {os.path.basename(p_dir)}")
        process_patient(p_dir, args.output_dir, args.ratios)

    print("-" * 50)
    print(f"Compression complete. Files saved to {args.output_dir}")

if __name__ == "__main__":
    main()
