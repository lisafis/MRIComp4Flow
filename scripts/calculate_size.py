from pathlib import Path
import argparse
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Calculate per-patient disk usage of a dataset directory.")
    parser.add_argument("--data_dir", type=str, required=True, help="Root directory containing per-patient subdirectories.")
    args = parser.parse_args()

    root_dir = Path(args.data_dir)
    if not root_dir.is_dir():
        raise ValueError(f"Directory not found: {root_dir}")

    results = []
    for patient_dir in root_dir.iterdir():
        if patient_dir.is_dir():
            total_size_bytes = sum(
                f.stat().st_size
                for f in patient_dir.rglob("*")
                if f.is_file()
            )
            results.append({
                "Patient": patient_dir.name,
                "Size_MB": total_size_bytes / (1024 ** 2),
                "Size_GB": total_size_bytes / (1024 ** 3),
            })

    df = pd.DataFrame(results).sort_values("Size_MB", ascending=False)
    print(df.to_string(index=False))
    print(f"\nTotal size: {df['Size_GB'].sum():.2f} GB")


if __name__ == "__main__":
    main()
