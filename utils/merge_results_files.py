import os
import glob
import pandas as pd


def merge_parquet_files():
    # Define paths
    results_dir = "../results"
    output_file = os.path.join(results_dir, "experiment_results.parquet")

    # Match only the specific experiment results parquet files (excluding old/backup files)
    search_pattern = os.path.join(results_dir, "experiment_results_*.parquet")
    parquet_files = [f for f in glob.glob(search_pattern) if "old" not in os.path.basename(f)]

    if not parquet_files:
        print("No matching experiment result Parquet files found.")
        return

    print(f"Found {len(parquet_files)} files to merge:")
    for f in parquet_files:
        print(f"  - {f}")

    # Read and concatenate all parquet files
    dfs = [pd.read_parquet(fp) for fp in parquet_files]
    merged_df = pd.concat(dfs, ignore_index=True)

    # Save the combined dataframe
    merged_df.to_parquet(output_file, index=False)
    print(f"\nSuccessfully merged into: {output_file}")


if __name__ == "__main__":
    merge_parquet_files()