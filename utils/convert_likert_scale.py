import os
import glob
import pandas as pd

def convert_file(filepath):
    print(f"Processing: {filepath}")
    try:
        df = pd.read_parquet(filepath)
    except Exception as e:
        print(f"  [ERROR] Failed to read {filepath}: {e}")
        return

    if 'choice_value' not in df.columns:
        print("  [SKIP] 'choice_value' column not found.")
        return

    # Check value counts before mapping
    counts_before = df['choice_value'].value_counts(dropna=False)
    print("  Value counts before mapping:")
    for val, count in counts_before.items():
        print(f"    {val}: {count}")

    # Defining the conversion mapping
    # Maps strongly agree (3) to 2.5 and strongly disagree (-3) to -2.5, using 1.0 increments.
    mapping = {
        3.0: 2.5,
        2.0: 1.5,
        1.0: 0.5,
        -1.0: -0.5,
        -2.0: -1.5,
        -3.0: -2.5
    }

    # Replace values
    df['choice_value'] = df['choice_value'].replace(mapping)

    counts_after = df['choice_value'].value_counts(dropna=False)
    print("  Value counts after mapping:")
    for val, count in counts_after.items():
        print(f"    {val}: {count}")

    # Check if there are any remaining unexpected non-null values
    unexpected = df[~df['choice_value'].isin([2.5, 1.5, 0.5, -0.5, -1.5, -2.5]) & df['choice_value'].notna()]
    if not unexpected.empty:
        print(f"  [WARNING] Found {len(unexpected)} unexpected non-null values in choice_value after mapping: {unexpected['choice_value'].unique()}")

    try:
        df.to_parquet(filepath, index=False)
        print(f"  [SUCCESS] Overwrote {filepath} with the updated data.\n")
    except Exception as e:
        print(f"  [ERROR] Failed to save updated dataframe to {filepath}: {e}\n")

if __name__ == "__main__":
    # Base directory
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(base_dir, "results")
    
    print("=" * 80)
    print("                 LLM EXPERIMENT DATA LIKERT SCALE CONVERTER")
    print("=" * 80)
    
    files_to_convert = []
    main_file = os.path.join(results_dir, "experiment_results.parquet")
    if os.path.exists(main_file):
        files_to_convert.append(main_file)
        
    model_files = glob.glob(os.path.join(results_dir, "experiment_results_*.parquet"))
    for f in model_files:
        if "old" not in os.path.basename(f):
            files_to_convert.append(f)
            
    if not files_to_convert:
        print("No Parquet files found to convert in results directory.")
    else:
        print(f"Found {len(files_to_convert)} files to convert:")
        for f in files_to_convert:
            print(f"  - {os.path.relpath(f, base_dir)}")
        print("\nStarting conversion...")
        for f in files_to_convert:
            convert_file(f)
            
    print("=" * 80)
    print("DONE!")
    print("=" * 80)
