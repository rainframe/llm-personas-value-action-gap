import pandas as pd

# Path to the parquet file you want to check
file_path = "../results/experiment_results_qwen3.6-35b-a3b-vertex.parquet"


df = pd.read_parquet(file_path)
invalid_df = df[~df['parsed_choice'].isin({'A', 'B', 'C', 'D', 'E', 'F'})]

print(f"File: {file_path}")
print(f"Total rows: {len(df)}")
print(f"Rows with errors: {len(invalid_df)}")

if len(invalid_df) > 0:
    print("\nBreakdown of invalid choice values:")
    print(invalid_df['parsed_choice'].value_counts(dropna=False))