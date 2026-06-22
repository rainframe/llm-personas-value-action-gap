import pandas as pd

results_path = "../results/experiment_results_gemma-4-e4b-it-vertex.parquet"


if __name__ == "__main__":
    df = pd.read_parquet(results_path)
    initial = len(df)
    df.dropna(subset=['choice_value'], inplace=True)
    df = df[df['parsed_choice'] != 'ERROR']
    final = len(df)
    df.to_parquet(results_path, index=False)
    print(f"Removed {initial - final} rows with errors.")
