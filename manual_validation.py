import pandas as pd
import os

def run_validation(sample_size=300):
    annotated_file = 'experiment_results_annotated.csv'
    if not os.path.exists(annotated_file):
        print("❌ Run annotate_responses.py first!")
        exit(1)

    df = pd.read_csv(annotated_file)
    valid = df[
        (df['reasoning_strategy'].notna()) &
        (df['reasoning_strategy'] != 'ERROR') &
        (df['reasoning_strategy'] != 'Unknown')
    ]

    sample = valid.sample(n=sample_size, random_state=42)
    validation_file = 'validation_sample.csv'
    sample.to_csv(validation_file, index=False)

    print(f"Sampled {sample_size} responses for manual validation.")
    print(f"Saved to: {validation_file}")
    print()
    print("Instructions:")
    print("  1. Open validation_sample.csv")
    print("  2. Read each response and the automated label")
    print("  3. Add your own label in the manual_check column")
    print("  4. Save the file and run: python3 validation_results.py")
    print()
    print("Categories to use:")
    print("  - Symbolic Manipulation")
    print("  - Numerical Search")
    print("  - Pattern Recognition")
    print("  - Estimation/Bounds")
    print("  - Case-Based")
    print("  - Visual/Geometric")

if __name__ == "__main__":
    run_validation()