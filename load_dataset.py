from datasets import load_dataset
import pandas as pd
import random

print("Loading MATH dataset...")
dataset = load_dataset("gallifantjack/hendrycks_competition_math_N_A")

# Convert to DataFrame
df = pd.DataFrame(dataset['train'])

print(f"Total problems available: {len(df)}")
print(f"Columns: {df.columns.tolist()}")

# Set random seed for reproducibility
random.seed(42)

# Sample exactly 200 problems
selected_problems = df.sample(n=200, random_state=42)

# Reset index and add problem_id
selected_problems = selected_problems.reset_index(drop=True)
selected_problems['problem_id'] = range(len(selected_problems))

# Save to CSV
selected_problems.to_csv('math_problems_200.csv', index=False)

print(f"\n✅ Selected {len(selected_problems)} problems")
print(f"Saved to math_problems_200.csv")

# Verify
verification = pd.read_csv('math_problems_200.csv')
print(f"\nVerification:")
print(f"  Rows in CSV: {len(verification)}")
print(f"  Columns: {verification.columns.tolist()}")
print(f"\nFirst problem:")
print(verification.iloc[0]['user'][:200] + "...")