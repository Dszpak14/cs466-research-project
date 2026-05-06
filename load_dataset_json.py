from datasets import load_dataset
import json
import random

print("Loading MATH dataset...")
dataset = load_dataset("gallifantjack/hendrycks_competition_math_N_A")

# Convert to list of dictionaries
all_problems = list(dataset['train'])

print(f"Total problems available: {len(all_problems)}")

# Set random seed and sample 200
random.seed(42)
selected_problems = random.sample(all_problems, 200)

# Add problem IDs
for i, problem in enumerate(selected_problems):
    problem['problem_id'] = i

# Save to JSON
with open('math_problems_200.json', 'w') as f:
    json.dump(selected_problems, f, indent=2)

print(f"\n✅ Selected {len(selected_problems)} problems")
print(f"Saved to math_problems_200.json")

# Show first problem
print(f"\nFirst problem text:")
print(selected_problems[0]['user'][:200] + "...")