import requests
import json
import time
import pandas as pd
import os
from dotenv import load_dotenv

load_dotenv()
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")

if not OPENROUTER_API_KEY:
    print("❌ ERROR: OPENROUTER_API_KEY not set!")
    exit(1)

CATEGORIES = [
    "Symbolic Manipulation",
    "Numerical Search",
    "Pattern Recognition",
    "Estimation/Bounds",
    "Case-Based",
    "Visual/Geometric"
]

SYSTEM_PROMPT = """You are a math reasoning classifier. Read the AI response to a math problem and classify the PRIMARY reasoning strategy into exactly one of these six categories:

1. Symbolic Manipulation - Uses algebra, formal equations, variables, symbolic derivation, step-by-step formal notation
2. Numerical Search - Tries specific numbers, iterates through values, brute force calculation, plugs in numbers
3. Pattern Recognition - Identifies patterns, sequences, structural regularities, uses known mathematical patterns
4. Estimation/Bounds - Uses approximation, upper/lower bounds, order-of-magnitude reasoning, ballpark figures
5. Case-Based - Breaks problem into cases, considers multiple scenarios or conditions separately
6. Visual/Geometric - Uses geometric reasoning, spatial thinking, or describes visual relationships

Respond with ONLY the exact category name from the list above. No explanation. No punctuation. Just the category name."""

def classify_response(response_text):
    if not response_text or str(response_text).startswith('ERROR'):
        return "ERROR"
    try:
        result = requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json"
            },
            data=json.dumps({
                "model": "anthropic/claude-3.7-sonnet",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Classify this math response:\n\n{str(response_text)[:2000]}"}
                ],
                "max_tokens": 20,
                "temperature": 0.0
            }),
            timeout=30
        )
        if result.status_code == 200:
            label = result.json()['choices'][0]['message']['content'].strip()
            for cat in CATEGORIES:
                if cat.lower() in label.lower():
                    return cat
            return "Unknown"
        else:
            return "ERROR"
    except Exception as e:
        return "ERROR"

def run_annotation():
    print("Loading experiment results...")
    df = pd.read_csv('experiment_results_final.csv')
    print(f"  Loaded {len(df)} rows.")

    annotated_file = 'experiment_results_annotated.csv'
    if os.path.exists(annotated_file):
        annotated_df = pd.read_csv(annotated_file)
        already_done = annotated_df['reasoning_strategy'].notna().sum()
        print(f"  Resuming: {already_done} rows already annotated.")
        df = annotated_df
    else:
        df['reasoning_strategy'] = None
        df['manual_check'] = None

    to_annotate = df[
        df['reasoning_strategy'].isna() |
        (df['reasoning_strategy'] == '')
    ].index

    print(f"  Rows to annotate: {len(to_annotate)}")
    print(f"  Estimated cost: ~${len(to_annotate) * 0.0008:.2f}")
    input("\nPress Enter to start (Ctrl+C to cancel)...")

    count = 0
    errors_skipped = 0

    for idx in to_annotate:
        response_text = df.at[idx, 'response']

        if str(response_text).startswith('ERROR'):
            df.at[idx, 'reasoning_strategy'] = 'ERROR'
            errors_skipped += 1
            continue

        label = classify_response(response_text)
        df.at[idx, 'reasoning_strategy'] = label
        count += 1

        if count % 100 == 0:
            df.to_csv(annotated_file, index=False)
            print(f"  Annotated: {count}/{len(to_annotate)} | Saved checkpoint.")

        time.sleep(0.3)

    df.to_csv(annotated_file, index=False)
    print(f"\n✅ Annotation complete!")
    print(f"   Classified: {count} responses")
    print(f"   Skipped errors: {errors_skipped}")
    print(f"\nStrategy distribution:")
    print(df['reasoning_strategy'].value_counts())
    print(f"\nSaved to: {annotated_file}")

if __name__ == "__main__":
    run_annotation()