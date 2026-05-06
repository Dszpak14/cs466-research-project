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

MODELS = {
    "gpt4": "openai/gpt-4",
    "claude": "anthropic/claude-3.7-sonnet",
    "llama": "meta-llama/llama-3.3-70b-instruct",
}


# Source: openrouter.ai models
# GPT-4:   $30/M input, $60/M output
# Claude:  $3/M input,  $15/M output
# Llama:   ~free
MODEL_PRICING = {
    "gpt4":   {"input": 30.0,  "output": 60.0},
    "claude": {"input": 3.0,   "output": 15.0},
    "llama":  {"input": 0.0,   "output": 0.0},
}

FRAMINGS = {
    "baseline": "",
    "formal": "Solve this problem using formal algebraic derivation and symbolic manipulation.",
    "efficiency": "Solve this problem as efficiently as possible, minimizing computational steps.",
    "generalization": "Solve this problem in a way that would generalize to similar problems and produces a reusable method.",
    "intuition": "Solve this problem using intuitive reasoning, estimation, and pattern recognition."
}

def calculate_cost(model_name, input_tokens, output_tokens):
    pricing = MODEL_PRICING.get(model_name, {"input": 0.0, "output": 0.0})
    cost = (input_tokens / 1_000_000) * pricing["input"] + \
           (output_tokens / 1_000_000) * pricing["output"]
    return cost

def call_model(model_id, model_name, problem, framing):
    prompt = f"{framing}\n\nProblem: {problem}" if framing else problem
    try:
        response = requests.post(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json"
            },
            data=json.dumps({
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 2000,
                "temperature": 0.7
            }),
            timeout=60
        )
        if response.status_code == 200:
            data = response.json()
            content = data['choices'][0]['message']['content']
            usage = data.get('usage', {})
            input_tokens = usage.get('prompt_tokens', len(prompt) // 4)
            output_tokens = usage.get('completion_tokens', len(content) // 4)
            call_cost = calculate_cost(model_name, input_tokens, output_tokens)
            return content, input_tokens, output_tokens, call_cost
        else:
            return f"ERROR {response.status_code}: {response.text}", 0, 0, 0.0
    except Exception as e:
        return f"ERROR: {str(e)}", 0, 0, 0.0

def run_experiment(num_problems=200, samples_per_condition=10):
    print("Loading problems...")
    with open('math_problems_200.json', 'r') as f:
        all_problems = json.load(f)
    problems = all_problems[:num_problems]

    # Resume from existing progress if available
    progress_file = 'experiment_results_progress.csv'
    completed_keys = set()
    results = []

    if os.path.exists(progress_file):
        try:
            existing_df = pd.read_csv(progress_file)
            results = existing_df.to_dict('records')
            for row in results:
                key = f"{row['problem_id']}_{row['framing']}_{row['model']}_{row['sample_number']}"
                completed_keys.add(key)
            print(f"  Resuming: {len(results)} calls already completed, skipping those.")
        except Exception as e:
            print(f"  Could not load progress file ({e}). Starting fresh.")
            results = []

    total_calls = len(problems) * len(FRAMINGS) * len(MODELS) * samples_per_condition
    remaining = total_calls - len(results)

  
    avg_cost_per_call = (0.039 + 0.0084 + 0.0) / 3
    estimated_remaining_cost = remaining * avg_cost_per_call

    print(f"\nExperiment summary:")
    print(f"  Problems:              {len(problems)}")
    print(f"  Framings:              {len(FRAMINGS)}")
    print(f"  Models:                {len(MODELS)}")
    print(f"  Samples per condition: {samples_per_condition}")
    print(f"  Total API calls:       {total_calls}")
    print(f"  Already completed:     {len(results)}")
    print(f"  Remaining:             {remaining}")
    print(f"\n  Verified pricing (openrouter.ai):")
    print(f"    GPT-4:             $30/$60 per 1M tokens (input/output)")
    print(f"    Claude 3.7 Sonnet: $3/$15 per 1M tokens (input/output)")
    print(f"    Llama 3.3 70B:     ~free")
    print(f"\n  Estimated cost for remaining calls: ~${estimated_remaining_cost:.2f}")
    print(f"  (Actual cost depends on real response lengths)")

    input("\nPress Enter to start (Ctrl+C to cancel)...")

    call_count = len(results)
    total_cost = sum(float(r.get('estimated_cost', 0) or 0) for r in results)

    for problem in problems:
        problem_id = problem['problem_id']
        problem_text = problem['user']

        print(f"\n{'='*50}")
        print(f"Problem {problem_id}")

        for framing_name, framing_text in FRAMINGS.items():
            for model_name, model_id in MODELS.items():
                print(f"  {framing_name} | {model_name}", end="", flush=True)

                for sample_num in range(samples_per_condition):
                    key = f"{problem_id}_{framing_name}_{model_name}_{sample_num}"

                    if key in completed_keys:
                        print(f" [skip]", end="", flush=True)
                        continue

                    call_count += 1
                    print(f" [{sample_num+1}]", end="", flush=True)

                    response, input_tokens, output_tokens, call_cost = call_model(
                        model_id, model_name, problem_text, framing_text
                    )
                    total_cost += call_cost

                    results.append({
                        'problem_id': problem_id,
                        'problem_text': problem_text,
                        'target': problem.get('target', ''),
                        'framing': framing_name,
                        'model': model_name,
                        'sample_number': sample_num,
                        'response': response,
                        'input_tokens': input_tokens,
                        'output_tokens': output_tokens,
                        'estimated_cost': round(call_cost, 6),
                        'timestamp': time.time()
                    })

                    time.sleep(0.5)

                print()

        pd.DataFrame(results).to_csv(progress_file, index=False)
        print(f"  Progress saved ({call_count}/{total_calls} calls | Running cost: ~${total_cost:.4f})")

    results_df = pd.DataFrame(results)
    results_df.to_csv('experiment_results_final.csv', index=False)
    results_df.to_json('experiment_results_final.json', orient='records', indent=2)

    print(f"\n✅ Done! {len(results)} responses saved.")
    print(f"💰 Estimated total cost: ~${total_cost:.4f}")
    return results_df

if __name__ == "__main__":
    run_experiment(num_problems=200, samples_per_condition=10)
