# Prompt Framing as Reasoning Policy Selection in Large Language Models

Author: Dominic Szpak  
Course: CS 466 — AI Research Methods  
Institution: Ball State University  
Date: April 2026



## Project Overview

This project investigates whether changing how you phrase an instruction to an AI model
causes it to use genuinely different reasoning strategies when solving math problems.
We tested 200 competition-level math problems across 3 AI models and 5 prompt framings,
collecting 30,000 API responses and classifying each into one of 6 reasoning strategy
categories. Statistical analysis (chi-square) confirmed that prompt framing significantly
affects reasoning strategy selection (χ² = 300.82, p < 0.000001).



## Dependencies

Install all required Python packages:

```bash
pip3 install pandas scipy matplotlib requests
```

**Python version:** 3.9 or higher  
**API access:** OpenRouter account with credits (https://openrouter.ai)


## API Setup

All API calls go through OpenRouter — a single gateway that provides access to GPT-4,
Claude, and Llama under one API key.

1. Create an account at https://openrouter.ai
2. Generate an API key from your dashboard
3. Set it as an environment variable before running any script:

```bash
export OPENROUTER_API_KEY="your-key-here"
```

**Models used and pricing:**

| Model | OpenRouter ID | Input | Output |
|-------|--------------|-------|--------|
| GPT-4 | openai/gpt-4 | $30/M tokens | $60/M tokens |
| Claude 3.7 Sonnet | anthropic/claude-3.7-sonnet | $3/M tokens | $15/M tokens |
| Llama 3.3 70B | meta-llama/llama-3.3-70b-instruct | ~free | ~free |

**Total experiment cost: $417.25**


## Dataset

**Source:** Hendrycks Competition Mathematics dataset  
**Hugging Face:** `gallifantjack/hendrycks_competition_math_N_A`  
**Size:** 200 problems sampled with random seed 42

**JSON structure (math_problems_200.json):**
```json
[
  {
    "problem_id": "unique_id",
    "user": "problem text sent to model",
    "assistant": "reference solution",
    "target": "correct answer",
    "score": 1,
    "explanation": "solution explanation"
  }
]
```

**Problem domains covered:** Algebra, Combinatorics, Number Theory, Geometry, Probability


## How to Run the Code

### Step 1 — Validate API connections (optional but recommended)

```bash
cd /Users/dszpak/research_project
export OPENROUTER_API_KEY="your-key-here"
python3 test_api.py
```

Expected output: confirmation that all 3 models respond correctly.

### Step 2 — Run the full experiment

```bash
caffeinate -i python3 run_experiment.py
```

- Runs 30,000 API calls total (200 problems × 5 framings × 3 models × 10 samples)
- Saves progress after every problem to `experiment_results_progress.csv`
- Resume capability: if interrupted, re-run the same command and it picks up where it left off
- Estimated runtime: 10-15 hours
- Estimated cost: ~$380-420

**The 5 prompt framings:**

| Framing | Instruction prepended to problem |
|---------|----------------------------------|
| Baseline | (none) |
| Formal | Solve this problem using formal algebraic derivation and symbolic manipulation. |
| Efficiency | Solve this problem as efficiently as possible, minimizing computational steps. |
| Generalization | Solve this problem in a way that generalizes to similar problems. |
| Intuition | Solve this problem using intuitive reasoning, estimation, and pattern recognition. |

### Step 3 — Verify experiment results

```bash
python3 -c "
import pandas as pd
df = pd.read_csv('experiment_results_final.csv')
print('Total rows:', len(df))
print('Rows per model:')
print(df['model'].value_counts())
print('Rows per framing:')
print(df['framing'].value_counts())
print('Errors:', df['response'].str.startswith('ERROR', na=False).sum())
print('Total cost: $', round(df['estimated_cost'].sum(), 4))
"
```

Expected: 30,000 rows, 10,000 per model, 6,000 per framing, ~141 errors, ~$417 cost.

### Step 4 — Annotate responses

```bash
python3 annotate_responses.py
```

- Uses Claude 3.7 Sonnet (temperature=0.0) to classify each response
- Labels each response with one of 6 reasoning strategy categories
- Saves to `experiment_results_annotated.csv`
- Estimated runtime: 3-4 hours
- Estimated cost: ~$25-35

**The 6 reasoning strategy categories:**
1. Symbolic Manipulation
2. Numerical Search
3. Pattern Recognition
4. Estimation/Bounds
5. Case-Based
6. Visual/Geometric

### Step 5 — Generate manual validation sample

```bash
python3 manual_validation.py
```

- Randomly samples 300 responses from the annotated dataset
- Saves to `validation_sample.csv`
- Open this file, read each response, and fill in your own label in the `manual_check` column

### Step 6 — Calculate validation agreement rate

```bash
python3 validation_results.py
```

- Compares your manual labels against the automated labels
- Reports agreement percentage (our result: 97%)

### Step 7 — Run statistical analysis and generate charts

```bash
python3 analysis.py
```

- Runs chi-square tests for framing and model effects
- Generates 4 charts saved as PNG files
- Prints full strategy distribution tables

---

## Reproducing Key Results

| Finding | Value |
|---------|-------|
| Total API calls | 30,000 |
| Valid responses | 29,859 |
| Error rate | 0.47% (141 calls) |
| Annotation agreement | 97% |
| Framing chi-square | χ² = 300.82, p < 0.000001 |
| Model chi-square | χ² = 35.43, p = 0.000105 |
| Dominant strategy | Symbolic Manipulation (73.3%) |
| Largest framing effect | Formal (78.2%) vs Intuition (66.8%) = 11.4pt gap |
| Total cost | $417.25 |

---

## Experimental Output Files

| File | Description | Rows |
|------|-------------|------|
| experiment_results_final.csv | Raw API responses with metadata | 30,000 |
| experiment_results_final.json | Same data in JSON format | 30,000 |
| experiment_results_annotated.csv | Responses with reasoning strategy labels | 30,000 |
| validation_sample.csv | Manual validation sample with human labels | 300 |

**CSV columns in experiment_results_final.csv:**

| Column | Description |
|--------|-------------|
| problem_id | Unique problem identifier |
| problem_text | Full problem text sent to model |
| target | Correct answer |
| framing | One of: baseline, formal, efficiency, generalization, intuition |
| model | One of: gpt4, claude, llama |
| sample_number | Sample index 0-9 |
| response | Full model response text |
| input_tokens | Tokens in the prompt |
| output_tokens | Tokens in the response |
| estimated_cost | Cost of this API call in USD |
| timestamp | Unix timestamp of the call |

---

## Configuration

All experiment parameters are set at the top of `run_experiment.py`:

```python
# Models
MODELS = {
    "gpt4": "openai/gpt-4",
    "claude": "anthropic/claude-3.7-sonnet",
    "llama": "meta-llama/llama-3.3-70b-instruct",
}

# Pricing per million tokens
MODEL_PRICING = {
    "gpt4":   {"input": 30.0, "output": 60.0},
    "claude": {"input": 3.0,  "output": 15.0},
    "llama":  {"input": 0.0,  "output": 0.0},
}

# Experiment scale
num_problems = 200
samples_per_condition = 10
max_tokens = 2000
temperature = 0.7
```

---

## Notes

- The experiment script has **resume capability** — if interrupted, re-run the same command
  and it will skip already-completed calls automatically
- Run with `caffeinate -i` on Mac to prevent the system from sleeping during long runs
- The annotation script uses **temperature=0.0** for deterministic, consistent labeling
- Errors (network timeouts) are distributed randomly across models/framings and do not
  affect results
- Using Claude to annotate Claude's own responses is a known limitation discussed in
  the paper's limitations section