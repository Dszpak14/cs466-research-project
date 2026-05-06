import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency
import matplotlib.pyplot as plt
import matplotlib
from dotenv import load_dotenv
import os

load_dotenv()
matplotlib.use('Agg')

# Load annotated data
print("Loading annotated data...")
df = pd.read_csv('experiment_results_annotated.csv')

# Clean up - remove errors and unknowns
df_clean = df[
    (df['reasoning_strategy'] != 'ERROR') &
    (df['reasoning_strategy'] != 'Unknown') &
    (df['reasoning_strategy'].notna())
].copy()

print(f"Total rows after cleaning: {len(df_clean)}")
print(f"Removed: {len(df) - len(df_clean)} rows (errors/unknowns)")


# ANALYSIS 1: Overall strategy distribution

print("\n--- Overall Strategy Distribution ---")
overall = df_clean['reasoning_strategy'].value_counts()
print(overall)
print(f"\nAs percentages:")
print((overall / len(df_clean) * 100).round(1))

# ANALYSIS 2: Strategy distribution by framing

print("\n--- Strategy Distribution by Framing ---")
framing_strategy = pd.crosstab(
    df_clean['framing'],
    df_clean['reasoning_strategy'],
    normalize='index'
) * 100
print(framing_strategy.round(1))


# ANALYSIS 3: Strategy distribution by model

print("\n--- Strategy Distribution by Model ---")
model_strategy = pd.crosstab(
    df_clean['model'],
    df_clean['reasoning_strategy'],
    normalize='index'
) * 100
print(model_strategy.round(1))


# ANALYSIS 4: Chi-square test - does framing affect strategy?

print("\n--- Chi-Square Test: Framing vs Strategy ---")
contingency_framing = pd.crosstab(
    df_clean['framing'],
    df_clean['reasoning_strategy']
)
chi2, p_value, dof, expected = chi2_contingency(contingency_framing)
print(f"Chi-square statistic: {chi2:.4f}")
print(f"P-value: {p_value:.6f}")
print(f"Degrees of freedom: {dof}")
if p_value < 0.05:
    print("RESULT: Statistically significant (p < 0.05)")
    print("Framing DOES significantly affect reasoning strategy")
else:
    print("RESULT: Not statistically significant (p >= 0.05)")
    print("Framing does NOT significantly affect reasoning strategy")


# ANALYSIS 5: Chi-square test - does model affect strategy?

print("\n--- Chi-Square Test: Model vs Strategy ---")
contingency_model = pd.crosstab(
    df_clean['model'],
    df_clean['reasoning_strategy']
)
chi2_model, p_value_model, dof_model, expected_model = chi2_contingency(contingency_model)
print(f"Chi-square statistic: {chi2_model:.4f}")
print(f"P-value: {p_value_model:.6f}")
print(f"Degrees of freedom: {dof_model}")
if p_value_model < 0.05:
    print("RESULT: Statistically significant (p < 0.05)")
    print("Model DOES significantly affect reasoning strategy")
else:
    print("RESULT: Not statistically significant (p >= 0.05)")
    print("Model does NOT significantly affect reasoning strategy")

# CHART 1: Overall strategy distribution

plt.figure(figsize=(10, 6))
colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63', '#9C27B0', '#00BCD4']
overall.plot(kind='bar', color=colors, edgecolor='black')
plt.title('Overall Reasoning Strategy Distribution', fontsize=16, fontweight='bold')
plt.xlabel('Reasoning Strategy', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('chart_overall_distribution.png', dpi=150)
plt.close()
print("\nSaved: chart_overall_distribution.png")


# CHART 2: Strategy by framing (heatmap style)

fig, ax = plt.subplots(figsize=(12, 6))
framing_strategy_counts = pd.crosstab(
    df_clean['framing'],
    df_clean['reasoning_strategy'],
    normalize='index'
) * 100

x = np.arange(len(framing_strategy_counts.columns))
width = 0.15
framings = framing_strategy_counts.index.tolist()

for i, framing in enumerate(framings):
    ax.bar(x + i * width, framing_strategy_counts.loc[framing],
           width, label=framing, alpha=0.85)

ax.set_xlabel('Reasoning Strategy', fontsize=12)
ax.set_ylabel('Percentage (%)', fontsize=12)
ax.set_title('Reasoning Strategy Distribution by Framing', fontsize=16, fontweight='bold')
ax.set_xticks(x + width * 2)
ax.set_xticklabels(framing_strategy_counts.columns, rotation=45, ha='right')
ax.legend(title='Framing')
plt.tight_layout()
plt.savefig('chart_by_framing.png', dpi=150)
plt.close()
print("Saved: chart_by_framing.png")


# CHART 3: Strategy by model

fig, ax = plt.subplots(figsize=(12, 6))
model_strategy_counts = pd.crosstab(
    df_clean['model'],
    df_clean['reasoning_strategy'],
    normalize='index'
) * 100

models = model_strategy_counts.index.tolist()
x = np.arange(len(model_strategy_counts.columns))
width = 0.25

for i, model in enumerate(models):
    ax.bar(x + i * width, model_strategy_counts.loc[model],
           width, label=model, alpha=0.85)

ax.set_xlabel('Reasoning Strategy', fontsize=12)
ax.set_ylabel('Percentage (%)', fontsize=12)
ax.set_title('Reasoning Strategy Distribution by Model', fontsize=16, fontweight='bold')
ax.set_xticks(x + width)
ax.set_xticklabels(model_strategy_counts.columns, rotation=45, ha='right')
ax.legend(title='Model')
plt.tight_layout()
plt.savefig('chart_by_model.png', dpi=150)
plt.close()
print("Saved: chart_by_model.png")


# CHART 4: Symbolic Manipulation % across framings per model

fig, ax = plt.subplots(figsize=(10, 6))
for model in ['gpt4', 'claude', 'llama']:
    model_df = df_clean[df_clean['model'] == model]
    framing_sym = model_df.groupby('framing').apply(
        lambda x: (x['reasoning_strategy'] == 'Symbolic Manipulation').sum() / len(x) * 100
    )
    ax.plot(framing_sym.index, framing_sym.values,
            marker='o', linewidth=2, markersize=8, label=model)

ax.set_xlabel('Framing', fontsize=12)
ax.set_ylabel('Symbolic Manipulation (%)', fontsize=12)
ax.set_title('Symbolic Manipulation Rate by Framing and Model', fontsize=16, fontweight='bold')
ax.legend(title='Model')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('chart_symbolic_by_framing_model.png', dpi=150)
plt.close()
print("Saved: chart_symbolic_by_framing_model.png")

print("\n✅ Analysis complete! All charts saved.")
print("\nFiles created:")
print("  - chart_overall_distribution.png")
print("  - chart_by_framing.png")
print("  - chart_by_model.png")
print("  - chart_symbolic_by_framing_model.png")