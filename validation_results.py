import pandas as pd

def calculate_agreement():
    df = pd.read_csv('validation_sample.csv')
    checked = df[df['manual_check'].notna()]

    if len(checked) == 0:
        print("No manual checks found yet. Fill in the manual_check column first.")
        return

    correct = (checked['reasoning_strategy'] == checked['manual_check']).sum()
    total = len(checked)
    accuracy = correct / total * 100

    print(f"Manual Validation Results")
    print(f"=========================")
    print(f"Responses checked: {total}")
    print(f"Agreements: {correct}")
    print(f"Disagreements: {total - correct}")
    print(f"Accuracy: {accuracy:.1f}%")
    print()
    print("Disagreements by category:")
    disagree = checked[checked['reasoning_strategy'] != checked['manual_check']]
    for _, row in disagree.iterrows():
        print(f"  Auto: {row['reasoning_strategy']} | Manual: {row['manual_check']}")

if __name__ == "__main__":
    calculate_agreement()