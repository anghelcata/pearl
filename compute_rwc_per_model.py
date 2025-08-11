import json
import pandas as pd
from itertools import combinations
from evaluation.metrics import compute_rwc

def load_rubric_dimensions(path: str) -> list[str]:
    with open(path, "r") as f:
        rubric = json.load(f)
    return [c["name"] for c in rubric["criteria"]]

# Load rubric dimensions
TECHNICAL_DIMS = load_rubric_dimensions("rubrics/technical.json")
ARGUMENTATIVE_DIMS = load_rubric_dimensions("rubrics/argumentative.json")

# Load rubric scores
with open("rubric_scores_rwc_gpt4.json", "r") as f:
    gpt4_data = json.load(f)

with open("rubric_scores_rwc_llama3.json", "r") as f:
    llama3_data = json.load(f)

# Common models across evaluators
common_models = sorted(set(gpt4_data.keys()) & set(llama3_data.keys()))

# Results list
results = []

# For each pair of models
for model_a, model_b in combinations(common_models, 2):
    for rubric_type, dims in [("technical", TECHNICAL_DIMS), ("argumentative", ARGUMENTATIVE_DIMS)]:
        # Extract prompts evaluated by both models for the given rubric
        def extract_clean_scores(data):
            scores_a = data[model_a]
            scores_b = data[model_b]
            common_prompts = set(scores_a.keys()) & set(scores_b.keys())
            valid_prompts = [
                pid for pid in common_prompts
                if all(dim in scores_a[pid] and dim in scores_b[pid] for dim in dims)
                and scores_a[pid].get("rubric", rubric_type) == rubric_type
            ]
            a_clean = [{dim: scores_a[pid][dim] for dim in dims} for pid in valid_prompts]
            b_clean = [{dim: scores_b[pid][dim] for dim in dims} for pid in valid_prompts]
            return a_clean, b_clean

        a_gpt4, b_gpt4 = extract_clean_scores(gpt4_data)
        a_llama3, b_llama3 = extract_clean_scores(llama3_data)

        if not a_gpt4 or not a_llama3:
            continue

        rwc_gpt4 = compute_rwc(a_gpt4, b_gpt4, dims)
        rwc_llama3 = compute_rwc(a_llama3, b_llama3, dims)
        delta = rwc_gpt4 - rwc_llama3

        results.append({
            "rubric": rubric_type,
            "model_a": model_a,
            "model_b": model_b,
            "rwc_gpt4": rwc_gpt4,
            "rwc_llama3": rwc_llama3,
            "delta_gpt4_minus_llama3": delta
        })

# Export to CSV
df = pd.DataFrame(results)
df.to_csv("rwc_scores_comparison.csv", index=False)
print("Saved to rwc_scores_comparison.csv")
