# compute_eqi_per_model.py

import json
import pandas as pd
from evaluation.metrics import compute_eqi  # Updated EQI function: supports single or multiple explanations

# Load EQI scores from llama3 evaluator
with open("rubric_scores_eqi_llama3.json", "r", encoding="utf-8") as f:
    llama3_scores = json.load(f)

# Load EQI scores from GPT-4 evaluator
with open("rubric_scores_eqi_gpt4.json", "r", encoding="utf-8") as f:
    gpt4_scores = json.load(f)

# Compute and compare EQI scores for each model
results = []

for model in llama3_scores.keys():
    eqi_llama3 = compute_eqi(llama3_scores[model])  # now handles dict of explanations
    eqi_gpt4 = compute_eqi(gpt4_scores.get(model, {}))  # safe default if model missing
    delta = round(eqi_gpt4 - eqi_llama3, 3)

    results.append({
        "Model": model,
        "EQI_llama3": eqi_llama3,
        "EQI_gpt4": eqi_gpt4,
        "Delta_GPT4_minus_llama3": delta
    })

# Export results to CSV
df = pd.DataFrame(results)
df.to_csv("eqi_scores_comparison.csv", index=False)
print(df)
