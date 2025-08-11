import json
import pandas as pd
from evaluation.metrics import compute_cs  # must accept dict[pid] → rubric_scores

# Load CS scores from llama3 evaluator
with open("rubric_scores_cs_llama3.json", "r", encoding="utf-8") as f:
    llama3_scores = json.load(f)

# Load CS scores from GPT-4 evaluator
with open("rubric_scores_cs_gpt4.json", "r", encoding="utf-8") as f:
    gpt4_scores = json.load(f)

results = []

for model in llama3_scores:
    cs_llama3 = compute_cs(llama3_scores[model])  # expects {pid: rubric_scores}
    cs_gpt4 = compute_cs(gpt4_scores.get(model, {}))  # fallback empty dict
    delta = round(cs_gpt4 - cs_llama3, 3)

    results.append({
        "Model": model,
        "CS_llama3": cs_llama3,
        "CS_gpt4": cs_gpt4,
        "Delta_GPT4_minus_llama3": delta
    })

df = pd.DataFrame(results)
df.to_csv("cs_scores_comparison.csv", index=False)
print(df)
