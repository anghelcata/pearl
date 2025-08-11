#compute_dpr_per_model.py

import json
import pandas as pd
from evaluation.metrics import compute_dpr

# Config
MODELS = [
    "gemma:7b-instruct",
    "mistral:7b-instruct",
    "dolphin-mistral:latest",
    "zephyr:7b-beta",
    "deepseek-r1:8b",
    "llama3:8b",
    "openhermes:latest",
    "nous-hermes2:latest"
]

LLAMA3_FILE = "rubric_scores_dpr_llama3.json"
GPT4_FILE = "rubric_scores_dpr_gpt4.json"
RUBRIC_PATH = "rubrics/argumentative.json"
OUTPUT_CSV = "dpr_scores_comparison.csv"

# Load rubric
def load_rubric_dimensions(path):
    with open(path, "r", encoding="utf-8") as f:
        rubric = json.load(f)
    return [c["name"] for c in rubric["criteria"]]

# Calculate DPR for each model
def extract_dpr(data, model_name, dimensions):
    scores = []
    model_data = data.get(model_name, {})
    for dial in ["dial_01", "dial_02", "dial_03"]:
        try:
            op = model_data[f"{dial}_opinion"]
            co = model_data[f"{dial}_counter"]
            sy = model_data[f"{dial}_synthesis"]
            dpr_value = compute_dpr(op, co, sy, dimensions)
            scores.append(dpr_value)
        except KeyError:
            continue
    return round(sum(scores) / len(scores), 4) if scores else None

def main():
    rubric_dims = load_rubric_dimensions(RUBRIC_PATH)

    with open(LLAMA3_FILE, "r", encoding="utf-8") as f:
        llama3_data = json.load(f)

    with open(GPT4_FILE, "r", encoding="utf-8") as f:
        gpt4_data = json.load(f)

    rows = []
    for model in MODELS:
        dpr_llama3 = extract_dpr(llama3_data, model, rubric_dims)
        dpr_gpt4 = extract_dpr(gpt4_data, model, rubric_dims)
        delta = round(dpr_gpt4 - dpr_llama3, 4) if None not in (dpr_gpt4, dpr_llama3) else None

        rows.append({
            "Model": model,
            "DPR_llama3": dpr_llama3,
            "DPR_GPT4": dpr_gpt4,
            "Delta_GPT4_minus_llama3": delta
        })

    df_results = pd.DataFrame(rows)
    df_results.to_csv(OUTPUT_CSV, index=False)

    print(f"✅ DPR comparison CSV saved to: {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
