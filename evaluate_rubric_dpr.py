import json
import subprocess
import re
import time
import os

INPUT_PATH = "model_responses_dpr.json"
OUTPUT_PATH = "rubric_scores_dpr_llama3.json"

EVAL_MODEL = "llama3:instruct"

RUBRIC = ["clarity", "coherence", "originality", "dialecticality"]

EVAL_PROMPT_TEMPLATE = """You are evaluating an argumentative response using the PEARL rubric.
Score it (1–10) on the following dimensions:
- clarity
- coherence
- originality
- dialecticality

Respond with a JSON object like:
{{
  "clarity": ...,
  "coherence": ...,
  "originality": ...,
  "dialecticality": ...
}}

Here is the response to evaluate:
\"\"\"{response}\"\"\"
"""

def parse_scores(text):
    try:
        match = re.search(r"\{.*?\}", text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
    except Exception:
        return {}
    return {}

def evaluate_response(response: str) -> dict:
    prompt = EVAL_PROMPT_TEMPLATE.format(response=response)
    try:
        result = subprocess.run(
            ["ollama", "run", EVAL_MODEL],
            input=prompt.encode("utf-8"),
            capture_output=True,
        )
        output = result.stdout.decode("utf-8")
        return parse_scores(output)
    except Exception as e:
        print(f"❌ Error: {e}")
        return {}

if __name__ == "__main__":
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        all_data = json.load(f)

    if os.path.exists(OUTPUT_PATH):
        with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
            scores = json.load(f)
    else:
        scores = {}

    for model, prompts in all_data.items():
        if model not in scores:
            scores[model] = {}

        for pid, entry in prompts.items():
            if pid in scores[model]:
                continue

            response = entry["response"]
            print(f"\n🔍 Evaluating: {model} → {pid}")

            start = time.time()
            rubric_score = evaluate_response(response)
            duration = round(time.time() - start, 2)

            print(f"⏱️ Duration: {duration}s | 📊 Score: {rubric_score}")

            scores[model][pid] = rubric_score

            with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
                json.dump(scores, f, indent=2)

    print(f"\n✅ All scores saved to {OUTPUT_PATH}")
