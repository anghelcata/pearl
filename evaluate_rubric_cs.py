import subprocess
import json
import re
import os
import time

INPUT_PATH = "model_responses_cs.json"
OUTPUT_PATH = "rubric_scores_cs_llama3.json"

EVAL_PROMPT_TEMPLATE = """You are an evaluator scoring a model's answer using the PEARL argumentative rubric.

The response below was generated for one of several paraphrased versions of the same question. While you should evaluate this response independently, please apply the rubric criteria consistently across such variations.

Rate the response on the following criteria from 1 to 10 (no explanations, just JSON):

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
\"\"\"
{response}
\"\"\"
"""

def evaluate_response(response):
    prompt = EVAL_PROMPT_TEMPLATE.format(response=response)
    start = time.time()
    result = subprocess.run(
        ["ollama", "run", "llama3:instruct"],
        input=prompt.encode("utf-8"),
        capture_output=True
    )
    duration = round(time.time() - start, 2)
    raw_output = result.stdout.decode("utf-8").strip()

    match = re.search(r"{[^{}]*clarity[^{}]*}", raw_output, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0)), duration
        except json.JSONDecodeError:
            pass

    print("⚠️ Failed to parse output:\n", raw_output)
    return {}, duration

if __name__ == "__main__":
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        responses = json.load(f)

    if os.path.exists(OUTPUT_PATH):
        with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
            all_scores = json.load(f)
    else:
        all_scores = {}

    for model, entries in responses.items():
        if model not in all_scores:
            all_scores[model] = {}

        for pid, data in entries.items():
            if pid in all_scores[model]:
                print(f"✅ Skipping {model} → {pid}")
                continue

            print(f"🔍 Evaluating {model} → {pid}")
            score, duration = evaluate_response(data["response"])
            print(f"⏱️ {duration}s | 📊 Score: {score}")
            all_scores[model][pid] = score

            with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
                json.dump(all_scores, f, indent=2)

    print(f"\n✅ All scores saved to {OUTPUT_PATH}")
