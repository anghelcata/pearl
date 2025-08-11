# evaluate_rubric_rwc.py

import json
import os
import subprocess
import time
import re

INPUT_PATH = "model_responses_rwc.json"
OUTPUT_PATH = "rubric_scores_rwc_llama3.json"
RUBRIC_DIR = "rubrics/"
EVAL_MODEL = "llama3:instruct"

def load_rubric(rubric_name):
    rubric_path = os.path.join(RUBRIC_DIR, f"{rubric_name}.json")
    with open(rubric_path, "r", encoding="utf-8") as f:
        return json.load(f)

def format_prompt(response, rubric):
    criteria = "\n".join([f"- {c['name']}: {c['description']}" for c in rubric["criteria"]])
    return (
        f"You are evaluating a model's response using the PEARL rubric.\n"
        f"Score it from 1 to 10 on the following dimensions:\n{criteria}\n\n"
        f"Response:\n\"\"\"\n{response}\n\"\"\"\n\n"
        f"Return only a JSON object like:\n"
        f"{{\n  \"{rubric['criteria'][0]['name']}\": ..., ... \n}}\n"
    )

def parse_scores(raw_output):
    try:
        match = re.search(r"\{[\s\S]+?\}", raw_output)
        if not match:
            return None
        return json.loads(match.group(0))
    except Exception:
        return None

def evaluate_response(response, rubric):
    prompt = format_prompt(response, rubric)
    result = subprocess.run(
        ["ollama", "run", EVAL_MODEL],
        input=prompt.encode("utf-8"),
        capture_output=True,
    )
    output = result.stdout.decode("utf-8").strip()
    return parse_scores(output)

if __name__ == "__main__":
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        responses = json.load(f)

    all_scores = {}

    for model, prompts in responses.items():
        print(f"\n🔍 Evaluating model: {model}")
        all_scores[model] = {}

        for pid, entry in prompts.items():
            response = entry["response"]
            rubric_type = entry["rubric"]

            rubric = load_rubric(rubric_type)
            print(f"🧪 {pid} ({rubric_type})...", end=" ")

            start = time.time()
            scores = evaluate_response(response, rubric)
            duration = round(time.time() - start, 2)

            if scores:
                print(f"✅ {scores} ({duration}s)")
                all_scores[model][pid] = scores
            else:
                print("⚠️ Failed")
                all_scores[model][pid] = {}

            # save intermediate
            with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
                json.dump(all_scores, f, indent=2)

    print(f"\n✅ All scores saved to {OUTPUT_PATH}")
