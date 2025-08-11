import json
import os
import subprocess
import time
import re

INPUT_RESPONSES = "model_responses_eqi.json"
RUBRIC_PATH = "rubrics/explanation.json"
OUTPUT_FILE = "rubric_scores_eqi_llama3.json"

EVALUATOR_MODEL = "llama3:instruct"

def extract_justification(text):
    index = text.lower().rfind("justification:")
    if index == -1:
        return ""
    return text[index:].strip()

def run_llm_eval(model, rubric_prompt):
    try:
        start = time.time()
        result = subprocess.run(
            ["ollama", "run", model],
            input=rubric_prompt.encode("utf-8"),
            capture_output=True,
        )
        duration = time.time() - start
        output = result.stdout.decode("utf-8").strip()
        return output, round(duration, 2)
    except Exception as e:
        print(f"❌ Evaluation error: {e}")
        return "", -1

def format_rubric_prompt(justification, rubric):
    dimensions = "\n".join([f"- {c['name']}: {c['description']}" for c in rubric["criteria"]])
    return (
        f"You are a rubric-based evaluator.\n\n"
        f"Evaluate the following explanation based on these criteria:\n{dimensions}\n\n"
        f"Explanation:\n{justification}\n\n"
        f"Respond with a JSON object of scores for each dimension from 1 to 10."
    )

def parse_scores(raw_output):
    try:
        match = re.search(r"\{[\s\S]+?\}", raw_output)
        if not match:
            return None
        raw_json = match.group(0)
        parsed = json.loads(raw_json)

        scores = {}
        for key, value in parsed.items():
            if isinstance(value, dict) and "score" in value:
                scores[key] = value["score"]
            else:
                scores[key] = value
        return scores
    except:
        return None

def empty_score_block():
    return {
        "clarity": None,
        "accuracy": None,
        "usefulness": None
    }

def main():
    with open(INPUT_RESPONSES, "r", encoding="utf-8") as f:
        responses = json.load(f)

    with open(RUBRIC_PATH, "r", encoding="utf-8") as f:
        rubric = json.load(f)

    results = {}

    for model, prompts in responses.items():
        results[model] = {}
        print(f"\n🔍 Evaluating model: {model}")
        for pid, entry in prompts.items():
            full_text = entry.get("response", "")
            justification = extract_justification(full_text)

            if not justification:
                print(f"⚠️ No justification found for {model} / {pid}")
                results[model][pid] = empty_score_block()
                continue

            prompt = format_rubric_prompt(justification, rubric)
            print(f"🔎 {model} → {pid}")
            output, duration = run_llm_eval(EVALUATOR_MODEL, prompt)

            parsed = parse_scores(output)
            if parsed:
                results[model][pid] = parsed
                print(f"✅ In {duration}s → {parsed}")
            else:
                results[model][pid] = empty_score_block()
                print(f"⚠️ Failed to parse output")
                print("🔎 Raw output:\n", output)

            with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)

    print(f"\n✅ Evaluation saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
