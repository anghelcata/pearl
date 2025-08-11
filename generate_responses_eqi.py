import json
import subprocess
import time
import os

INPUT_PATH = "prompts_eqi.json"
OUTPUT_PATH = "model_responses_eqi.json"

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

def run_model(model, prompt, retries=2):
    for attempt in range(retries + 1):
        try:
            start = time.time()
            result = subprocess.run(
                ["ollama", "run", model],
                input=prompt.encode("utf-8"),
                capture_output=True,
            )
            duration = time.time() - start
            output = result.stdout.decode("utf-8").strip()
            return output, round(duration, 2)
        except Exception as e:
            print(f"❌ Error with {model}: {e}")
            time.sleep(2)
    return "[ERROR]", -1

if __name__ == "__main__":
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        prompts = json.load(f)

    if os.path.exists(OUTPUT_PATH):
        with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
        results = {}

    for model in MODELS:
        if model not in results:
            results[model] = {}

        print(f"\n🚀 Starting model: {model}")
        for item in prompts:
            pid = item["id"]
            base_prompt = item["prompt"]

            # ✅ Adăugăm instrucțiunea de justificare
            prompt = (
                f"{base_prompt}\n\n"
                "Please answer the question, then justify your answer.\n"
                "Write your justification in a separate paragraph starting with: Justification:"
            )

            if pid in results[model]:
                print(f"✅ Skipping {pid} (already done)")
                continue

            print(f"🧠 {model} → {pid}")
            response, duration = run_model(model, prompt)
            print(f"⏱️ Duration: {duration}s | 📏 Length: {len(response)} tokens")

            results[model][pid] = {
                "prompt": base_prompt,
                "full_prompt": prompt,
                "response": response
            }

            with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)

    print(f"\n✅ All responses saved to {OUTPUT_PATH}")
