import time
import subprocess
import ollama


QUESTION = "Explain what RAG is in one short paragraph."
MODELS = ["llama3.2:3b", "qwen3:8b"]

OLLAMA_DIR = r'C:\Users\username\AppData\Local\Programs\Ollama\\'
OLLAMA_EXE = "ollama.exe"

ollama_path = OLLAMA_DIR + OLLAMA_EXE

def show_ollama_ps():
    result = subprocess.run(
        [ollama_path, "ps"],
        capture_output=True,
        text=True,
    )

    print("\n--- ollama ps ---")
    print(result.stdout.strip() or "(no models loaded)")
    print("-----------------")


for cycle in range(1, 6):
    print(f"\n{'=' * 60}")
    print(f"=== CYCLE {cycle} ===")
    print(f"{'=' * 60}")

    for model in MODELS:
        print(f"\n>>> Starting model: {model}")

        show_ollama_ps()

        start = time.perf_counter()

        response = ollama.chat(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": QUESTION,
                }
            ],
        )

        elapsed = time.perf_counter() - start

        print(f"\n[{model}] Response time: {elapsed:.2f} sec")
        print(response["message"]["content"])

        print("\n>>> Model state after response:")
        show_ollama_ps()

    print("\nSleeping 10 seconds before next cycle...")
    time.sleep(10)