"""Compare two LLMs on the same questions and the same chunks. Only the LLM changes.

Writes compare_blind.md (answers A and B in random order, to grade without knowing the model)
and compare_key.json (which model is A or B, and the seconds for each answer)."""
import json, random, time
import ollama
from ask import answer, retrieve
from common import EMBED_MODEL

MODELS = ["qwen2.5-coder:7b", "qwen3.5:4b"]

if __name__ == "__main__":
    questions = json.load(open("questions.json", encoding="utf-8"))
    chunks = {q["id"]: retrieve(q["question"]) for q in questions}     # search once, same input for both
    results = {q["id"]: {} for q in questions}

    for model in MODELS:                              # one model at a time: the GPU has only 4 GB
        for loaded in ollama.ps().models:             # free the GPU, so both models start equal
            if loaded.model.removesuffix(":latest") in [EMBED_MODEL, *MODELS]:
                ollama.generate(model=loaded.model, keep_alive=0)
        time.sleep(3)
        answer("Warm up", [], model)                  # do not count the time to load the model
        for q in questions:
            start = time.perf_counter()
            text = answer(q["question"], chunks[q["id"]], model)
            results[q["id"]][model] = {"text": text, "seconds": time.perf_counter() - start}
        for m in ollama.ps().models:
            print(f"{m.model}: {m.size_vram / m.size:.0%} on the GPU")
        mean = sum(r[model]["seconds"] for r in results.values()) / len(results)
        print(f"{model:<20} {mean:.1f} s per answer", flush=True)

    key = {}
    with open("compare_blind.md", "w", encoding="utf-8") as f:
        for q in questions:
            order = random.sample(MODELS, 2)
            key[q["id"]] = {letter: {"model": m, "seconds": round(results[q["id"]][m]["seconds"], 1)}
                            for letter, m in zip("AB", order)}
            f.write(f"## {q['id']} {q['question']}\nExpected: {q['answer']} {q['articles']}\n\n")
            for letter, m in zip("AB", order):
                f.write(f"**{letter}:** {results[q['id']][m]['text']}\n\n")
    json.dump(key, open("compare_key.json", "w"), indent=1)
