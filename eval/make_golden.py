import json
import random
import re

from demo_app.llm import ask_llm

PROMPT = """You are building a test set for a question-answering system.
Read the passage and write ONE question that can be answered fully from this passage alone, plus the correct answer.
Rules:
- The question must be self-contained (never say "the passage" or "the text").
- The answer must be 1-3 sentences, using only facts from the passage.
- If the passage is only a list of links, references, or citations, reply with exactly: {{"skip": true}}
Reply with ONLY JSON like: {{"question": "...", "answer": "..."}}

Passage:
{passage}"""

UNANSWERABLE = [
    "Who won the 2018 football World Cup?",
    "What is the capital of Australia?",
    "How do I bake sourdough bread?",
    "What is the boiling point of ethanol?",
    "Who wrote the novel Pride and Prejudice?",
]


def parse_json(text: str):
    text = re.sub(r"```(?:json)?", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


if __name__ == "__main__":
    with open("data/chunks.json", encoding="utf-8") as f:
        chunks = json.load(f)

    random.seed(42)
    candidates = random.sample(range(len(chunks)), 45)
    items = []
    for i in candidates:
        if len(items) >= 28:
            break
        if len(chunks[i]) < 300:
            continue
        result = ask_llm(PROMPT.format(passage=chunks[i]))
        data = parse_json(result["text"])
        if not data or data.get("skip") or "question" not in data:
            print("skipped chunk", i)
            continue
        items.append({
            "id": f"q{len(items) + 1}",
            "question": data["question"],
            "reference_answer": data["answer"],
            "source_chunk_index": i,
            "answerable": True,
        })
        print(len(items), data["question"])

    for q in UNANSWERABLE:
        items.append({
            "id": f"q{len(items) + 1}",
            "question": q,
            "reference_answer": "I don't know based on the provided documents.",
            "source_chunk_index": None,
            "answerable": False,
        })

    with open("eval/golden.json", "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)
    print("saved", len(items), "items to eval/golden.json")