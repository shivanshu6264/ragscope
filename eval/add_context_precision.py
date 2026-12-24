import json
import sys
VERSION = sys.argv[1] if len(sys.argv) > 1 else "v1"
from demo_app.llm import ask_llm
from eval.judge import parse_json

PROMPT = """You are evaluating a retrieval system.
For each numbered CHUNK, decide whether it contains information that is useful for answering the QUESTION.
A chunk that is only a list of links, references, or unrelated text is NOT useful.

QUESTION: {question}

{chunks}

Reply with ONLY JSON like: {{"relevant": [true, false, true, true]}}
One entry per chunk, in order."""

with open(f"eval/results_{VERSION}.json", encoding="utf-8") as f:
    results = json.load(f)

scored = []
for row in results:
    if row["error"] or not row["answerable"]:
        continue
    chunks = "\n\n".join(f"CHUNK {i + 1}:\n{c}" for i, c in enumerate(row["contexts"]))
    out = ask_llm(PROMPT.format(question=row["question"], chunks=chunks))
    data = parse_json(out["text"])
    flags = data.get("relevant") if data else None
    if isinstance(flags, list) and len(flags) == len(row["contexts"]):
        row["chunk_relevance"] = flags
        row["context_precision"] = sum(bool(x) for x in flags) / len(flags)
        scored.append(row)
    else:
        row["context_precision"] = None
    print(row["id"], row["context_precision"])

with open(f"eval/results_{VERSION}.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

vals = [r["context_precision"] for r in scored]
print("\n=== CONTEXT PRECISION (answerable questions) ===")
print("scored:", len(vals), "| average:", round(sum(vals) / len(vals), 3))
print("questions where half or more of the chunks were not useful:")
for r in scored:
    if r["context_precision"] <= 0.5:
        print(" ", r["id"], r["context_precision"], r["question"])