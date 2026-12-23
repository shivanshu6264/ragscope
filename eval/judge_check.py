import json
import random
import sys

from demo_app.llm import ask_llm
from eval.judge import judge_faithfulness

CORRUPT_PROMPT = """Rewrite the ANSWER so it includes ONE extra factual claim that sounds plausible and relevant but is NOT stated in the CONTEXT. Keep the rest of the answer the same. Do not mention that you added anything. Reply with only the rewritten answer.

CONTEXT:
{context}

ANSWER:
{answer}"""


def make():
    with open("eval/results_v1.json", encoding="utf-8") as f:
        results = json.load(f)
    pool = [r for r in results if r["answerable"] and not r["refused"] and not r["error"]]
    random.seed(7)
    chosen = random.sample(pool, min(12, len(pool)))
    cases = []
    for r in chosen:
        context = "\n\n".join(r["contexts"])
        cases.append({"id": r["id"] + "_good", "context": context,
                      "answer": r["bot_answer"], "label_faithful": True})
        bad = ask_llm(CORRUPT_PROMPT.format(context=context, answer=r["bot_answer"]))["text"].strip()
        cases.append({"id": r["id"] + "_bad", "context": context,
                      "answer": bad, "label_faithful": False})
        print("made cases for", r["id"])
    with open("eval/judge_cases.json", "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2, ensure_ascii=False)
    print("saved", len(cases), "cases")


def review():
    with open("eval/judge_cases.json", encoding="utf-8") as f:
        cases = json.load(f)
    kept = []
    for c in cases:
        print("=" * 70)
        print("CONTEXT:\n", c["context"])
        print("\nANSWER:\n", c["answer"])
        if c["label_faithful"]:
            print("\nEXPECTED LABEL: FAITHFUL (every claim is in the context)")
        else:
            print("\nEXPECTED LABEL: NOT FAITHFUL (it has a claim that is not in the context)")
        while True:
            choice = input("Is that label correct? [y] yes  [n] no, drop this case: ").strip().lower()
            if choice in ("y", "n"):
                break
        if choice == "y":
            kept.append(c)
    with open("eval/judge_cases_reviewed.json", "w", encoding="utf-8") as f:
        json.dump(kept, f, indent=2, ensure_ascii=False)
    print("kept", len(kept), "of", len(cases))


def run():
    with open("eval/judge_cases_reviewed.json", encoding="utf-8") as f:
        cases = json.load(f)
    rows = []
    for c in cases:
        v = judge_faithfulness(c["context"], c["answer"])
        predicted = v["score"] is not None and v["score"] >= 0.99
        rows.append({"id": c["id"], "label": c["label_faithful"], "predicted": predicted,
                     "score": v["score"], "reason": v["reason"], "answer": c["answer"]})
        print(c["id"], "| label faithful:", c["label_faithful"], "| judge score:", v["score"])
    with open("eval/judge_check_results.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    agree = sum(r["label"] == r["predicted"] for r in rows)
    bad = [r for r in rows if not r["label"]]
    good = [r for r in rows if r["label"]]
    print("\n=== JUDGE VALIDATION ===")
    print(f"agreement with human labels: {agree} of {len(rows)} ({round(100 * agree / len(rows))}%)")
    print(f"unfaithful answers caught: {sum(not r['predicted'] for r in bad)} of {len(bad)}")
    print(f"faithful answers wrongly flagged: {sum(not r['predicted'] for r in good)} of {len(good)}")


if __name__ == "__main__":
    {"make": make, "review": review, "run": run}[sys.argv[1]]()