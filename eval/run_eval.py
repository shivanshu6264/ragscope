import json
import sys

from demo_app.bot import answer
from eval.judge import judge_faithfulness

REFUSAL = "i don't know based on the provided documents"


def run(version: str,k: int = 4) -> None:
    with open("eval/golden_reviewed.json", encoding="utf-8") as f:
        golden = json.load(f)

    results = []
    for n, item in enumerate(golden, 1):
        try:
            r = answer(item["question"], k=k)
            context = "\n\n".join(r["contexts"])
            verdict = judge_faithfulness(context, r["answer"])
            row = {
                "id": item["id"],
                "question": item["question"],
                "answerable": item["answerable"],
                "reference_answer": item["reference_answer"],
                "bot_answer": r["answer"],
                "contexts": r["contexts"],
                "faithfulness": verdict["score"],
                "reason": verdict["reason"],
                "refused": REFUSAL in r["answer"].lower(),
                "latency_ms": r["latency_ms"],
                "input_tokens": r["input_tokens"],
                "output_tokens": r["output_tokens"],
                "error": None,
            }
        except Exception as e:
            row = {"id": item["id"], "question": item["question"],
                   "answerable": item["answerable"], "faithfulness": None,
                   "error": f"{type(e).__name__}: {e}"}
        results.append(row)
        print(f"{n}/{len(golden)}", item["id"], "faithfulness:", row.get("faithfulness"))

    with open(f"eval/results_{version}.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    ok = [r for r in results if not r["error"]]
    scored = [r["faithfulness"] for r in ok if r["faithfulness"] is not None]
    unanswerable = [r for r in ok if not r["answerable"]]
    answerable = [r for r in ok if r["answerable"]]
    print("\n=== SUMMARY", version, "===")
    print("questions run OK:", len(ok), "of", len(results))
    print("average faithfulness:", round(sum(scored) / len(scored), 3) if scored else "n/a")
    print("correct refusals on unanswerable:", sum(r["refused"] for r in unanswerable), "of", len(unanswerable))
    print("wrong refusals on answerable:", sum(r["refused"] for r in answerable), "of", len(answerable))
    print("average latency ms:", round(sum(r["latency_ms"] for r in ok) / len(ok)) if ok else "n/a")


if __name__ == "__main__":
        version = sys.argv[1] if len(sys.argv) > 1 else "v1"
        k = int(sys.argv[2]) if len(sys.argv) > 2 else 4
        run(version, k)