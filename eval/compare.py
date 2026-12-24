import json
import sys

with open("eval/golden_reviewed.json", encoding="utf-8") as f:
    golden = {g["id"]: g for g in json.load(f)}
with open("data/chunks.json", encoding="utf-8") as f:
    chunks = json.load(f)


def summarize(version: str) -> dict:
    with open(f"eval/results_{version}.json", encoding="utf-8") as f:
        rows = json.load(f)
    ok = [r for r in rows if not r["error"]]
    ans = [r for r in ok if r["answerable"]]
    unans = [r for r in ok if not r["answerable"]]
    faith = [r["faithfulness"] for r in ok if r["faithfulness"] is not None]
    prec = [r["context_precision"] for r in ans if r.get("context_precision") is not None]
    hits = sum(1 for r in ans
               if chunks[golden[r["id"]]["source_chunk_index"]] in r["contexts"])
    return {
        "questions run ok": f"{len(ok)} of {len(rows)}",
        "avg faithfulness": round(sum(faith) / len(faith), 3),
        "avg context precision": round(sum(prec) / len(prec), 3) if prec else "n/a",
        "retrieval hit rate": f"{hits} of {len(ans)} ({round(100 * hits / len(ans))}%)",
        "correct refusals": f"{sum(r['refused'] for r in unans)} of {len(unans)}",
        "wrong refusals": f"{sum(r['refused'] for r in ans)} of {len(ans)}",
        "avg input tokens": round(sum(r["input_tokens"] for r in ok) / len(ok)),
        "avg latency ms": round(sum(r["latency_ms"] for r in ok) / len(ok)),
    }


a, b = sys.argv[1], sys.argv[2]
sa, sb = summarize(a), summarize(b)
print(f"{'metric':26}{a:>16}{b:>16}")
for key in sa:
    print(f"{key:26}{str(sa[key]):>16}{str(sb[key]):>16}")