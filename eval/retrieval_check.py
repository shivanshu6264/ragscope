import json

with open("eval/golden_reviewed.json", encoding="utf-8") as f:
    golden = {g["id"]: g for g in json.load(f)}
with open("data/chunks.json", encoding="utf-8") as f:
    chunks = json.load(f)
with open("eval/results_v1.json", encoding="utf-8") as f:
    results = json.load(f)

total = 0
ranks = []
for r in results:
    g = golden[r["id"]]
    if not g["answerable"] or r["error"]:
        continue
    total += 1
    source = chunks[g["source_chunk_index"]]
    if source in r["contexts"]:
        rank = r["contexts"].index(source) + 1
        ranks.append(rank)
        print(r["id"], "source chunk found at rank", rank)
    else:
        print(r["id"], "SOURCE CHUNK NOT RETRIEVED | refused:", r["refused"], "|", r["question"])

print("\n=== RETRIEVAL HIT RATE ===")
print(f"source chunk in top 4: {len(ranks)} of {total} ({round(100 * len(ranks) / total)}%)")
print(f"found at rank 1: {sum(1 for x in ranks if x == 1)} of {total}")
print("average rank when found:", round(sum(ranks) / len(ranks), 2))