import json

with open("eval/golden.json", encoding="utf-8") as f:
    items = json.load(f)
with open("data/chunks.json", encoding="utf-8") as f:
    chunks = json.load(f)

kept = []
for item in items:
    if not item["answerable"]:
        kept.append(item)
        continue
    print("=" * 70)
    print(item["id"])
    print("SOURCE TEXT:\n", chunks[item["source_chunk_index"]])
    print("\nQUESTION:", item["question"])
    print("ANSWER:", item["reference_answer"])
    while True:
        choice = input("\n[y] keep   [n] delete   [e] type a better answer: ").strip().lower()
        if choice in ("y", "n", "e"):
            break
    if choice == "y":
        kept.append(item)
    elif choice == "e":
        new = input("Type the correct answer: ").strip()
        if new:
            item["reference_answer"] = new
        kept.append(item)

with open("eval/golden_reviewed.json", "w", encoding="utf-8") as f:
    json.dump(kept, f, indent=2, ensure_ascii=False)
print("\nSaved", len(kept), "items to eval/golden_reviewed.json")