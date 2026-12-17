import json
from backend import db

db.init_db()
count = 0
with open("data/traces.jsonl", encoding="utf-8") as f:
    for line in f:
        db.insert_trace(json.loads(line))
        count += 1
print("imported", count, "traces")