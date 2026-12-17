import json
import os
import time
import uuid
import urllib.request
from datetime import datetime, timezone
from functools import wraps

TRACE_FILE = os.path.join("data", "traces.jsonl")
BACKEND_URL = os.getenv("RAGSCOPE_URL", "http://127.0.0.1:8000")


def save_to_file(record: dict) -> None:
    os.makedirs(os.path.dirname(TRACE_FILE), exist_ok=True)
    with open(TRACE_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def save_trace(record: dict) -> None:
    try:
        req = urllib.request.Request(
            BACKEND_URL + "/traces",
            data=json.dumps(record).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=2).close()
    except Exception:
        save_to_file(record)  # server down: don't lose the trace


def trace(name: str):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            record = {
                "id": str(uuid.uuid4()),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "name": name,
                "input": {
                    "args": [repr(a) for a in args],
                    "kwargs": {k: repr(v) for k, v in kwargs.items()},
                },
                "error": None,
            }
            start = time.perf_counter()
            try:
                result = func(*args, **kwargs)
                record.update(result)
                return result
            except Exception as e:
                record["error"] = f"{type(e).__name__}: {e}"
                raise
            finally:
                record["total_ms"] = round((time.perf_counter() - start) * 1000)
                save_trace(record)
        return wrapper
    return decorator