import json
import os
import sqlite3

DB_PATH = os.path.join("data", "ragscope.db")


def get_conn() -> sqlite3.Connection:
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_conn()
    conn.execute(
        """CREATE TABLE IF NOT EXISTS traces (
            id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            name TEXT NOT NULL,
            question TEXT,
            answer TEXT,
            contexts TEXT,
            scores TEXT,
            input_tokens INTEGER,
            output_tokens INTEGER,
            latency_ms INTEGER,
            total_ms INTEGER,
            error TEXT
        )"""
    )
    conn.commit()
    conn.close()


def insert_trace(t: dict) -> None:
    conn = get_conn()
    conn.execute(
        "INSERT OR REPLACE INTO traces VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            t["id"], t["timestamp"], t["name"], t.get("question"), t.get("answer"),
            json.dumps(t.get("contexts", [])), json.dumps(t.get("scores", [])),
            t.get("input_tokens", 0), t.get("output_tokens", 0),
            t.get("latency_ms", 0), t.get("total_ms", 0), t.get("error"),
        ),
    )
    conn.commit()
    conn.close()


def _row_to_dict(row) -> dict:
    d = dict(row)
    d["contexts"] = json.loads(d["contexts"] or "[]")
    d["scores"] = json.loads(d["scores"] or "[]")
    return d


def list_traces(limit: int = 50) -> list[dict]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM traces ORDER BY timestamp DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [_row_to_dict(r) for r in rows]


def get_trace(trace_id: str):
    conn = get_conn()
    row = conn.execute("SELECT * FROM traces WHERE id = ?", (trace_id,)).fetchone()
    conn.close()
    return _row_to_dict(row) if row else None


def stats() -> dict:
    conn = get_conn()
    rows = conn.execute(
        "SELECT latency_ms, input_tokens, output_tokens, error FROM traces"
    ).fetchall()
    conn.close()
    ok = sorted(r["latency_ms"] for r in rows if not r["error"])
    n = len(ok)
    return {
        "total_traces": len(rows),
        "error_count": sum(1 for r in rows if r["error"]),
        "avg_latency_ms": round(sum(ok) / n) if n else 0,
        "p95_latency_ms": ok[min(n - 1, int(n * 0.95))] if n else 0,
        "total_input_tokens": sum(r["input_tokens"] or 0 for r in rows),
        "total_output_tokens": sum(r["output_tokens"] or 0 for r in rows),
    }