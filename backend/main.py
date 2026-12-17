from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from backend import db

app = FastAPI(title="RAGScope")
db.init_db()


class TraceIn(BaseModel):
    id: str
    timestamp: str
    name: str
    question: str | None = None
    answer: str | None = None
    contexts: list[str] = []
    scores: list[float] = []
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    total_ms: int = 0
    error: str | None = None


@app.post("/traces")
def create_trace(trace: TraceIn):
    db.insert_trace(trace.model_dump())
    return {"ok": True}


@app.get("/traces")
def list_traces(limit: int = 50):
    return db.list_traces(limit)


@app.get("/traces/{trace_id}")
def get_trace(trace_id: str):
    trace = db.get_trace(trace_id)
    if trace is None:
        raise HTTPException(status_code=404, detail="Trace not found")
    return trace


@app.get("/stats")
def get_stats():
    return db.stats()