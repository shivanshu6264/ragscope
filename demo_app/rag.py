import os
import json
import numpy as np
from dotenv import load_dotenv
from google import genai
import time
from google.genai import errors

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
EMBED_MODEL = "gemini-embedding-001"

def load_documents(folder: str) -> dict:
    docs = {}
    for name in os.listdir(folder):
        if name.endswith(".txt"):
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                docs[name] = f.read()
    return docs

def chunk_text(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    chunks = []
    step = size - overlap
    for start in range(0, len(text), step):
        piece = text[start:start + size].strip()
        if piece:
            chunks.append(piece)
    return chunks

def embed(texts: list[str]) -> np.ndarray:
    vectors = []
    for i in range(0, len(texts), 50):
        batch = texts[i:i + 50]
        while True:
            try:
                response = client.models.embed_content(model=EMBED_MODEL, contents=batch)
                break
            except errors.ClientError as e:
                if e.code == 429:
                    print("Rate limit hit, waiting 40 seconds...")
                    time.sleep(40)
                else:
                    raise
        vectors.extend(item.values for item in response.embeddings)
        print(f"embedded {min(i + 50, len(texts))}/{len(texts)}")
    return np.array(vectors)
def cosine_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    dots = matrix @ query_vec
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vec)
    return dots / norms

def retrieve(question: str, chunks: list[str], chunk_vecs: np.ndarray, k: int = 4):
    q = embed([question])[0]
    scores = cosine_similarity(q, chunk_vecs)
    top = np.argsort(scores)[::-1][:k]
    return [(chunks[i], float(scores[i])) for i in top]

def load_or_build_index(folder: str = "data"):
    vec_path = os.path.join(folder, "index.npy")
    chunk_path = os.path.join(folder, "chunks.json")
    if os.path.exists(vec_path) and os.path.exists(chunk_path):
        with open(chunk_path, encoding="utf-8") as f:
            return json.load(f), np.load(vec_path)
    chunks = []
    for text in load_documents(folder).values():
        chunks.extend(chunk_text(text))
    vecs = embed(chunks)
    np.save(vec_path, vecs)
    with open(chunk_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f)
    return chunks, vecs

if __name__ == "__main__":
    chunks, vecs = load_or_build_index()
    for q in ["What is overfitting?",
              "What is retrieval-augmented generation?",
              "How does gradient descent work?"]:
        print("QUESTION:", q)
        for text, score in retrieve(q, chunks, vecs):
            print("  ", round(score, 3), text[:120].replace("\n", " "))
        print()
        