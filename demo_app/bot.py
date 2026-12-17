from sdk.tracer import trace
from demo_app.llm import ask_llm
from demo_app.rag import load_or_build_index, retrieve

PROMPT = """Answer the question using ONLY the context below.
If the answer is not in the context, say: "I don't know based on the provided documents."

Context:
{context}

Question: {question}
Answer:"""

chunks, vecs = load_or_build_index()

@trace("rag_answer")
def answer(question: str, k: int = 4) -> dict:
    hits = retrieve(question, chunks, vecs, k=k)
    context = "\n\n".join(text for text, _ in hits)
    result = ask_llm(PROMPT.format(context=context, question=question))
    return {
        "question": question,
        "answer": result["text"],
        "contexts": [text for text, _ in hits],
        "scores": [score for _, score in hits],
        "input_tokens": result["input_tokens"],
        "output_tokens": result["output_tokens"],
        "latency_ms": result["latency_ms"],
    }


if __name__ == "__main__":
    for q in ["What is overfitting?",
              "How does gradient descent work?",
              "Who won the 2018 football World Cup?"]:
        r = answer(q)
        print("Q:", q)
        print("A:", r["answer"])
        print("tokens:", r["input_tokens"], "/", r["output_tokens"], "| latency:", r["latency_ms"], "ms")
        print("---")