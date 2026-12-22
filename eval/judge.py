import json
import re

from demo_app.llm import ask_llm

FAITHFULNESS_PROMPT = """You are a strict evaluator. Check whether an ANSWER is faithful to the CONTEXT.
An answer is faithful only if every factual claim in it is supported by the context.
Ignore whether the answer is true in the real world: judge ONLY against the context.
If the answer says it does not know, and the context truly lacks the information, it is faithful.

CONTEXT:
{context}

ANSWER:
{answer}

Reply with ONLY JSON like:
{{"supported_claims": 3, "total_claims": 4, "score": 0.75, "reason": "one short sentence"}}
score = supported_claims / total_claims (use 1.0 if the answer makes no factual claims)."""


def parse_json(text: str):
    text = re.sub(r"```(?:json)?", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def judge_faithfulness(context: str, answer: str) -> dict:
    result = ask_llm(FAITHFULNESS_PROMPT.format(context=context, answer=answer))
    data = parse_json(result["text"])
    if not data or "score" not in data:
        return {"score": None, "reason": "judge output not parseable"}
    return {"score": float(data["score"]), "reason": data.get("reason", "")}


if __name__ == "__main__":
    context = "Overfitting occurs when a model memorizes training data instead of learning to generalize."
    print(judge_faithfulness(context, "Overfitting is when a model memorizes training data."))
    print(judge_faithfulness(context, "Overfitting is when a model memorizes training data. It was first described in 1950 by Alan Turing."))