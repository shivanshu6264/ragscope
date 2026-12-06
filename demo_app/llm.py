import os
import time
from dotenv import load_dotenv
from google import genai

load_dotenv()  # reads GEMINI_API_KEY from your .env file

MODEL = "gemini-3.6-flash"  # TODO: pick a current Gemini Flash model name from AI Studio

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def ask_llm(prompt: str) -> dict:
    start = time.perf_counter()

    response = client.models.generate_content(model=MODEL, contents=prompt)

    latency_ms = (time.perf_counter() - start) * 1000

    usage = response.usage_metadata
    return {
        "text": response.text,
        "input_tokens": usage.prompt_token_count or 0,
        "output_tokens": usage.candidates_token_count or 0,
        "latency_ms": round(latency_ms),
    }


if __name__ == "__main__":
    for i in range(3):
        result = ask_llm("Say hello in one sentence.")
        print(i + 1, result["latency_ms"], "ms")