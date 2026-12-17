import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()  # reads GEMINI_API_KEY from your .env file

MODEL = "gemini-3.5-flash-lite"

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=types.HttpOptions(
        timeout=60_000,  # milliseconds: give up on a single call after 60 seconds
        retry_options=types.HttpRetryOptions(attempts=1),  # 1 = no hidden SDK retries
    ),
)
def ask_llm(prompt: str, max_retries: int = 4) -> dict:
    start = time.perf_counter()
    retries = 0
    while True:
        try:
            response = client.models.generate_content(model=MODEL, contents=prompt)
            break
        except (errors.ServerError, errors.ClientError) as e:
            temporary = e.code in (429, 503, 504)
            if not temporary or retries >= max_retries:
                raise
            retries += 1
            wait = min(60, 5 * 2 ** retries)  # 10, 20, 40, 60 seconds
            print(f"Temporary error {e.code}, retry {retries}/{max_retries} in {wait}s...")
            time.sleep(wait)

    latency_ms = (time.perf_counter() - start) * 1000
    usage = response.usage_metadata
    return {
        "text": response.text,
        "input_tokens": usage.prompt_token_count or 0,
        "output_tokens": usage.candidates_token_count or 0,
        "latency_ms": round(latency_ms),
        "retries": retries,
    }


if __name__ == "__main__":
    for i in range(5):
        result = ask_llm("Say hello in one sentence.")
        print(i + 1, result["latency_ms"], "ms | retries:", result["retries"])