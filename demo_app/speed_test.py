import sys
import demo_app.llm as llm

for name in sys.argv[1:]:
    llm.MODEL = name
    for i in range(3):
        try:
            r = llm.ask_llm("Say hello in one sentence.", max_retries=0)
            print(name, i + 1, r["latency_ms"], "ms")
        except Exception as e:
            print(name, i + 1, "ERROR", type(e).__name__, str(e)[:80])