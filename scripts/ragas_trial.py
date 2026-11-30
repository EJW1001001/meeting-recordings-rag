"""RAGAS trial on INVENTED data only, with the local Qwen (Ollama, OpenAI-compatible endpoint) as the judge.

Run it with the separate environment that has RAGAS (it is NOT part of the project's requirements):
  C:\\private_data\\ragas_venv\\Scripts\\python scripts\\ragas_trial.py
Setup that worked (2026-11-02): `python -m venv C:\\private_data\\ragas_venv`, `pip install ragas` (0.4.3), then
`pip install "langchain-community<0.4"` (the newest langchain-community removed a module that RAGAS 0.4.3 imports).
The judge needs a large output budget: with max_tokens 1500 Qwen3-4B's reasoning used it all and 5 of 6 metrics failed with
IncompleteOutputException; with 8000 they finish. Each metric takes about 1 to 1.5 minutes on this CPU.
Nothing from the pilot data is used here: no transcripts, no ids.
"""
import asyncio
import time

from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecision, ContextRecall, Faithfulness

MODEL = "qwen3:4b"
MAX_TOKENS = 8000
client = AsyncOpenAI(base_url="http://127.0.0.1:11434/v1", api_key="ollama", timeout=300)
llm = llm_factory(MODEL, provider="openai", client=client, temperature=0, max_tokens=MAX_TOKENS)

Q = "When was the dashboard release moved to, and why?"
CTX_RELEVANT = "In the weekly sync the team agreed to move the dashboard release from March 3 to March 10 because testing found two blocking bugs."
CTX_OWNER = "Maria will own the bug fixes and report progress on Friday."
CTX_NOISE = "The office kitchen will be renovated next month and the coffee machine will be replaced."
ANS_FAITHFUL = "The release was moved from March 3 to March 10 because testing found two blocking bugs."
ANS_INVENTED = "The release was cancelled because the budget was cut."
REF = "The release moved to March 10 because of two blocking bugs."


async def run(label, coro):
    t0 = time.time()
    try:
        r = await asyncio.wait_for(coro, timeout=300)
        print(f"{label:<46} score={getattr(r, 'value', r)!s:<8} {time.time() - t0:5.1f}s", flush=True)
    except Exception as e:                                   # the point of the trial is to see how it fails
        print(f"{label:<46} ERROR {type(e).__name__}: {str(e)[:160]!r} {time.time() - t0:5.1f}s", flush=True)


async def main():
    f, cp, cr = Faithfulness(llm=llm), ContextPrecision(llm=llm), ContextRecall(llm=llm)
    await run("faithfulness  | faithful answer", f.ascore(user_input=Q, response=ANS_FAITHFUL, retrieved_contexts=[CTX_RELEVANT, CTX_OWNER]))
    await run("faithfulness  | invented answer", f.ascore(user_input=Q, response=ANS_INVENTED, retrieved_contexts=[CTX_RELEVANT, CTX_OWNER]))
    await run("ctx precision | relevant first, noise second", cp.ascore(user_input=Q, reference=REF, retrieved_contexts=[CTX_RELEVANT, CTX_NOISE]))
    await run("ctx precision | noise first, relevant second", cp.ascore(user_input=Q, reference=REF, retrieved_contexts=[CTX_NOISE, CTX_RELEVANT]))
    await run("ctx recall    | relevant context", cr.ascore(user_input=Q, retrieved_contexts=[CTX_RELEVANT], reference=REF))
    await run("ctx recall    | noise only", cr.ascore(user_input=Q, retrieved_contexts=[CTX_NOISE], reference=REF))


asyncio.run(main())
