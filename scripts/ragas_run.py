"""Step 2 of the RAGAS evaluation on the REAL labeled questions (run with the separate RAGAS environment).

  <ragas-venv>/bin/python scripts/ragas_run.py [--dataset FILE] [--out FILE]

Reads the private dataset written by `scripts/ragas_export.py`, judges every answered question with the local Qwen (through Ollama's
OpenAI-compatible endpoint; nothing leaves the machine) and prints ONLY numbers. Metrics that need no hand-written reference answer:
  faithfulness                  is every claim of the answer supported by the passages?
  context_relevance             are the retrieved passages relevant to the question?
  context_precision (no ref)    are the relevant passages ranked first? (the answer plays the reference)
The abstention check (did the system refuse when it should, and only then) is computed here without any judge.
Each metric call takes 1 to 3 minutes on CPU; results are saved after every call so an interruption loses nothing.
"""
import argparse
import asyncio
import json
import os
import statistics
import time
from pathlib import Path

from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import ContextPrecisionWithoutReference, ContextRelevance, Faithfulness

ap = argparse.ArgumentParser()
DATA_DIR = Path(os.getenv("MEETING_LOCAL_DATA_DIR") or Path(__file__).resolve().parents[1] / ".private_data")
ap.add_argument("--dataset", default=str(DATA_DIR / "ragas_dataset.json"))
ap.add_argument("--out", default=str(DATA_DIR / "ragas_results.json"))
ap.add_argument("--model", default="qwen3:4b")
ap.add_argument("--max-tokens", type=int, default=8000)
args = ap.parse_args()

rows = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
client = AsyncOpenAI(base_url="http://127.0.0.1:11434/v1", api_key="ollama", timeout=600)
llm = llm_factory(args.model, provider="openai", client=client, temperature=0, max_tokens=args.max_tokens)
metrics = {"faithfulness": Faithfulness(llm=llm), "context_relevance": ContextRelevance(llm=llm),
           "context_precision": ContextPrecisionWithoutReference(llm=llm)}
results = {"model": args.model, "max_tokens": args.max_tokens, "per_question": []}


def save():
    Path(args.out).write_text(json.dumps(results, indent=1), encoding="utf-8")


async def score(name, row):
    m, q, ctx, resp = metrics[name], row["question"], row["contexts"], row["response"]
    if name == "faithfulness":
        return await m.ascore(user_input=q, response=resp, retrieved_contexts=ctx)
    if name == "context_relevance":
        return await m.ascore(user_input=q, retrieved_contexts=ctx)
    return await m.ascore(user_input=q, response=resp, retrieved_contexts=ctx)


def refused(row) -> bool:
    """The system abstained: no answer at all, or the local LLM said the passages do not contain it."""
    return not row["response"] or not row["contexts"] or "do not contain the answer" in row["response"].lower()


async def main():
    answered = [(i, r) for i, r in enumerate(rows, 1) if not refused(r)]
    print(f"questions: {len(rows)} | answered: {len(answered)} | abstained: {len(rows) - len(answered)}", flush=True)
    for i, row in answered:
        entry = {"n": i, "expect_abstain": row["expect_abstain"], "status": row["status"], "scores": {}, "seconds": {}}
        results["per_question"].append(entry)
        for name in metrics:
            t0 = time.time()
            try:
                r = await asyncio.wait_for(score(name, row), timeout=900)
                entry["scores"][name] = round(float(getattr(r, "value", r)), 4)
            except Exception as e:                                       # keep going: a failure is a finding, not a stop
                entry["scores"][name] = None
                entry["error_" + name] = type(e).__name__
            entry["seconds"][name] = round(time.time() - t0, 1)
            save()
            print(f"Q{i:>2} {name:<18} {entry['scores'][name]!s:<8} {entry['seconds'][name]:6.1f}s", flush=True)
    summary = {}
    for name in metrics:
        vals = [e["scores"][name] for e in results["per_question"] if e["scores"].get(name) is not None]
        summary[name] = {"n": len(vals), "mean": round(statistics.mean(vals), 3) if vals else None,
                         "min": min(vals) if vals else None, "max": max(vals) if vals else None}
    should = [r for r in rows if r["expect_abstain"]]
    summary["abstention"] = {"no_answer_questions": len(should), "correctly_abstained": sum(1 for r in should if refused(r)),
                             "answered_questions_that_should_have_abstained": sum(1 for r in rows if r["expect_abstain"] and not refused(r)),
                             "abstained_but_had_answer": sum(1 for r in rows if not r["expect_abstain"] and refused(r))}
    results["summary"] = summary
    save()
    print(json.dumps(summary, indent=1), flush=True)


asyncio.run(main())
