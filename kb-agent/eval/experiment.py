"""Експеримент: п'ять запитів A-E у трьох режимах, результат у eval/experiment.json.

uv run python -m eval.experiment [agent]   з аргументом повторює лише вказані режими
"""

import json
import sys
import time
from pathlib import Path

from agent.loop import run_agent
from agent.reasoning import token_log
from baseline import one_shot_answer, rag_answer
from kb.tools import build_tools
from main import save_trace

from .citations import check_citations

QUERIES = Path(__file__).with_name("experiment_queries.json")
RESULT = Path(__file__).with_name("experiment.json")


def run(mode: str, goal: str, tools) -> dict:
    token_log.clear()
    calls = tools.store.embedder.calls
    started = time.perf_counter()
    llm_calls, extra = 1, {}
    if mode == "oneshot":
        answer, seen = one_shot_answer(goal), []
    elif mode == "rag":
        answer, fragments = rag_answer(goal, tools)
        seen = [fragments]
    else:
        state = run_agent(goal, tools)
        answer, seen, llm_calls = state.final_answer, state.observations, state.llm_calls
        used = tools.store.embedder.calls - calls
        extra = {
            "steps": state.step,
            "stop": state.stop_reason,
            "trace": save_trace(state, used).name,
        }
    return {
        "mode": mode,
        "answer": answer,
        "citations": check_citations(answer, seen),
        "llm_calls": llm_calls,
        "embedding_calls": tools.store.embedder.calls - calls,
        "tokens": sum(token_log),
        "seconds": round(time.perf_counter() - started, 1),
        **extra,
    }


def main() -> None:
    tools = build_tools()
    modes = sys.argv[1:] or ["oneshot", "rag", "agent"]
    kept = json.loads(RESULT.read_text(encoding="utf-8")) if sys.argv[1:] else []
    rows = [r for r in kept if r["mode"] not in modes]
    for case in json.loads(QUERIES.read_text(encoding="utf-8")):
        for mode in modes:
            rows.append({**case, **run(mode, case["query"], tools)})
            rows.sort(key=lambda r: r["type"])
            RESULT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"\n=== {case['type']} {mode}: done")


if __name__ == "__main__":
    main()
