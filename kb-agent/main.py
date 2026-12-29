"""Точка входу: агент з базою знань, наївний RAG або одиничний виклик моделі."""

import argparse
import json
import sys
import time
from pathlib import Path

from agent.errors import CriticalModelError, TransientModelError
from agent.loop import run_agent
from agent.reasoning import token_log
from agent.state import AgentState
from baseline import one_shot_answer, rag_answer
from kb.tools import build_tools


def save_trace(state: AgentState, embed_calls: int, name: str = "trace") -> Path:
    """Зберігає журнал кроків у traces/<name>_<час>.json."""
    folder = Path(__file__).parent / "traces"
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    payload = {
        "goal": state.goal,
        "stop_reason": state.stop_reason,
        "steps": state.step,
        "llm_calls": state.llm_calls,
        "embedding_calls": embed_calls,
        "final_answer": state.final_answer,
        "trace": state.trace,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Агент з базою знань Obsidian + Chroma (ЛР 2)")
    parser.add_argument("goal", help="питання до бази знань у лапках")
    parser.add_argument("--mode", choices=["agent", "rag", "oneshot"], default="agent")
    args = parser.parse_args()

    started = time.perf_counter()
    if args.mode == "oneshot":
        try:
            print(one_shot_answer(args.goal))
        except (TransientModelError, CriticalModelError) as exc:
            sys.exit(f"Помилка: {exc}")
        print(
            f"\n[one-shot] LLM calls: 1, tokens: {sum(token_log)}, "
            f"time: {time.perf_counter() - started:.2f} s"
        )
        return

    tools = build_tools()
    if args.mode == "rag":
        answer, _ = rag_answer(args.goal, tools)
        print(answer)
        print(
            f"\n[rag] LLM calls: 1, embedding calls: {tools.store.embedder.calls}, "
            f"tokens: {sum(token_log)}, time: {time.perf_counter() - started:.2f} s"
        )
        return

    state = run_agent(args.goal, tools)
    embed_calls = tools.store.embedder.calls
    print("\nFINAL ANSWER:\n" + (state.final_answer or ""))
    print(
        f"\n[agent] steps: {state.step}, LLM calls: {state.llm_calls}, embedding calls: {embed_calls}, "
        f"tokens: {sum(token_log)}, stop: {state.stop_reason}, "
        f"time: {time.perf_counter() - started:.2f} s"
    )
    print(f"trace saved: {save_trace(state, embed_calls).name}")


if __name__ == "__main__":
    main()
