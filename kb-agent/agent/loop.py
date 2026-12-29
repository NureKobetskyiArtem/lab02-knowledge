"""Оркестрація: цикл Observe -> Reason -> Validate -> Act -> Update -> Evaluate."""

import time
from collections.abc import Callable

from kb.tools import KnowledgeTools

from .errors import CriticalModelError, DecisionError, LLMBudgetError, TransientModelError
from .reasoning import get_decision
from .state import AgentState
from .validator import validate_against_state, validate_decision

# Порівняння трьох тем потребує трьох пошуків і, можливо, читання нотатки.
MAX_STEPS = 8
# Крок може коштувати кілька викликів LLM: після збою зв'язку чи 5xx запит повторюють.
MAX_LLM_CALLS = 10
MAX_OBSERVATION_CHARS = 6000  # повна нотатка не повинна зайняти весь контекст моделі
RETRY_PAUSE = 5.0

# Функцію рішень передають параметром: у тестах її замінює сценарій без LLM
DecideFn = Callable[[str, list[str], int, int], dict]


def execute_action(decision: dict, state: AgentState, tools: KnowledgeTools) -> str | None:
    """Dispatcher: перевірене рішення -> виклик методу бази знань."""
    action = decision["action"]
    args = decision["arguments"]
    if action == "search_knowledge":
        return tools.search_knowledge(args["query"], args.get("tag") or None)
    if action == "read_note":
        return tools.read_note(args["path"])
    if action == "finish":
        stop(state, "finish", args["answer"])
        return None
    raise DecisionError(f"no handler for action {action!r}")


def stop(state: AgentState, reason: str, answer: str) -> None:
    """Фіксує завершення: чому агент зупинився і що побачить користувач."""
    state.finished = True
    state.stop_reason = reason
    state.final_answer = answer


def print_step(record: dict) -> None:
    print(f"\nSTEP {record['step']}")
    print(f"  ACTION:      {record['action']} {record['arguments'] or ''}")
    if record["decision_summary"]:
        print(f"  DECISION:    {record['decision_summary']}")
    if record["observation"] is not None:
        first = record["observation"].splitlines()[0][:110]
        print(f"  OBSERVATION: {first} ... ({len(record['observation'])} chars)")


def reason(
    state: AgentState, decide: DecideFn, max_steps: int, max_llm_calls: int, retry_pause: float
) -> dict:
    """REASON: отримує рішення моделі, після тимчасових відмов моделі повторює запит."""
    while state.llm_calls < max_llm_calls:
        state.llm_calls += 1
        try:
            return decide(state.goal, state.observations, state.step, max_steps)
        except TransientModelError as exc:
            print(f"  {exc}. Повтор через {retry_pause:.0f} с")
            time.sleep(retry_pause)
    raise LLMBudgetError(f"вичерпано ліміт викликів моделі ({max_llm_calls})")


def run_agent(
    goal: str,
    tools: KnowledgeTools,
    decide: DecideFn = get_decision,
    max_steps: int = MAX_STEPS,
    max_llm_calls: int = MAX_LLM_CALLS,
    retry_pause: float = RETRY_PAUSE,
) -> AgentState:
    """Веде агента від мети до зупинки і повертає його кінцевий стан."""
    state = AgentState(goal=goal)
    queries: set[str] = set()  # уже виконані пошуки

    while not state.finished:
        # EVALUATE (бюджет): ліміт кроків перевіряють до нового виклику LLM
        if state.step >= max_steps:
            stop(state, "max_steps", f"Агент зупинився: вичерпано ліміт кроків ({max_steps}).")
            break

        state.step += 1
        record: dict = {"step": state.step}
        decision: dict | None = None
        started = time.perf_counter()
        try:
            decision = reason(state, decide, max_steps, max_llm_calls, retry_pause)
            validate_decision(decision)  # VALIDATE
            validate_against_state(decision, state.observations, queries)
            if decision["action"] == "search_knowledge":
                queries.add(decision["arguments"]["query"].strip().lower())
            observation = execute_action(decision, state, tools)  # ACT
            record.update(
                action=decision["action"],
                arguments=decision["arguments"],
                decision_summary=decision.get("decision_summary", ""),
            )
        except DecisionError as exc:
            # Помилка стає спостереженням, і модель отримує шанс виправитися
            observation = f"ERROR: {exc}"
            record.update(action="rejected", arguments=None, decision_summary="", rejected=decision)
        except (LLMBudgetError, CriticalModelError) as exc:
            # Наступний крок не допоможе: немає бюджету або самої моделі
            budget = isinstance(exc, LLMBudgetError)
            stop(state, "max_llm_calls" if budget else "critical_error", f"Агент зупинився: {exc}.")
            observation = f"ERROR: {exc}"
            record.update(action="stopped", arguments=None, decision_summary="")

        if observation is not None and len(observation) > MAX_OBSERVATION_CHARS:
            observation = observation[:MAX_OBSERVATION_CHARS] + "\n[...truncated]"
        record["observation"] = observation
        record["seconds"] = round(time.perf_counter() - started, 2)
        state.trace.append(record)
        if observation is not None:
            state.observations.append(observation)  # UPDATE STATE
        print_step(record)

    return state
