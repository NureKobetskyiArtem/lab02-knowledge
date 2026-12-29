"""Guardrail: модель пропонує, програма вирішує."""

import re

from .errors import DecisionError

# Простір дій: обов'язкові й необов'язкові аргументи кожної дії
ALLOWED_ACTIONS: dict[str, dict[str, set[str]]] = {
    "search_knowledge": {"required": {"query"}, "optional": {"tag"}},
    "read_note": {"required": {"path"}, "optional": set()},
    "finish": {"required": {"answer"}, "optional": set()},
}


def validate_decision(decision: dict) -> None:
    action = decision.get("action")
    if action not in ALLOWED_ACTIONS:
        raise DecisionError(f"unknown action: {action!r}")

    arguments = decision.get("arguments")
    if not isinstance(arguments, dict):
        raise DecisionError("arguments must be a JSON object")

    spec = ALLOWED_ACTIONS[action]
    missing = spec["required"] - arguments.keys()
    if missing:
        raise DecisionError(f"missing arguments for {action}: {sorted(missing)}")
    extra = arguments.keys() - spec["required"] - spec["optional"]
    if extra:
        raise DecisionError(f"unexpected arguments for {action}: {sorted(extra)}")

    for key, value in arguments.items():
        if key in spec["optional"] and value in (None, ""):  # модель часто лишає поле порожнім
            continue
        if not isinstance(value, str) or not value.strip():
            raise DecisionError(f"argument {key!r} must be a non-empty string")


# Відповідь «у базі немає» посилань не потребує: посилатися немає на що
KNOWLEDGE_BASE = re.compile(r"баз[аіиу]\s+знань", re.IGNORECASE)
MISSING = re.compile(r"нема|відсутн|не містить|не знайдено", re.IGNORECASE)
CITATION = re.compile(r"\[\[([^\]]+)\]\]")
SOURCE = re.compile(r'source="\[\[([^\]]+)\]\]"')


# Порівняння трьох тем плюс одне переформулювання
MAX_SEARCHES = 4


def validate_against_state(decision: dict, observations: list[str], queries: set[str]) -> None:
    """Правила, які залежать від стану: без повторів, без відповіді без пошуку й без джерел."""
    action, args = decision["action"], decision["arguments"]
    if action == "search_knowledge" and args["query"].strip().lower() in queries:
        raise DecisionError(
            "this query was already used; if no observation answers the goal, finish and say "
            "in Ukrainian: «У базі знань немає відповіді на це питання»"
        )
    if action == "search_knowledge" and len(queries) >= MAX_SEARCHES:
        raise DecisionError(
            f"search limit ({MAX_SEARCHES}) is reached; finish with the facts you have or say "
            "in Ukrainian: «У базі знань немає відповіді на це питання»"
        )
    if action != "finish":
        return
    if not queries:
        raise DecisionError("search the knowledge base before finish")
    sources = {s for item in observations for s in SOURCE.findall(item)}
    titles = {s.split("#")[0] for s in sources}
    cited = CITATION.findall(args["answer"])
    if not cited and KNOWLEDGE_BASE.search(args["answer"]) and MISSING.search(args["answer"]):
        return
    if not cited:
        raise DecisionError(
            "answer has no citations; add after each statement one of: "
            + ", ".join(f"[[{s}]]" for s in sorted(sources))
        )
    invented = [c for c in cited if c not in sources and c.split("#")[0] not in titles]
    if invented:
        raise DecisionError(f"citations not found in observations: {invented}")
