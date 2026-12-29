"""Цикл агента з базою знань без звернень до LLM: рішення задає сценарій."""

import pytest

from agent.errors import DecisionError
from agent.loop import run_agent
from agent.reasoning import parse_decision
from agent.validator import validate_decision
from eval.citations import check_citations


def scripted(decisions):
    queue = iter(decisions)
    return lambda goal, observations, step, max_steps: next(queue)


def test_search_read_finish(tools):
    decide = scripted(
        [
            {"action": "search_knowledge", "arguments": {"query": "рецепт еспресо"}},
            {"action": "read_note", "arguments": {"path": "Напої/Еспресо.md"}},
            {"action": "finish", "arguments": {"answer": "18 грамів [[Еспресо#Рецепт]]"}},
        ]
    )
    state = run_agent("Скільки кави в еспресо?", tools, decide=decide)
    assert state.stop_reason == "finish" and state.llm_calls == 3
    assert state.observations[0].startswith("<fragment")
    assert state.observations[1].startswith("<note")
    assert check_citations(state.final_answer, state.observations)["grounded"]


def test_rejected_action_becomes_observation(tools):
    decide = scripted(
        [
            {"action": "delete_note", "arguments": {"path": "Напої/Чай.md"}},
            {"action": "search_knowledge", "arguments": {"query": "чай"}},
            {"action": "finish", "arguments": {"answer": "У базі знань немає відповіді"}},
        ]
    )
    state = run_agent("Тест", tools, decide=decide)
    assert state.observations[0].startswith("ERROR: unknown action")
    assert (tools.vault / "Напої" / "Чай.md").exists()


def test_max_steps(tools):
    def endless(goal, observations, step, max_steps):
        return {"action": "search_knowledge", "arguments": {"query": f"чай {step}"}}

    state = run_agent("Цикл", tools, decide=endless, max_steps=3)
    assert state.stop_reason == "max_steps" and state.step == 3


@pytest.mark.parametrize("arguments", [{}, {"query": ""}, {"query": "а", "limit": "5"}, "текст"])
def test_bad_arguments_are_rejected(arguments):
    with pytest.raises(DecisionError):
        validate_decision({"action": "search_knowledge", "arguments": arguments})


def test_invented_citation_is_not_grounded():
    seen = ['<fragment source="[[Чай#Рецепт]]" path="x">']
    result = check_citations("80 градусів [[Чай#Рецепт]], ціна 50 [[Меню#Ціни]]", seen)
    assert result["invalid"] == ["Меню#Ціни"] and not result["grounded"]


@pytest.mark.parametrize("tag", [None, ""])
def test_empty_optional_tag_means_no_filter(tools, tag):
    decide = scripted(
        [
            {"action": "search_knowledge", "arguments": {"query": "зелений чай", "tag": tag}},
            {"action": "finish", "arguments": {"answer": "У базі знань немає відповіді"}},
        ]
    )
    assert run_agent("Чай", tools, decide=decide).observations[0].startswith("<fragment")


SEARCH = {"action": "search_knowledge", "arguments": {"query": "зелений чай"}}


@pytest.mark.parametrize(
    ("answer", "error"),
    [("80 градусів", "no citations"), ("80 градусів [[Меню#Чай]]", "not found in observations")],
)
def test_answer_without_valid_source_is_rejected(tools, answer, error):
    good = "80 градусів [[Чай#Рецепт]]"
    decide = scripted(
        [SEARCH] + [{"action": "finish", "arguments": {"answer": text}} for text in (answer, good)]
    )
    state = run_agent("Чай", tools, decide=decide)
    assert error in state.observations[1] and state.final_answer == good


def test_finish_before_search_and_repeated_query_are_rejected(tools):
    done = {"action": "finish", "arguments": {"answer": "У базі знань немає відповіді"}}
    state = run_agent("Чай", tools, decide=scripted([done, SEARCH, SEARCH, done]))
    assert "search the knowledge base" in state.observations[0]
    assert "already used" in state.observations[2] and state.stop_reason == "finish"


def test_summary_inside_arguments_is_moved():
    text = '{"action": "finish", "arguments": {"answer": "а", "decision_summary": "б"}}'
    decision = parse_decision(text)
    validate_decision(decision)
    assert decision["decision_summary"] == "б"


def test_search_limit(tools):
    searches = [
        {"action": "search_knowledge", "arguments": {"query": f"напій {i}"}} for i in range(5)
    ]
    done = {"action": "finish", "arguments": {"answer": "Відповідь у базі знань відсутня"}}
    state = run_agent("Напої", tools, decide=scripted([*searches, done]))
    assert "search limit" in state.observations[4] and state.stop_reason == "finish"
