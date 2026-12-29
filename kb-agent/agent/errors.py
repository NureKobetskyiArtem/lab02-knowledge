"""Помилки, на які цикл агента реагує по-різному."""


class DecisionError(Exception):
    """Рішення моделі неможливо виконати: невалідний JSON, невідома дія, хибні аргументи."""


class TransientModelError(Exception):
    """Тимчасова відмова моделі (збій зв'язку, 5xx): той самий запит можна повторити."""


class CriticalModelError(Exception):
    """Відмова, яку повтор не виправить: Ollama не запущено, модель не завантажено."""


class LLMBudgetError(Exception):
    """Вичерпано дозволену кількість викликів моделі (MAX_LLM_CALLS)."""
