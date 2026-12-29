"""Перевірка сховища за вимогами завдання: uv run python -m kb.check_vault"""

import re
import sys
from collections import Counter

from .config import load_config
from .vault import iter_notes


def check(notes: list) -> list[str]:
    problems: list[str] = []
    if len(notes) < 15:
        problems.append(f"нотаток {len(notes)}, потрібно щонайменше 15")
    folders = Counter(n.path.split("/")[0] for n in notes if "/" in n.path)
    if not 3 <= len(folders) <= 5:
        problems.append(f"папок {len(folders)}, потрібно від 3 до 5")
    names = {n.path.rsplit("/", 1)[-1].removesuffix(".md").lower(): n.path for n in notes}
    linked: set[str] = set()
    for note in notes:
        for key in ("tags", "source", "updated"):
            if note.properties.get(key, "") in ("", "[]", "None"):
                problems.append(f"{note.path}: порожня властивість {key}")
        if len(re.findall(r"^## ", note.body, re.M)) < 2:
            problems.append(f"{note.path}: менше двох розділів другого рівня")
        targets = {names[link.lower()] for link in note.links if link.lower() in names}
        for link in note.links:
            if link.lower() not in names:
                problems.append(f"{note.path}: посилання [[{link}]] нікуди не веде")
        targets.discard(note.path)
        if targets:
            linked |= targets | {note.path}
        else:
            problems.append(f"{note.path}: немає вікі-посилання на іншу нотатку")
    problems += [f"{n.path}: ізольована нотатка" for n in notes if n.path not in linked]
    return problems


def main() -> None:
    notes = list(iter_notes(load_config().vault_path))
    problems = check(notes)
    print(f"нотаток: {len(notes)}")
    print("\n".join(f"- {p}" for p in problems) or "усі вимоги виконано")
    sys.exit(bool(problems))


if __name__ == "__main__":
    main()
