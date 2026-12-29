from kb.chunker import chunk_note
from kb.vault import parse_note


def test_split_by_headings(vault):
    chunks = chunk_note(parse_note(vault, vault / "Напої" / "Еспресо.md"))
    assert [c.heading for c in chunks] == ["Еспресо", "Еспресо > Рецепт", "Еспресо > Подача"]
    assert chunks[1].id == "Напої/Еспресо.md::1"


def test_context_without_wikilinks(vault):
    chunk = chunk_note(parse_note(vault, vault / "Напої" / "Еспресо.md"))[2]
    assert "Нотатка: Еспресо" in chunk.embed_text and "Теги: напої, кава" in chunk.embed_text
    assert "[[" not in chunk.embed_text and "розділі про воду" in chunk.embed_text


def test_code_block_is_not_a_heading(vault):
    chunks = chunk_note(parse_note(vault, vault / "Напої" / "Чай.md"))
    assert all("не заголовок" not in c.heading for c in chunks)


def test_long_section_is_split(vault):
    note = parse_note(vault, vault / "Напої" / "Чай.md")
    note.body = "# Чай\n\n" + "\n\n".join(["слово " * 40] * 10)
    chunks = chunk_note(note, max_chars=500)
    assert len(chunks) > 1 and all(len(c.text) <= 500 for c in chunks)
