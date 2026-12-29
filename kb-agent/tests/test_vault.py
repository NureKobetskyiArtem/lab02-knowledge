import pytest

from kb.vault import iter_notes, parse_note, resolve_note_path, strip_wikilinks


def test_properties_tags_and_links(vault):
    note = parse_note(vault, vault / "Напої" / "Еспресо.md")
    assert note.tags == ["напої", "кава"] and note.aliases == ["Кава"]
    assert note.links == ["Обслуговування"]
    assert note.properties["source"]


def test_inline_tag_is_added(vault):
    assert parse_note(vault, vault / "Напої" / "Какао.md").tags == ["напої", "гаряче"]


def test_service_folders_are_skipped(vault):
    assert len(list(iter_notes(vault))) == 5


def test_strip_wikilinks():
    assert strip_wikilinks("[[А|б]] [[В#г]] [[Д]]") == "б В Д"


@pytest.mark.parametrize("name", ["../../etc/passwd", "/etc/passwd", "../secret.md"])
def test_path_outside_vault_is_rejected(vault, name):
    with pytest.raises(ValueError):
        resolve_note_path(vault, name)


@pytest.mark.parametrize("name", ["Напої/Чай.md", "Напої/Чай", "чай", "[[Чай#Рецепт]]"])
def test_note_is_found_by_path_or_name(vault, name):
    assert resolve_note_path(vault, name).name == "Чай.md"
