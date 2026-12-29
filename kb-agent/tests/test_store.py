import chromadb
import pytest

from kb.embedder import HashEmbedder
from kb.indexer import index_vault
from kb.store import EmbedderMismatch, KnowledgeStore


def test_index_then_search(vault, store):
    report = index_vault(vault, store)
    assert report.added == 5 and store.count() == report.chunks
    assert store.search("зелений чай температура", k=3)[0].path == "Напої/Чай.md"


def test_incremental_reindex(vault, store):
    index_vault(vault, store)
    calls = store.embedder.calls
    assert index_vault(vault, store).unchanged == 5
    assert store.embedder.calls == calls  # без змін модель ембедингів не викликають
    note = vault / "Напої" / "Чай.md"
    note.write_text(note.read_text(encoding="utf-8") + "\nНовий абзац.\n", encoding="utf-8")
    (vault / "Зал" / "Графік.md").unlink()
    report = index_vault(vault, store)
    assert (report.updated, report.deleted, report.unchanged) == (1, 1, 3)
    assert "Зал/Графік.md" not in store.indexed_hashes()


def test_shortened_note_leaves_no_old_chunks(vault, store):
    index_vault(vault, store)
    (vault / "Напої" / "Чай.md").write_text("# Чай\n\nКоротко.\n", encoding="utf-8")
    index_vault(vault, store)
    assert len(store.col.get(where={"path": "Напої/Чай.md"})["ids"]) == 1


def test_tag_filter(vault, store):
    index_vault(vault, store)
    hits = store.search("правила", k=5, tag="зал")
    assert hits and all(h.path.startswith("Зал/") for h in hits)


def test_embedder_mismatch_is_detected(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path / "db"))
    KnowledgeStore(HashEmbedder(dim=256), "kb_one", client=client)
    with pytest.raises(EmbedderMismatch):
        KnowledgeStore(HashEmbedder(dim=128), "kb_one", client=client)
