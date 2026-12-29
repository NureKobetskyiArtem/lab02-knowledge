"""Порівняння моделей ембедингів на тому самому контрольному наборі (просунутий крок 13)."""

import json
from pathlib import Path

import chromadb

from kb.config import load_config
from kb.embedder import OllamaEmbedder
from kb.indexer import index_vault
from kb.store import KnowledgeStore

from .eval_retrieval import SET_PATH, evaluate

MODELS = {"all-minilm": 384, "bge-m3": 1024, "embeddinggemma": 768}


def main() -> None:
    cfg = load_config()
    cases = json.loads(SET_PATH.read_text(encoding="utf-8"))
    results = []
    for model, dim in MODELS.items():
        store = KnowledgeStore(
            OllamaEmbedder(model, dim), f"cmp_{model}", client=chromadb.EphemeralClient()
        )
        index_vault(cfg.vault_path, store, cfg.chunk_chars)
        report = evaluate(store, cases, 4, 1.0)
        good = [r["best_distance"] for r in report["rows"] if r["expected"]]
        alien = [r["best_distance"] for r in report["rows"] if not r["expected"]]
        # Поріг кожної моделі свій: найбільша відстань, за якої ще знайдено всі запити з бази
        accepted = sum(d <= max(good) for d in alien)
        results.append(
            {
                "model": store.embedder.name,
                "hit_at_4": report["hit_at_k"],
                "mrr": report["mrr"],
                "max_in_base": max(good),
                "min_out_of_base": min(alien),
                "false_accepts": accepted,
            }
        )
        print(results[-1])
    Path("eval/embeddings.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
