# lab02-knowledge

Лабораторна робота № 2: база знань Obsidian і векторний індекс Chroma для AI-агента.
Варіант 7 «Проєктування REST API». Автор: Кобецький Артем Денисович, ПЗПІ-23-4.

| Каталог | Що в ньому |
|---|---|
| `kb-vault/` | сховище Obsidian: 16 нотаток у 4 папках |
| `kb-agent/` | індексатор, пошук, агент, оцінювання, тести |
| `traces/` | трасування: `final` – остаточні, `v1` і `v2` – до змін у валідаторі |
| `logs/` | журнали індексації, пошуку, тестів і експерименту |
| `report/` | звіт |
| `KB-CARD.md` | паспорт бази знань |

## Запуск

Потрібні uv та Ollama. Ключ API не потрібен.

```bash
ollama pull embeddinggemma && ollama pull qwen3.5:4b
cd kb-agent && cp .env.example .env
uv run python -m kb.indexer                 # індексація
uv run python -m kb.search "запит" --tag конфлікти
uv run python -m eval.eval_retrieval        # hit@4, MRR
uv run python main.py "питання"             # або --mode rag, --mode oneshot
uv run pytest -q
```
