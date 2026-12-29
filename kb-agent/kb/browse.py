"""Перегляд записів колекції: uv run python -m kb.browse [--path "Коди стану"]

Заміна команди chroma browse: вона звертається до маршруту /search,
а локальний сервер Chroma відповідає на нього 501.
"""

import argparse

from .config import load_config, open_client


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", default="", help="частина шляху нотатки")
    args = parser.parse_args()
    cfg = load_config()
    col = open_client(cfg).get_collection(cfg.collection, embedding_function=None)
    data = col.get(include=["documents", "metadatas"])
    print(f"collection '{col.name}', metadata {col.metadata}, records {col.count()}")
    for id_, text, meta in zip(data["ids"], data["documents"], data["metadatas"]):
        if args.path in id_:
            print(f"\n{id_}\n  heading: {meta['heading']}\n  tags: {', '.join(meta['tags'])}")
            print(f"  hash: {meta['note_hash'][:12]}  text: {text[:90]!r}")


if __name__ == "__main__":
    main()
