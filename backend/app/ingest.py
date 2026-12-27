"""Run once (and after any PDF changes):  python -m app.ingest"""
import json

from . import config
from .chunking import build_chunks


def main():
    chunks = build_chunks()
    if not chunks:
        raise SystemExit(f"No PDFs found in {config.DATA_DIR}")
    config.STORE_DIR.mkdir(exist_ok=True)
    (config.STORE_DIR / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    if config.RETRIEVAL_MODE != "bm25":
        from .store import index_chunks
        index_chunks(chunks)
    print(f"Indexed {len(chunks)} chunks from {len({c['source'] for c in chunks})} PDFs")


if __name__ == "__main__":
    main()
