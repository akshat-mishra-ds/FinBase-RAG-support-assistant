"""Steps 4 and 5: embeddings and the Chroma vector database."""
from functools import lru_cache

from . import config

COLLECTION = "finbase"


@lru_cache
def _model():
    from fastembed import TextEmbedding
    return TextEmbedding(config.EMBED_MODEL)


@lru_cache
def _client():
    import chromadb
    from chromadb.config import Settings
    return chromadb.PersistentClient(path=str(config.STORE_DIR / "chroma"),
                                     settings=Settings(anonymized_telemetry=False))


def index_chunks(chunks):
    """Rebuild the collection from scratch, so re-running never creates duplicates."""
    client = _client()
    if any(c.name == COLLECTION for c in client.list_collections()):
        client.delete_collection(COLLECTION)
    collection = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    texts = [c["text"] for c in chunks]
    collection.add(ids=[c["id"] for c in chunks], documents=texts,
                   embeddings=[v.tolist() for v in _model().passage_embed(texts)])


def dense_search(query, k):
    """Return [(chunk_id, cosine_similarity)] with the best match first."""
    vector = next(iter(_model().query_embed(query))).tolist()
    result = _client().get_collection(COLLECTION).query(query_embeddings=[vector], n_results=k)
    return [(i, 1 - d) for i, d in zip(result["ids"][0], result["distances"][0])]
