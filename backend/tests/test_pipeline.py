"""Run with: pytest   (offline: keyword search only, Gemini is faked)"""
import pytest
from fastapi.testclient import TestClient

from app import config, ingest, llm, main
from app.chunking import build_chunks
from app.rag import NOT_FOUND, unsupported_numbers


@pytest.fixture(scope="module")
def chunks():
    return build_chunks()


@pytest.fixture
def client(monkeypatch, tmp_path, chunks):
    monkeypatch.setattr(config, "STORE_DIR", tmp_path)
    monkeypatch.setattr(config, "RETRIEVAL_MODE", "bm25")
    monkeypatch.setattr(ingest, "build_chunks", lambda: chunks)
    ingest.main()
    main.pipeline.cache_clear()
    yield TestClient(main.app)
    main.pipeline.cache_clear()


def test_all_six_pdfs_loaded(chunks):
    assert len({c["source"] for c in chunks}) == 6
    assert all(c["section"] and c["page"] >= 1 for c in chunks)


def test_rupee_and_tables_survive(chunks):
    text = "\n".join(c["text"] for c in chunks)
    assert "₹" in text and "\u25a0" not in text
    assert "Senior Citizen Rate (60+ yrs): 8.00% p.a." in text


def test_faq_duplicates_removed(chunks):
    assert sum(c["kind"] == "faq" for c in chunks) < 100


def test_number_guard():
    source = [{"text": "Foreclosure charge is 3% before 24 months."}]
    assert unsupported_numbers("It is 3% before 24 months.", source, "") == []
    assert unsupported_numbers("It is 4%.", source, "") == [4.0]


def test_answer_has_real_citation(client, monkeypatch):
    monkeypatch.setattr(llm, "grounded_answer",
                        lambda q, c: {"answerable": True, "answer": "Yes.", "used_sources": [1, 99]})
    body = client.post("/api/chat", json={"question": "personal loan foreclosure charge"}).json()
    assert [s["document"] for s in body["sources"]] == ["sample_5.pdf"]


def test_abstention_and_validation(client, monkeypatch):
    monkeypatch.setattr(llm, "grounded_answer", lambda q, c: {"answerable": False})
    body = client.post("/api/chat", json={"question": "home loan"}).json()
    assert body["answer"] == NOT_FOUND and body["sources"] == []
    assert client.post("/api/chat", json={"question": "   "}).status_code == 422
