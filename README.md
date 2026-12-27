# FinBase Customer Support Assistant

A Retrieval-Augmented Generation (RAG) assistant that answers questions from six FinBase policy PDFs,
shows its sources, handles follow-up questions and says when the answer is not in the documents.

**Live app:** https://finbase-support-yszg.onrender.com/  |  **Video:** ADD_YOUR_URL  |  **API docs:** ADD_YOUR_URL/docs

## Architecture
```mermaid
flowchart LR
  P[6 PDFs] --> X[PyMuPDF: text + tables] --> C[Clean, section/FAQ chunks, dedupe]
  C --> E[bge-small embeddings] --> V[(Chroma)]
  C --> B[BM25 index]
  Q[Question] --> R[Rewrite follow-up] --> H[Hybrid search + RRF]
  V --> H
  B --> H
  H --> G{Relevant?}
  G -- no --> N[Not found]
  G -- yes --> L[Gemini, sources only] --> K[Number check + citations] --> UI[React UI]
```

## Technology choices
| Part | Choice | Why |
|---|---|---|
| PDF | PyMuPDF | Fast, and detects tables |
| Embeddings | BAAI/bge-small-en-v1.5 via fastembed | Free, local, no PyTorch, suits small hosts |
| Vector DB | Chroma (embedded) | No separate server for a small corpus |
| Retrieval | BM25 + vectors, Reciprocal Rank Fusion | Exact codes and amounts plus paraphrases |
| LLM | Gemini (set by `GEMINI_MODEL`) | Free tier; isolated in `llm.py` |
| API / UI | FastAPI / React (Vite) | One deployable service |

## Data handling
- Tables become `Column: value` rows, so numbers keep their meaning.
- Chunks follow sections and single FAQs (maximum about 900 characters).
- Repeated filler sections and repeated FAQs are removed. Only reference codes are ignored when comparing.
- Wrong section numbers quoted inside FAQ answers are removed; citations come from real headings.

## Hallucination controls
Similarity gate, sources-only prompt, explicit `answerable` flag, citations built from metadata (never
written by the model), and a check that every number in the answer appears in the retrieved text.

## Known problems in the source documents
- Contactless limit printed as `₹5,00,0` (savings) and loan cancellation fee as `₹1,00,0`: malformed.
- Payments Section 2 pays delay compensation after T+2, but the Section 21 table says T+5 for
  merchant, ATM and card failures.
- Some sections listed in tables of contents are absent (for example FD Section 21).

## Setup
```bash
cd backend
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env              # add GEMINI_API_KEY
python -m app.ingest
uvicorn app.main:app --reload
```
Second terminal: `cd frontend && npm install && npm run dev`, then open http://localhost:5173.

## Environment variables
| Name | Default | Meaning |
|---|---|---|
| GEMINI_API_KEY | (none) | Required for generated answers |
| GEMINI_MODEL | gemini-3.5-flash-lite | LLM model ID |
| EMBED_MODEL | BAAI/bge-small-en-v1.5 | Embedding model |
| RETRIEVAL_MODE | hybrid | hybrid, dense or bm25 |
| TOP_K | 5 | Chunks sent to the LLM |
| MIN_SIMILARITY | 0.55 | Below this, answer "not found" |
| FRONTEND_URL | http://localhost:5173 | Allowed CORS origin |

## API
| Method | Path | Body / result |
|---|---|---|
| POST | /api/chat | `{"question": "...", "conversation_id": "abc"}` returns answer, answerable, grounded, sources, warning, confidence, standalone_question |
| DELETE | /api/chat/{id} | Clears that conversation |
| GET | /api/health | Status and chunk count |

## Evaluation
31 questions (26 answerable, 5 unanswerable) in `backend/evaluation/test_questions.json`.
`python evaluation/evaluate.py` measures retrieval; add `--answers` for abstention, correctness,
citation accuracy, and numeric groundedness.

| Retrieval | Hit@k | MRR | P@k | R@k |
|---|---|---|---|---|
| BM25, k=3 | 0.92 | 0.90 | 0.63 | 0.69 |
| BM25, k=5 | 0.96 | 0.91 | 0.43 | 0.73 |
| Dense, k=3 | 0.96 | 0.87 | 0.58 | 0.67 |
| Dense, k=5 | 1.0 | 0.88 | 0.43 | 0.75 |
| Hybrid, k=3 | 0.92 | 0.88 | 0.64 | 0.69 |
| Hybrid, k=5 | 1.0 | 0.90 | 0.43 | 0.75 |

A chunk counts as relevant if it comes from the expected PDF and contains all expected facts.

Answer metrics: abstention 31/31, correctness 26/26, citation accuracy 26/26,
numeric groundedness 26/26.

## Limitations and next steps
Memory is per server and lost on restart; no rate limiting; keyword-based correctness scoring;
number check does not prove the sentence is right. Next: reranker, LLM-judged groundedness,
persistent sessions, streaming.
