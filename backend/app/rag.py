"""The pipeline: question -> retrieval -> context -> LLM -> checked answer + citations."""
import logging
import re
import time
from collections import OrderedDict

from . import config, llm
from .retriever import Retriever

log = logging.getLogger("finbase")

NOT_FOUND = ("I couldn't find that information in the FinBase knowledge base. "
             "Please contact FinBase customer support for clarification.")


def _numbers(text):
    return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))}


def unsupported_numbers(answer, chunks, question):
    """Numbers in the answer that appear in neither the sources nor the question."""
    answer = re.sub(r"\[\d+\]|(?m:^\s*\d+\.\s)", "", answer)
    allowed = _numbers(question + " " + " ".join(c["text"] for c in chunks))
    return sorted(_numbers(answer) - allowed)


def _citation(chunk):
    return {"document": chunk["source"], "category": chunk["category"],
            "section": chunk["section"], "page": chunk["page"], "reference": chunk["ref"],
            "snippet": chunk["text"].split("\n", 1)[1][:600],
            "similarity": round(chunk["similarity"], 3) if chunk["similarity"] else None}


class RagPipeline:
    def __init__(self):
        self.retriever = Retriever()
        self.memory = OrderedDict()   # conversation_id -> [(question, answer), ...]

    def reset(self, conversation_id):
        self.memory.pop(conversation_id, None)

    def _standalone(self, history, question):
        if not history:
            return question
        try:
            return llm.rewrite_question(history, question) or question
        except Exception:
            log.exception("Query rewriting failed")
            return f"{history[-1][0]} {question}"

    def ask(self, question, conversation_id="default"):
        started = time.perf_counter()
        history = self.memory.get(conversation_id, [])
        query = self._standalone(history, question)
        chunks, best = self.retriever.search(query)
        result = {"answer": NOT_FOUND, "answerable": False, "grounded": True,
                  "sources": [], "warning": None, "standalone_question": query,
                  "confidence": round(best, 3) if best is not None else None}

        relevant = chunks and (best is None or best >= config.MIN_SIMILARITY)
        if relevant:
            try:
                data = llm.grounded_answer(query, chunks)
                if data.get("answerable"):
                    used = [chunks[i - 1] for i in data.get("used_sources", [])
                            if isinstance(i, int) and 1 <= i <= len(chunks)]
                    result.update(answer=data["answer"], answerable=True,
                                  sources=[_citation(c) for c in used])
                    bad = unsupported_numbers(data["answer"], chunks, query)
                    if bad or not used:
                        result.update(grounded=False, warning=(
                            "Please verify: part of this answer could not be matched to the sources."))
            except Exception:
                log.exception("LLM call failed")
                top = chunks[0]
                result.update(
                    answer="The AI service is unavailable. This is the closest passage, "
                           "which may or may not answer your question:\n\n" + top["text"].split("\n", 1)[1],
                    answerable=True, grounded=False, sources=[_citation(top)],
                    warning="Unprocessed search result.")

        history = (history + [(query, result["answer"])])[-4:]
        self.memory[conversation_id] = history
        self.memory.move_to_end(conversation_id)
        if len(self.memory) > 500:          # keep memory bounded on a public server
            self.memory.popitem(last=False)
        log.info("q=%r answerable=%s confidence=%s ms=%d", query, result["answerable"],
                 result["confidence"], (time.perf_counter() - started) * 1000)
        return result
