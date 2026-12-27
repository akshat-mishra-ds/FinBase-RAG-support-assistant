"""python evaluation/evaluate.py             retrieval only (free, no API calls)
python evaluation/evaluate.py --answers   also test generated answers (uses Gemini quota)"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.rag import RagPipeline  # noqa: E402

HERE = Path(__file__).parent


def norm(text):
    return text.lower().replace(",", "").replace("t + ", "t+")


def relevant(chunk, case):
    """A chunk is relevant if it is from the right PDF and contains every expected fact."""
    return (chunk["source"] == case["expected_source"]
            and all(k in norm(chunk["text"]) for k in case["keywords"]))


def retrieval(pipeline, cases, mode, k):
    hits, rr, precision, recall = [], [], [], []
    cases = [c for c in cases if c["answerable"]]
    for case in cases:
        found, _ = pipeline.retriever.search(case["question"], k=k, mode=mode)
        flags = [relevant(c, case) for c in found]
        total = sum(relevant(c, case) for c in pipeline.retriever.chunks.values())
        hits.append(any(flags))
        rr.append(1 / (flags.index(True) + 1) if any(flags) else 0)
        precision.append(sum(flags) / k)
        recall.append(sum(flags) / total if total else 0)
        if not any(flags):
            print(f"   MISS ({mode}): {case['question']}")
    avg = lambda values: sum(values) / len(values)
    return {"mode": mode, "k": k, "hit_rate": avg(hits), "mrr": avg(rr),
            "precision": avg(precision), "recall": avg(recall)}


def answers(pipeline, cases, delay):
    rows = []
    for number, case in enumerate(cases):
        result = pipeline.ask(case["question"], conversation_id=f"eval-{number}")
        if result["warning"] == "Unprocessed search result.":
            raise SystemExit("Gemini call failed (check key/quota). No scores reported.")
        row = {"question": case["question"], "answer": result["answer"],
               "abstention_ok": result["answerable"] == case["answerable"]}
        if case["answerable"]:
            row["correct"] = all(k in norm(result["answer"]) for k in case["keywords"])
            row["citation_ok"] = any(s["document"] == case["expected_source"] for s in result["sources"])
            row["grounded"] = result["grounded"]
        rows.append(row)
        print(number + 1, "/", len(cases), row)
        time.sleep(delay)
    summary = {}
    for key in ("abstention_ok", "correct", "citation_ok", "grounded"):
        values = [r[key] for r in rows if key in r]
        summary[key] = f"{sum(values)}/{len(values)}"
    return summary, rows


if __name__ == "__main__":
    cases = json.loads((HERE / "test_questions.json").read_text(encoding="utf-8"))
    pipeline = RagPipeline()
    modes = ["bm25"] if "--bm25-only" in sys.argv else ["bm25", "dense", "hybrid"]
    table = [retrieval(pipeline, cases, m, k) for m in modes for k in (3, 5)]
    print(f"\n{'mode':8}{'k':>3}{'hit':>8}{'MRR':>8}{'P@k':>8}{'R@k':>8}")
    for r in table:
        print(f"{r['mode']:8}{r['k']:>3}{r['hit_rate']:8.2f}{r['mrr']:8.2f}"
              f"{r['precision']:8.2f}{r['recall']:8.2f}")
    report = {"retrieval": table}
    if "dense" in modes:   # used to choose MIN_SIMILARITY
        print("\nBest vector similarity per question (answerable vs not):")
        for case in cases:
            _, best = pipeline.retriever.search(case["question"], mode="dense")
            print(f"  {best:.3f}  {'yes' if case['answerable'] else 'NO '}  {case['question']}")
    if "--answers" in sys.argv:
        report["summary"], report["answers"] = answers(pipeline, cases, delay=10)
        print("\n", report["summary"])
    (HERE / "results.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
