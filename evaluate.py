"""
Retrieval evaluation: compares vector-only vs hybrid retrieval.

eval_questions.csv needs two columns:
    question,answer_keyword
where answer_keyword is a word/phrase that MUST appear in the correct chunk
(e.g. "75%"). A retrieval counts as a hit if any top-k chunk contains it.

Run:  python evaluate.py
"""
import csv
import time

from rag import RAG, TOP_K


def evaluate(rag, rows, mode, k=TOP_K):
    hits, rr_sum, latency = 0, 0.0, 0.0
    for row in rows:
        kw = row["answer_keyword"].lower()
        t0 = time.time()
        chunks = rag.retrieve(row["question"], k=k, mode=mode)
        latency += time.time() - t0
        rank = next((i for i, c in enumerate(chunks, 1)
                     if kw in c["text"].lower()), None)
        if rank:
            hits += 1
            rr_sum += 1.0 / rank
    n = len(rows)
    return {"mode": mode, f"hit@{k}": round(hits / n, 3),
            "MRR": round(rr_sum / n, 3),
            "avg_retrieval_s": round(latency / n, 3)}


if __name__ == "__main__":
    with open("eval_questions.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rag = RAG()
    results = [evaluate(rag, rows, m) for m in ("vector", "hybrid")]

    print(f"\n{'Config':<10}{'Hit@' + str(TOP_K):<10}{'MRR':<8}Latency")
    for r in results:
        print(f"{r['mode']:<10}{r[f'hit@{TOP_K}']:<10}{r['MRR']:<8}"
              f"{r['avg_retrieval_s']}s")

    with open("eval_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys())
        w.writeheader()
        w.writerows(results)
    print("\nSaved eval_results.csv")