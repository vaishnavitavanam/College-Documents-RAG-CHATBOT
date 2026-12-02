
"""
Retrieval evaluation: compares vector-only vs hybrid retrieval.

eval_questions.csv needs two columns:
    question,answer_keyword

Run: python evaluate.py
"""

import csv
import time
from pathlib import Path

from rag import RAG, TOP_K


# ---------------- CONFIGURATION ----------------

QUESTIONS_FILE = Path("eval_questions.csv")
RESULTS_FILE = Path("eval_results.csv")


# ---------------- LOAD EVALUATION DATASET ----------------

def load_questions():

    if not QUESTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {QUESTIONS_FILE}"
        )

    with open(
        QUESTIONS_FILE,
        newline="",
        encoding="utf-8-sig"
    ) as file:

        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("Evaluation dataset is empty.")

    required_columns = {"question", "answer_keyword"}

    if not required_columns.issubset(rows[0].keys()):
        raise ValueError(
            "CSV must contain question and answer_keyword columns."
        )

    for index, row in enumerate(rows, start=1):

        if not row["question"].strip():
            raise ValueError(
                f"Empty question in row {index}."
            )

        if not row["answer_keyword"].strip():
            raise ValueError(
                f"Empty answer_keyword in row {index}."
            )

    print(
        f"[INFO] Loaded {len(rows)} evaluation questions."
    )

    return rows

# ---------------- EVALUATION FUNCTION ----------------

def evaluate(rag, rows, mode, k=TOP_K):

    if not rows:
        raise ValueError("No evaluation questions available.")

    hits = 0
    rr_sum = 0.0
    latency = 0.0

    for row in rows:

        question = row["question"].strip()
        keyword = row["answer_keyword"].strip().lower()

        start_time = time.perf_counter()

        chunks = rag.retrieve(
            question,
            k=k,
            mode=mode
        )

        latency += time.perf_counter() - start_time

        rank = next(
            (
                i
                for i, chunk in enumerate(chunks, start=1)
                if keyword in chunk["text"].lower()
            ),
            None
        )

        if rank is not None:
            hits += 1
            rr_sum += 1.0 / rank

    total_questions = len(rows)

    return {
        "mode": mode,
        f"hit@{k}": round(hits / total_questions, 3),
        "MRR": round(rr_sum / total_questions, 3),
        "avg_retrieval_s": round(
            latency / total_questions, 3
        )
    }