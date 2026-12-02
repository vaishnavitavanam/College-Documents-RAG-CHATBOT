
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
