"""Evaluate session-level TF-IDF retrieval on cleaned LongMemEval-S."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


DATASET = Path(__file__).resolve().parent / "data" / "longmemeval_s_cleaned.json"
TOP_K = 5


def retrieve_sessions(question, session_ids, sessions):
    session_texts = [
        "\n".join(turn["content"] for turn in session)
        for session in sessions
    ]
    vectorizer = TfidfVectorizer()
    session_vectors = vectorizer.fit_transform(session_texts)
    question_vector = vectorizer.transform([question])

    # TF-IDF vectors are L2-normalized by default, so the dot product is cosine similarity.
    scores = (session_vectors @ question_vector.T).toarray().ravel()
    # Preserve dataset order when scores tie.
    ranked_indices = np.argsort(-scores, kind="stable")
    return [session_ids[index] for index in ranked_indices[:TOP_K]]


def main():
    questions = json.loads(DATASET.read_text(encoding="utf-8"))
    results = defaultdict(list)
    example_miss = None
    skipped = 0

    for item in questions:
        if item["question_id"].endswith("_abs"):
            skipped += 1
            continue

        retrieved = retrieve_sessions(
            item["question"], item["haystack_session_ids"], item["haystack_sessions"]
        )
        evidence = set(item["answer_session_ids"])
        found = len(evidence.intersection(retrieved))
        results[item["question_type"]].append((found / len(evidence), found > 0))

        if example_miss is None and found < len(evidence) and item["question_type"] == "knowledge-update":
            example_miss = (item["question_id"], item["question"], sorted(evidence), retrieved)

    print(f"Dataset: {DATASET.name} | Skipped abstention questions: {skipped}")
    print(f"{'Question type':<27} {'N':>4} {'Recall@5':>9} {'Hit@5':>9}")
    overall = [row for rows in results.values() for row in rows]
    for label, rows in [("Overall", overall), *sorted(results.items())]:
        recall, hits = zip(*rows)
        print(f"{label:<27} {len(rows):>4} {mean(recall):>9.1%} {mean(hits):>9.1%}")

    if example_miss is not None:
        question_id, question, evidence, retrieved = example_miss
        print(f"\nExample knowledge-update with missing evidence ({question_id})")
        print(f"Question: {question}")
        print(f"Evidence sessions: {evidence}")
        print(f"Retrieved sessions: {retrieved}")


if __name__ == "__main__":
    main()
