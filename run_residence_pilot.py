"""Compare three ways of providing memory to the same local answer model."""

import argparse
import json
import sqlite3
from contextlib import closing
from math import ceil
from pathlib import Path
from time import perf_counter

from llm_extractor import MODEL, extract_update, ollama_chat
from llm_memory_demo import to_location_record
from memory_store import location_on, seed_locations
from tfidf_baseline import retrieve_sessions


DATASET = Path(__file__).parent / "evaluation" / "residence_pilot.json"
EVIDENCE_BYTES = 1024
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": ["string", "null"]}},
    "required": ["answer"],
}


def ingest(history, connection):
    """Extract once in chronological order so both structured methods share updates."""
    context = []
    records = {}
    for message in sorted(history["messages"], key=lambda item: item["recorded_at"]):
        speaker, text = message["speaker"], message["text"]
        recorded_at = message["recorded_at"]
        update = extract_update(speaker, text, recorded_at, message["source_id"], context)
        record = to_location_record(update)
        if record is None:
            print(f"  {message['source_id']}: skipped ({update['status']})")
        else:
            seed_locations(connection, (record,))
            records[message["source_id"]] = record
            print(f"  {message['source_id']}: {record[0]} → {record[1]} (effective {record[2]})")
        context.append(f"{speaker} ({recorded_at}): {text}")
    return records


def labeled_records(history):
    """Use annotated facts with the original message timestamps."""
    timestamps = {item["source_id"]: item["recorded_at"] for item in history["messages"]}
    return {
        source: (label["subject"], label["location"], label["effective_date"] + "T00:00",
                 timestamps[source], source)
        for source, label in history["labeled_updates"].items()
    }


def evidence_by_method(connection, messages, question):
    cutoff = question["known_at"]
    visible = {item["source_id"]: item for item in messages if item["recorded_at"] <= cutoff}
    retrieved = retrieve_sessions(
        question["question"], list(visible),
        [[{"content": item["text"]}] for item in visible.values()],
    ) if visible else []
    tfidf = [
        f"{item['recorded_at']} {item['speaker']}: {item['text']}"
        for item in (visible[source] for source in retrieved)
    ]

    latest = {}
    for person, location, recorded_at, source in connection.execute("""
        SELECT person, location, recorded_at, source_session_id
        FROM location_history WHERE recorded_at <= ?
        ORDER BY recorded_at DESC, source_session_id
    """, (cutoff,)):
        latest.setdefault(person, (f"{person}: {location} (reported {recorded_at})",
                                   (person, location, source)))

    temporal = []
    for person in latest:
        record = location_on(connection, person, question["effective_at"], cutoff)
        if record:
            location, effective_from, recorded_at, source = record
            temporal.append((f"{person}: {location} (effective {effective_from}, reported {recorded_at})",
                             (person, location, source)))

    return {"TF-IDF": [(text, None) for text in tfidf],
            "Latest value": list(latest.values()), "Two clocks": temporal}


def answer_question(question, evidence):
    bounded = "\n".join(evidence).encode("utf-8")[:EVIDENCE_BYTES].decode("utf-8", errors="ignore")
    prompt = {
        "question": question["question"],
        "effective_at": question["effective_at"],
        "known_at": question["known_at"],
        "evidence": bounded,
    }
    response = ollama_chat({
        "model": MODEL,
        "stream": False,
        "format": ANSWER_SCHEMA,
        "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 64},
        "messages": [
            {"role": "system", "content": "Answer the residence question using the supplied evidence. "
             "Resolve any relative dates using the message date. The effective_at date is the time "
             "asked about, and known_at is the evidence cutoff. Return JSON with answer set to the "
             "city name only, or null if you cannot answer."},
            {"role": "user", "content": json.dumps(prompt)},
        ],
    })
    return json.loads(response["message"]["content"])["answer"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--compare-inputs", action="store_true",
                        help="Compare labeled and extracted inputs for the two structured methods.")
    args = parser.parse_args()
    histories = json.loads(args.dataset.read_text())["histories"]
    scores = {}
    evidence_scores = {}
    category_scores = {}
    extraction_seconds = 0.0
    for history in histories:
        print(f"\n{history['history_id']}")
        with closing(sqlite3.connect(":memory:")) as connection, closing(sqlite3.connect(":memory:")) as labeled:
            seed_locations(connection, ())
            extraction_start = perf_counter()
            extracted = ingest(history, connection)
            extraction_seconds += perf_counter() - extraction_start
            if args.compare_inputs:
                labels = labeled_records(history)
                seed_locations(labeled, labels.values())
                for source in sorted(labels.keys() | extracted.keys()):
                    if labels.get(source) != extracted.get(source):
                        print(f"  Extraction mismatch {source}: expected {labels.get(source)}, got {extracted.get(source)}")
            for question in history["questions"]:
                evidence = evidence_by_method(connection, history["messages"], question)
                if args.compare_inputs:
                    reference = evidence_by_method(labeled, history["messages"], question)
                    evidence = {
                        f"{mode} / {method}": items[method]
                        for mode, items in (("Labeled", reference), ("Extracted", evidence))
                        for method in ("Latest value", "Two clocks")
                    }
                    source = question["expected_source_id"]
                    person, location, _, _, _ = labels[source]
                    expected_evidence = (person, location, source)
                expected = question["expected_answer"]
                stale_values = {value.casefold() for value in question.get("stale_answers", ())}
                print(f"  {question['question_id']} — expected {expected}")
                for method, items in evidence.items():
                    answer_start = perf_counter()
                    answer = answer_question(question, [text for text, _ in items])
                    elapsed = perf_counter() - answer_start
                    normalized = answer.strip().casefold() if isinstance(answer, str) else None
                    correct = normalized == expected.casefold()
                    stale = normalized in stale_values
                    scores.setdefault(method, []).append((correct, stale, bool(stale_values), elapsed))
                    outcome = "PASS" if correct else "STALE" if stale else "MISS"
                    evidence_note = ""
                    if args.compare_inputs:
                        selected = [record for _, record in items if record[0] == person]
                        evidence_correct = expected_evidence in selected
                        evidence_scores.setdefault(method, []).append(evidence_correct)
                        if "type" in question:
                            category_scores.setdefault((method, question["type"]), []).append(
                                (correct, evidence_correct)
                            )
                        evidence_note = f" | evidence {'PASS' if evidence_correct else 'MISS'} {selected}"
                    print(f"    {method:<24} {outcome:<5} {answer} ({elapsed:.2f} s){evidence_note}")
    print("\nSummary (answer request latency, excluding extraction and retrieval)")
    for method, results in scores.items():
        correct, stale, eligible, latencies = zip(*results)
        p95 = sorted(latencies)[ceil(0.95 * len(latencies)) - 1]
        stale_rate = f"{sum(stale)}/{sum(eligible)}" if any(eligible) else "unscored"
        print(f"{method:<12} accuracy {sum(correct)}/{len(correct)} | stale {stale_rate} | p95 {p95:.2f} s")
        if method in evidence_scores:
            checks = evidence_scores[method]
            print(f"  Correct person, location, and source selected: {sum(checks)}/{len(checks)}")
        for (group_method, category), checks in sorted(category_scores.items()):
            if group_method == method:
                correct_answers, correct_evidence = zip(*checks)
                print(f"  {category}: answers {sum(correct_answers)}/{len(checks)}, "
                      f"evidence {sum(correct_evidence)}/{len(checks)}")
    print(f"Shared structured extraction: {extraction_seconds:.1f} s")


if __name__ == "__main__":
    start = perf_counter()
    main()
    print(f"Total runtime: {perf_counter() - start:.1f} s")
