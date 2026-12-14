"""Extract residence updates with Ollama and query them in SQLite."""

import sqlite3
from contextlib import closing
from urllib.error import URLError

from llm_extractor import extract_update
from memory_store import location_on, seed_locations


def to_location_record(update):
    """Adapt a confirmed, dated residence update to the SQLite table."""
    if (
        update["status"] != "confirmed"
        or update["attribute"] != "residence"
        or update["effective_date"] is None
    ):
        return None

    return (
        update["subject"],
        update["value"],
        f"{update['effective_date']}T00:00",
        update["recorded_at"],
        update["source_id"],
    )


def main():
    messages = (
        ("I moved to Chennai on May 20, 2023.", "2023-05-20T18:00", "demo_1"),
        ("I moved to Bengaluru two days ago.", "2023-05-27T12:00", "demo_2"),
        ("I might move to Kochi next month.", "2023-05-28T12:00", "demo_3"),
    )
    context = []
    stored_sources = []
    with closing(sqlite3.connect(":memory:")) as connection:
        seed_locations(connection, ())
        for message, recorded_at, source_id in messages:
            update = extract_update("Asha", message, recorded_at, source_id, context)
            record = to_location_record(update)
            print(f"{recorded_at} — {message}")
            if record is None:
                print(f"  Skipped ({update['status']})")
            else:
                seed_locations(connection, (record,))
                stored_sources.append(source_id)
                print(f"  Saved {record[1]} | effective {record[2]} | recorded {record[3]}")
            context.append(f"Asha ({recorded_at}): {message}")

        print("\nWhere was Asha living on May 26 at noon?")
        actual = []
        for known_at in ("2023-05-26T12:00", "2023-05-28T13:00"):
            record = location_on(connection, "Asha", "2023-05-26T12:00", known_at)
            location = record[0] if record else None
            actual.append(location)
            print(f"  Using evidence recorded by {known_at}: {location}")

    passed = stored_sources == ["demo_1", "demo_2"] and actual == ["Chennai", "Bengaluru"]
    print(f"\n{'PASS' if passed else 'FAIL'} — expected two confirmed updates and both historical answers.")
    return int(not passed)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except URLError as error:
        raise SystemExit(f"Ollama request failed: {error}")
