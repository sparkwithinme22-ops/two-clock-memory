"""Store and query two versions of Rachel's location in SQLite."""

import sqlite3
from contextlib import closing
from pathlib import Path


DATABASE = Path(__file__).with_name("memory.sqlite3")

# For this demo, use each source session's timestamp as both dates.
RACHEL_LOCATIONS = (
    ("Rachel", "Chicago", "2023-05-24T22:23", "2023-05-24T22:23", "answer_0b1a0942_1"),
    ("Rachel", "the suburbs", "2023-05-27T04:45", "2023-05-27T04:45", "answer_0b1a0942_2"),
)

# Simulate the same move taking effect two days before Rachel reported it.
DELAYED_RACHEL_LOCATIONS = (
    RACHEL_LOCATIONS[0],
    ("Rachel", "the suburbs", "2023-05-25T00:00", "2023-05-27T04:45", "answer_0b1a0942_2"),
)


def seed_locations(connection, records=RACHEL_LOCATIONS):
    """Create the table and insert the demo rows if they are missing."""
    with connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS location_history (
                person TEXT NOT NULL,
                location TEXT NOT NULL,
                effective_from TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                source_session_id TEXT NOT NULL,
                PRIMARY KEY (person, source_session_id)
            )
        """)
        connection.executemany("""
            INSERT INTO location_history
                (person, location, effective_from, recorded_at, source_session_id)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT (person, source_session_id) DO NOTHING
        """, records)


def location_on(connection, person, effective_at, known_at=None):
    """Return the location effective at one time using evidence known by another."""
    return connection.execute("""
        SELECT location, effective_from, recorded_at, source_session_id
        FROM location_history
        WHERE person = ? AND effective_from <= ?
            AND (? IS NULL OR recorded_at <= ?)
        ORDER BY effective_from DESC, recorded_at DESC, source_session_id
        LIMIT 1
    """, (person, effective_at, known_at, known_at)).fetchone()


def main():
    with closing(sqlite3.connect(DATABASE)) as connection:
        seed_locations(connection)

        print(f"Database: {DATABASE.name}")
        for date in ("2023-05-25", "2023-05-28"):
            record = location_on(connection, "Rachel", f"{date}T12:00")
            if record is None:
                print(f"{date} — no location recorded")
                continue

            location, effective_from, recorded_at, source = record
            print(f"{date} — {location}")
            print(f"  Effective from: {effective_from} | Recorded at: {recorded_at}")
            print(f"  Source session: {source}")

    # Keep the hypothetical dates out of the database-backed example.
    with closing(sqlite3.connect(":memory:")) as connection:
        seed_locations(connection, DELAYED_RACHEL_LOCATIONS)
        effective_at = "2023-05-26T12:00"
        print("\nDelayed-report demo: Rachel moved May 25 and reported it May 27.")
        print("Question: Where was Rachel living on May 26 at noon?")
        for known_at in ("2023-05-26T12:00", "2023-05-28T12:00"):
            location, _, _, _ = location_on(connection, "Rachel", effective_at, known_at)
            print(f"  Using information recorded by {known_at}: {location}")


if __name__ == "__main__":
    main()
