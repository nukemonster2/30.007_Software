import sqlite3

from pathlib import Path

DB_NAME = "30.007.db"

print("Using database:")
print(Path(DB_NAME).resolve())

def get_connection():
    conn = sqlite3.connect(DB_NAME, timeout=10)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_indexes():
    """Ensure the unique index needed for ON CONFLICT upserts exists.
    Call this once at startup (e.g. in esp32_receiver.py)."""
    conn = get_connection()
    try:
        conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_readings_unique
            ON readings(session_id, taken_at, landmark, side)
        """)
        conn.commit()
    finally:
        conn.close()


def patient_exists(patient_id):
    conn = get_connection()
    cur = conn.cursor()

    cur.execute(
        "SELECT 1 FROM patients WHERE patient_id = ?",
        (patient_id,)
    )

    exists = cur.fetchone() is not None
    conn.close()
    return exists


def ensure_patient(patient_id):
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("""
            INSERT OR IGNORE INTO patients(patient_id)
            VALUES (?)
        """, (patient_id,))
        conn.commit()
    finally:
        conn.close()


def save_session(payload):
    conn = get_connection()
    try:
        cur = conn.cursor()

        cur.execute("""
            INSERT INTO sessions(
                session_id,
                patient_id,
                session_date,
                started_at,
                ended_at,
                administered_by,
                photo_path
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                patient_id      = excluded.patient_id,
                session_date    = excluded.session_date,
                started_at      = excluded.started_at,
                ended_at        = excluded.ended_at,
                administered_by = excluded.administered_by,
                photo_path      = excluded.photo_path
        """, (
            payload["session_id"],
            payload["patient_id"],
            payload["started_at"][:10],
            payload["started_at"],
            payload["ended_at"],
            payload["administered_by"],
            payload.get("photo_path")
        ))

        conn.commit()
    finally:
        conn.close()


def save_readings(payload):
    conn = get_connection()
    try:
        cur = conn.cursor()

        for r in payload["readings"]:
            cur.execute("""
                INSERT INTO readings(
                    session_id,
                    taken_at,
                    landmark,
                    side,
                    frequency,
                    stiffness,
                    asymmetry_idx_frequency,
                    asymmetry_idx_stiffness,
                    flagged
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id, taken_at, landmark, side) DO UPDATE SET
                    frequency = excluded.frequency,
                    stiffness = excluded.stiffness
            """, (
                payload["session_id"],
                r["taken_at"],
                r["landmark"],
                r["side"],
                r["frequency"],
                r["stiffness"],
                None,
                None,
                0
            ))

        conn.commit()
    finally:
        conn.close()