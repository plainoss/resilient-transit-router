#!/usr/bin/env python3
"""Generate a tiny synthetic SQLite fixture for rtr-cli's pure-Rust reader tests.

Uses only Python stdlib `sqlite3`, synthetic rows only, and page_size=512 so
both interior table b-tree pages and multi-page overflow chains are exercised.
"""

from pathlib import Path
import sqlite3

OUT_PATH = Path(__file__).resolve().parent / "eval_audit_synthetic.sqlite"


def main() -> None:
    if OUT_PATH.exists():
        OUT_PATH.unlink()

    conn = sqlite3.connect(str(OUT_PATH))
    try:
        conn.execute("PRAGMA page_size = 512;")
        conn.execute("PRAGMA journal_mode = DELETE;")
        conn.execute("PRAGMA auto_vacuum = NONE;")
        conn.execute(
            """
            CREATE TABLE frames (
                frame_id INTEGER PRIMARY KEY AUTOINCREMENT,
                delta_sec INTEGER,
                score REAL,
                payload TEXT,
                raw_tag BLOB
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE leg_snapshots (
                leg_snap_id INTEGER PRIMARY KEY AUTOINCREMENT,
                frame_id INTEGER NOT NULL,
                is_delayed INTEGER NOT NULL,
                is_canceled INTEGER NOT NULL,
                station_name TEXT NOT NULL,
                pred_sec INTEGER
            )
            """
        )

        # Row 1: multi-page overflow text payload (> 1200 bytes on 512B pages)
        overflow_text = "SYNTH_OVERFLOW_START:" + ("0123456789abcdef" * 80) + ":SYNTH_OVERFLOW_END"
        conn.execute(
            "INSERT INTO frames (delta_sec, score, payload, raw_tag) VALUES (?, ?, ?, ?)",
            (120, 0.75, overflow_text, b"\x01\x02"),
        )
        # Row 2: negative integer and NULL float
        conn.execute(
            "INSERT INTO frames (delta_sec, score, payload, raw_tag) VALUES (?, ?, ?, ?)",
            (-42, None, "synthetic_negative_row", None),
        )
        # Row 3: UTF-8 multibyte + binary blob
        conn.execute(
            "INSERT INTO frames (delta_sec, score, payload, raw_tag) VALUES (?, ?, ?, ?)",
            (0, 1.5, "Frankfurt(Main)Hbf -> München Hbf", b"\xde\xad\xbe\xef\x01"),
        )
        # Rows 4..60: enough rows to force multiple leaf + interior b-tree pages at 512B page size
        for i in range(4, 61):
            conn.execute(
                "INSERT INTO frames (delta_sec, score, payload, raw_tag) VALUES (?, ?, ?, ?)",
                (i * 3 - 50, round(i * 0.125, 4), f"synth_frame_{i:03d}_pad_payload", bytes([i % 256])),
            )

        for i in range(1, 26):
            conn.execute(
                """
                INSERT INTO leg_snapshots (frame_id, is_delayed, is_canceled, station_name, pred_sec)
                VALUES (?, ?, ?, ?, ?)
                """,
                ((i % 10) + 1, i % 2, 0 if i % 5 else 1, f"Station_{i:02d}", (i - 5) * 60),
            )

        conn.commit()
    finally:
        conn.close()

    print(f"wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
