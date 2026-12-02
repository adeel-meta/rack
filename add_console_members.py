#!/usr/bin/env python3
"""Add the 8 real members (with photos) to the local console DB.

- Adds a `photo` column to members (nullable; seeds stay NULL).
- Inserts ids 11-18 (11-17 match the hosted console; 18 = R. Cariel).
- Keeps the 10 seed members untouched.
Run on the PC:  python3 add_console_members.py   (from all-rack/)
"""
import sqlite3
import time

DB = "console/data/console.db"

MEMBERS = [
    (11, "D. Rakowsku", "#2b6cb0", "D Rakowsku.jpg"),
    (12, "E. Goncalves", "#d69e2e", "E Goncalves.jpg"),
    (13, "B. Marcellus", "#38a169", "B Marcellus.jpg"),
    (14, "K. Montoya", "#e53e3e", "K Montoya.jpg"),
    (15, "C. Quintero", "#805ad5", "C Quintero.jpg"),
    (16, "C. Miremont", "#dd6b20", "C Miremont.jpg"),
    (17, "F. Manunta", "#319795", "F Manunta.jpg"),
    (18, "R. Cariel", "#d53f8c", "R Cariel.jpg"),
]


def main():
    c = sqlite3.connect(DB)
    cols = [r[1] for r in c.execute("PRAGMA table_info(members)")]
    if "photo" not in cols:
        c.execute("ALTER TABLE members ADD COLUMN photo TEXT")
        print("added photo column")
    else:
        print("photo column already exists")
    now = int(time.time() * 1000)
    for mid, name, color, photo in MEMBERS:
        exists = c.execute("SELECT 1 FROM members WHERE id=?", (mid,)).fetchone()
        if exists:
            c.execute("UPDATE members SET photo=? WHERE id=?", (photo, mid))
            print("updated photo for", name)
        else:
            c.execute(
                "INSERT INTO members "
                "(id, name, tier, color, pts, returns, missed, recoveries, "
                " rate, phone, email, member_since, zone, face_enrolled, "
                " track_across, scoring_enabled, show_on_led, created_at, photo) "
                "VALUES (?, ?, ?, ?, 0, 0, 0, 0, 0.0, ?, ?, ?, ?, 1, 1, 1, 1, ?, ?)",
                (mid, name, "Standard", color, "", "", "",
                 "Dumbbell Rack Area", now, photo),
            )
            print("inserted", name, "id", mid)
    c.commit()
    print("--- members now ---")
    for r in c.execute(
            "SELECT id, name, photo, face_enrolled FROM members ORDER BY id"):
        print(r)
    print("total:", c.execute("SELECT COUNT(*) FROM members").fetchone()[0])
    c.close()


if __name__ == "__main__":
    main()
