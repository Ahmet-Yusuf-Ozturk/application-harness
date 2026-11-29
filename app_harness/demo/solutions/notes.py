"""Persistent notes storage for the harness's known offline fixture."""

import sqlite3
from pathlib import Path


def connect(db_path):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    connection.execute("CREATE TABLE IF NOT EXISTS notes (id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL)")
    return connection


def create_note(db_path, text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Note text must not be blank")
    connection = connect(db_path)
    try:
        with connection:
            cursor = connection.execute("INSERT INTO notes(text) VALUES (?)", (text,))
            return {"id": cursor.lastrowid, "text": text}
    finally:
        connection.close()


def list_notes(db_path, query=None):
    connection = connect(db_path)
    try:
        notes = [dict(row) for row in connection.execute("SELECT id,text FROM notes ORDER BY id")]
    finally:
        connection.close()
    if query is None:
        return notes
    word = query.strip().lower()
    if not word:
        return []
    return [note for note in notes if word in note['text'].lower().split()]

