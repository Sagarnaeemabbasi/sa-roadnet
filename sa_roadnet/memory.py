"""Autobiographical memory (Damasio) + executive memory / decision log (Haykin).

SQLite store of every run, every reported/deferred damage item with the full
evidence that led to the decision, and every human review. Reviews are fed back
into the self-assessment Bayesian Network.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, video TEXT, started REAL, frames INTEGER, summary TEXT);
CREATE TABLE IF NOT EXISTS items (
  item_id TEXT PRIMARY KEY, run_id TEXT, track_id INTEGER, frame_idx INTEGER, time_s REAL,
  cls TEXT, box TEXT, lat REAL, lon REAL, action TEXT, reliability REAL, priority TEXT,
  priority_score REAL, evidence TEXT, decision TEXT, image TEXT);
CREATE TABLE IF NOT EXISTS reviews (
  item_id TEXT PRIMARY KEY, correct INTEGER, true_cls TEXT, true_priority TEXT,
  note TEXT, reviewed REAL);
"""


class Memory:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def start_run(self, run_id: str, video: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?)",
                        (run_id, video, time.time(), 0, None))
        self.db.commit()

    def finish_run(self, run_id: str, frames: int, summary: dict) -> None:
        self.db.execute("UPDATE runs SET frames=?, summary=? WHERE run_id=?",
                        (frames, json.dumps(summary), run_id))
        self.db.commit()

    def log_item(self, run_id: str, item: dict) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (item["item_id"], run_id, item["track_id"], item["frame_idx"], item["time_s"],
             item["cls"], json.dumps(item["box"]), item.get("lat"), item.get("lon"),
             item["action"], item["reliability_score"], item.get("priority"),
             item.get("priority_score"), json.dumps(item["evidence"]),
             json.dumps(item["decision_trace"]), item.get("image")))
        self.db.commit()

    def add_review(self, item_id: str, correct: bool, true_cls: str | None = None,
                   true_priority: str | None = None, note: str = "") -> None:
        self.db.execute("INSERT OR REPLACE INTO reviews VALUES (?,?,?,?,?,?)",
                        (item_id, int(correct), true_cls, true_priority, note, time.time()))
        self.db.commit()

    def reviewed_records(self) -> list[dict]:
        rows = self.db.execute(
            "SELECT i.evidence, r.correct, i.cls, r.true_cls FROM items i "
            "JOIN reviews r ON r.item_id = i.item_id").fetchall()
        return [{"evidence": json.loads(r["evidence"]), "correct": bool(r["correct"]),
                 "cls": r["cls"], "true_cls": r["true_cls"]} for r in rows]

    def error_history(self) -> dict[str, dict]:
        """Past reviewer-confirmed accuracy per class: the system's memory of its own errors."""
        rows = self.db.execute(
            "SELECT i.cls, COUNT(*) n, SUM(r.correct) ok FROM items i "
            "JOIN reviews r ON r.item_id = i.item_id GROUP BY i.cls").fetchall()
        return {r["cls"]: {"reviewed": r["n"], "accuracy": r["ok"] / r["n"]} for r in rows}
