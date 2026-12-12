"""SQLite state store: tasks, trajectories, dataset versions, model versions.

Single source of truth. The loop is resumable: every phase reads/writes here.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
  id INTEGER PRIMARY KEY,
  task_id TEXT UNIQUE,             -- human-readable, e.g. tsk_000123 or exo_slash_...
  domain TEXT,                     -- rust_code | rust_docs | linux | math
  difficulty INTEGER DEFAULT 1,
  provenance TEXT,                 -- seed | exercism | llm_api | self
  eval_split TEXT,                 -- holdout | train | NULL
  prompt TEXT NOT NULL,
  verifier TEXT NOT NULL,          -- JSON: {kind, tests, reference, timeout_s, ...}
  source_url TEXT,
  status TEXT DEFAULT 'active',    -- active | retired | broken
  created_at REAL
);
CREATE TABLE IF NOT EXISTS trajectories (
  id INTEGER PRIMARY KEY,
  task_id TEXT NOT NULL,
  model_version TEXT NOT NULL,     -- version id of the model that produced it
  sample_idx INTEGER,
  prompt_tokens INTEGER,
  completion TEXT,
  rationale TEXT,
  code TEXT,
  latency_s REAL,
  tok_s REAL,
  passed INTEGER,                  -- 0/1 verifier verdict
  verifier_detail TEXT,            -- JSON: test output, scores
  curated INTEGER DEFAULT 0,       -- kept by curator?
  created_at REAL
);
CREATE TABLE IF NOT EXISTS datasets (
  id INTEGER PRIMARY KEY,
  version TEXT UNIQUE,             -- ds_v1 ...
  path TEXT,
  n_examples INTEGER,
  replay_ratio REAL,
  task_ids TEXT,                   -- JSON list
  created_at REAL
);
CREATE TABLE IF NOT EXISTS model_versions (
  id INTEGER PRIMARY KEY,
  version TEXT UNIQUE,             -- m_v1 ...
  kind TEXT,                       -- base | lora | merged
  path TEXT,                       -- GGUF or adapter dir
  parent TEXT,                     -- version id it was trained from
  dataset_version TEXT,
  status TEXT,                     -- candidate | current | rejected | retired
  gate_report TEXT,                -- JSON metrics
  train_meta TEXT,                 -- JSON hyperparams
  created_at REAL
);
CREATE TABLE IF NOT EXISTS eval_runs (
  id INTEGER PRIMARY KEY,
  model_version TEXT,
  suite TEXT,                      -- holdout_rust | legacy | speed
  metrics TEXT,                    -- JSON
  created_at REAL
);
CREATE TABLE IF NOT EXISTS loop_state (
  key TEXT PRIMARY KEY,
  value TEXT
);
CREATE INDEX IF NOT EXISTS idx_traj_task ON trajectories(task_id);
CREATE INDEX IF NOT EXISTS idx_traj_curated ON trajectories(curated, passed);
"""


class Store:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.commit()

    # ---- tasks ----------------------------------------------------------
    def add_task(self, task: dict) -> str:
        task_id = task.get("task_id") or f"tsk_{int(time.time()*1000) % 10**9:09d}"
        self.db.execute(
            "INSERT OR IGNORE INTO tasks (task_id, domain, difficulty, provenance,"
            " eval_split, prompt, verifier, source_url, status, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (task_id, task.get("domain", "rust_code"), task.get("difficulty", 1),
             task.get("provenance", "seed"), task.get("eval_split"),
             task["prompt"], json.dumps(task["verifier"]),
             task.get("source_url"), "active", time.time()),
        )
        self.db.commit()
        return task_id

    def tasks(self, split: str | None = None, domain: str | None = None,
              limit: int | None = None) -> list[sqlite3.Row]:
        q = "SELECT * FROM tasks WHERE status='active'"
        args: list = []
        if split == "holdout":
            q += " AND eval_split='holdout'"
        elif split == "train":
            q += " AND eval_split IS NOT 'holdout'"
        if domain:
            q += " AND domain=?"
            args.append(domain)
        q += " ORDER BY RANDOM()"
        if limit:
            q += f" LIMIT {int(limit)}"
        return self.db.execute(q, args).fetchall()

    def task_count(self, provenance: str | None = None) -> int:
        q = "SELECT COUNT(*) c FROM tasks WHERE status='active'"
        args: list = []
        if provenance:
            q += " AND provenance=?"
            args.append(provenance)
        return self.db.execute(q, args).fetchone()["c"]

    # ---- trajectories ---------------------------------------------------
    def add_trajectory(self, traj: dict) -> int:
        cur = self.db.execute(
            "INSERT INTO trajectories (task_id, model_version, sample_idx,"
            " prompt_tokens, completion, rationale, code, latency_s, tok_s,"
            " passed, verifier_detail, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (traj["task_id"], traj["model_version"], traj.get("sample_idx", 0),
             traj.get("prompt_tokens"), traj["completion"], traj.get("rationale"),
             traj.get("code"), traj.get("latency_s"), traj.get("tok_s"),
             int(traj["passed"]), json.dumps(traj.get("verifier_detail", {})),
             time.time()),
        )
        self.db.commit()
        return cur.lastrowid

    def trajectories_for(self, task_id: str) -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT * FROM trajectories WHERE task_id=?", (task_id,)).fetchall()

    def curated_trajectories(self, limit: int | None = None) -> list[sqlite3.Row]:
        q = ("SELECT t.*, d.domain FROM trajectories t JOIN tasks d ON t.task_id=d.task_id"
             " WHERE t.curated=1 AND t.passed=1")
        if limit:
            q += f" LIMIT {int(limit)}"
        return self.db.execute(q).fetchall()

    def mark_curated(self, traj_ids: list[int]):
        self.db.executemany("UPDATE trajectories SET curated=1 WHERE id=?",
                            [(i,) for i in traj_ids])
        self.db.commit()

    def solve_stats(self, task_id: str) -> tuple[int, int]:
        r = self.db.execute(
            "SELECT COUNT(*) n, SUM(passed) p FROM trajectories WHERE task_id=?",
            (task_id,)).fetchone()
        return r["n"] or 0, r["p"] or 0

    # ---- datasets & versions -------------------------------------------
    def add_dataset(self, version: str, path: str, n: int, replay_ratio: float,
                    task_ids: list[str]):
        self.db.execute(
            "INSERT OR REPLACE INTO datasets (version, path, n_examples,"
            " replay_ratio, task_ids, created_at) VALUES (?,?,?,?,?,?)",
            (version, path, n, replay_ratio, json.dumps(task_ids), time.time()))
        self.db.commit()

    def add_model_version(self, version: str, kind: str, path: str, parent: str,
                          dataset_version: str | None, train_meta: dict | None = None):
        self.db.execute(
            "INSERT OR REPLACE INTO model_versions (version, kind, path, parent,"
            " dataset_version, status, train_meta, created_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (version, kind, path, parent, dataset_version, "candidate",
             json.dumps(train_meta or {}), time.time()))
        self.db.commit()

    def set_version_status(self, version: str, status: str,
                           gate_report: dict | None = None):
        self.db.execute(
            "UPDATE model_versions SET status=?, gate_report=? WHERE version=?",
            (status, json.dumps(gate_report) if gate_report else None, version))
        self.db.commit()

    def current_version(self) -> sqlite3.Row | None:
        return self.db.execute(
            "SELECT * FROM model_versions WHERE status='current'"
            " ORDER BY created_at DESC LIMIT 1").fetchone()

    def next_version_id(self, prefix: str) -> str:
        rows = self.db.execute(
            "SELECT version FROM model_versions WHERE version LIKE ?",
            (f"{prefix}v%",)).fetchall()
        nums = [int(r["version"].rsplit("v", 1)[1]) for r in rows] or [0]
        return f"{prefix}v{max(nums) + 1}"

    # ---- eval & loop state ----------------------------------------------
    def add_eval(self, model_version: str, suite: str, metrics: dict):
        self.db.execute(
            "INSERT INTO eval_runs (model_version, suite, metrics, created_at)"
            " VALUES (?,?,?,?)",
            (model_version, suite, json.dumps(metrics), time.time()))
        self.db.commit()

    def last_eval(self, model_version: str, suite: str) -> dict | None:
        r = self.db.execute(
            "SELECT metrics FROM eval_runs WHERE model_version=? AND suite=?"
            " ORDER BY created_at DESC LIMIT 1", (model_version, suite)).fetchone()
        return json.loads(r["metrics"]) if r else None

    def get_state(self, key: str, default: str | None = None) -> str | None:
        r = self.db.execute("SELECT value FROM loop_state WHERE key=?",
                            (key,)).fetchone()
        return r["value"] if r else default

    def set_state(self, key: str, value: str):
        self.db.execute(
            "INSERT OR REPLACE INTO loop_state (key, value) VALUES (?,?)",
            (key, str(value)))
        self.db.commit()