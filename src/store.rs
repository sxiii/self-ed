//! SQLite state store: tasks, trajectories, datasets, model versions, eval runs.
//! Single source of truth; the loop is resumable from this database.

use std::path::Path;

use anyhow::{Context, Result};
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::Value;

use crate::types::{now, Task, TaskIn, Trajectory};

const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS tasks (
  id INTEGER PRIMARY KEY,
  task_id TEXT UNIQUE,
  domain TEXT,
  difficulty INTEGER DEFAULT 1,
  provenance TEXT,
  eval_split TEXT,
  prompt TEXT NOT NULL,
  verifier TEXT NOT NULL,
  source_url TEXT,
  status TEXT DEFAULT 'active',
  created_at REAL
);
CREATE TABLE IF NOT EXISTS trajectories (
  id INTEGER PRIMARY KEY,
  task_id TEXT NOT NULL,
  model_version TEXT NOT NULL,
  sample_idx INTEGER,
  prompt_tokens INTEGER,
  completion TEXT,
  rationale TEXT,
  code TEXT,
  latency_s REAL,
  tok_s REAL,
  passed INTEGER,
  verifier_detail TEXT,
  curated INTEGER DEFAULT 0,
  created_at REAL
);
CREATE TABLE IF NOT EXISTS datasets (
  id INTEGER PRIMARY KEY,
  version TEXT UNIQUE,
  path TEXT,
  n_examples INTEGER,
  replay_ratio REAL,
  task_ids TEXT,
  created_at REAL
);
CREATE TABLE IF NOT EXISTS model_versions (
  id INTEGER PRIMARY KEY,
  version TEXT UNIQUE,
  kind TEXT,
  path TEXT,
  parent TEXT,
  dataset_version TEXT,
  status TEXT,
  gate_report TEXT,
  train_meta TEXT,
  created_at REAL
);
CREATE TABLE IF NOT EXISTS eval_runs (
  id INTEGER PRIMARY KEY,
  model_version TEXT,
  suite TEXT,
  metrics TEXT,
  created_at REAL
);
CREATE TABLE IF NOT EXISTS loop_state (
  key TEXT PRIMARY KEY,
  value TEXT
);
CREATE INDEX IF NOT EXISTS idx_traj_task ON trajectories(task_id);
CREATE INDEX IF NOT EXISTS idx_traj_curated ON trajectories(curated, passed);
"#;

pub struct Store {
    pub db: Connection,
}

impl Store {
    pub fn open(path: &str) -> Result<Self> {
        if let Some(parent) = Path::new(path).parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let db = Connection::open(path).with_context(|| format!("opening {path}"))?;
        db.execute_batch(SCHEMA)?;
        Ok(Self { db })
    }

    // ---- tasks ----------------------------------------------------------

    pub fn add_task(&self, t: &TaskIn) -> Result<String> {
        let task_id = t
            .task_id
            .clone()
            .unwrap_or_else(|| format!("tsk_{:09}", (now() * 1000.0) as i64 % 1_000_000_000));
        let verifier = serde_json::to_string(&t.verifier)?;
        self.db.execute(
            "INSERT OR IGNORE INTO tasks (task_id, domain, difficulty, provenance, \
             eval_split, prompt, verifier, source_url, status, created_at) \
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,'active',?9)",
            params![
                task_id,
                t.domain,
                t.difficulty,
                t.provenance,
                t.eval_split,
                t.prompt,
                verifier,
                t.source_url,
                now()
            ],
        )?;
        Ok(task_id)
    }

    /// split: Some("holdout") | Some("train") | None (all)
    pub fn tasks(
        &self,
        split: Option<&str>,
        domain: Option<&str>,
        limit: Option<u32>,
    ) -> Result<Vec<Task>> {
        let mut sql = String::from(
            "SELECT id, task_id, domain, difficulty, provenance, eval_split, prompt, \
             verifier, source_url, status, created_at FROM tasks WHERE status='active'",
        );
        let mut args: Vec<String> = Vec::new();
        if split == Some("holdout") {
            sql.push_str(" AND eval_split='holdout'");
        } else if split == Some("train") {
            sql.push_str(" AND eval_split IS NOT 'holdout'");
        }
        if let Some(d) = domain {
            sql.push_str(" AND domain=?");
            args.push(d.to_string());
        }
        sql.push_str(" ORDER BY RANDOM()");
        if let Some(n) = limit {
            sql.push_str(&format!(" LIMIT {n}"));
        }
        let mut stmt = self.db.prepare(&sql)?;
        let rows = stmt.query_map(rusqlite::params_from_iter(args.iter()), |r| {
            Ok(Task {
                rowid: r.get(0)?,
                task_id: r.get(1)?,
                domain: r.get(2)?,
                difficulty: r.get(3)?,
                provenance: r.get(4)?,
                eval_split: r.get(5)?,
                prompt: r.get(6)?,
                verifier: serde_json::from_str::<crate::types::VerifierSpec>(
                    &r.get::<_, String>(7)?,
                )
                .map_err(|e| {
                    rusqlite::Error::FromSqlConversionFailure(
                        7,
                        rusqlite::types::Type::Text,
                        Box::new(e),
                    )
                })?,
                source_url: r.get(8)?,
                status: r.get(9)?,
                created_at: r.get(10)?,
            })
        })?;
        Ok(rows.filter_map(|r| r.ok()).collect())
    }

    pub fn task_count(&self, provenance: Option<&str>) -> Result<i64> {
        let sql = match provenance {
            Some(_) => "SELECT COUNT(*) FROM tasks WHERE status='active' AND provenance=?",
            None => "SELECT COUNT(*) FROM tasks WHERE status='active'",
        };
        let n: i64 = match provenance {
            Some(p) => self.db.query_row(sql, params![p], |r| r.get(0))?,
            None => self.db.query_row(sql, [], |r| r.get(0))?,
        };
        Ok(n)
    }

    pub fn task_prompt(&self, task_id: &str) -> Result<Option<String>> {
        Ok(self.db.query_row(
            "SELECT prompt FROM tasks WHERE task_id=?",
            params![task_id],
            |r| r.get(0),
        )?)
    }

    // ---- trajectories ---------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn add_trajectory(
        &self,
        task_id: &str,
        model_version: &str,
        sample_idx: i64,
        prompt_tokens: Option<i64>,
        completion: &str,
        rationale: Option<&str>,
        code: Option<&str>,
        latency_s: f64,
        tok_s: f64,
        passed: bool,
        verifier_detail: &Value,
    ) -> Result<i64> {
        let id = self.db.execute(
            "INSERT INTO trajectories (task_id, model_version, sample_idx, \
             prompt_tokens, completion, rationale, code, latency_s, tok_s, passed, \
             verifier_detail, created_at) \
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12)",
            params![
                task_id,
                model_version,
                sample_idx,
                prompt_tokens,
                completion,
                rationale,
                code,
                latency_s,
                tok_s,
                passed as i32,
                verifier_detail.to_string(),
                now()
            ],
        )?;
        Ok(id as i64)
    }

    pub fn trajectories_for(&self, task_id: &str) -> Result<Vec<Trajectory>> {
        let mut stmt = self.db.prepare(
            "SELECT id, task_id, model_version, sample_idx, prompt_tokens, completion, \
             rationale, code, latency_s, tok_s, passed, verifier_detail, curated, \
             created_at FROM trajectories WHERE task_id=?",
        )?;
        let rows = stmt.query_map(params![task_id], trajectory_row)?;
        Ok(rows.filter_map(|r| r.ok()).collect())
    }

    pub fn curated_trajectories(&self) -> Result<Vec<Trajectory>> {
        let mut stmt = self.db.prepare(
            "SELECT t.id, t.task_id, t.model_version, t.sample_idx, t.prompt_tokens, \
             t.completion, t.rationale, t.code, t.latency_s, t.tok_s, t.passed, \
             t.verifier_detail, t.curated, t.created_at, d.domain \
             FROM trajectories t JOIN tasks d ON t.task_id = d.task_id \
             WHERE t.curated=1 AND t.passed=1",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(Trajectory {
                id: r.get(0)?,
                task_id: r.get(1)?,
                model_version: r.get(2)?,
                sample_idx: r.get(3)?,
                prompt_tokens: r.get(4)?,
                completion: r.get(5)?,
                rationale: r.get(6)?,
                code: r.get(7)?,
                latency_s: r.get(8)?,
                tok_s: r.get(9)?,
                passed: r.get::<_, i32>(10)? != 0,
                verifier_detail: serde_json::from_str(&r.get::<_, String>(11)?)
                    .unwrap_or(Value::Null),
                curated: r.get::<_, i32>(12)? != 0,
                created_at: r.get(13)?,
                domain: r.get(14)?,
            })
        })?;
        Ok(rows.filter_map(|r| r.ok()).collect())
    }

    pub fn mark_curated(&self, ids: &[i64]) -> Result<()> {
        for chunk in ids.chunks(500) {
            let placeholders: Vec<String> =
                (0..chunk.len()).map(|i| format!("?{}", i + 1)).collect();
            let sql = format!(
                "UPDATE trajectories SET curated=1 WHERE id IN ({})",
                placeholders.join(",")
            );
            self.db
                .prepare(&sql)?
                .execute(rusqlite::params_from_iter(chunk.iter()))?;
        }
        Ok(())
    }

    pub fn solve_stats(&self, task_id: &str) -> Result<(i64, i64)> {
        let (n, p): (i64, Option<i64>) = self.db.query_row(
            "SELECT COUNT(*), SUM(passed) FROM trajectories WHERE task_id=?",
            params![task_id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        Ok((n, p.unwrap_or(0)))
    }

    // ---- datasets & versions -------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn add_dataset(
        &self,
        version: &str,
        path: &str,
        n: i64,
        replay_ratio: f64,
        task_ids: &[String],
    ) -> Result<()> {
        self.db.execute(
            "INSERT OR REPLACE INTO datasets (version, path, n_examples, \
             replay_ratio, task_ids, created_at) VALUES (?1,?2,?3,?4,?5,?6)",
            params![
                version,
                path,
                n,
                replay_ratio,
                serde_json::to_string(task_ids)?,
                now()
            ],
        )?;
        Ok(())
    }

    pub fn dataset(&self, version: &str) -> Result<Option<(String, i64)>> {
        Ok(self
            .db
            .query_row(
                "SELECT path, n_examples FROM datasets WHERE version=?",
                params![version],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?)
    }

    pub fn add_model_version(
        &self,
        version: &str,
        kind: &str,
        path: &str,
        parent: Option<&str>,
        dataset_version: Option<&str>,
        train_meta: &Value,
    ) -> Result<()> {
        self.db.execute(
            "INSERT OR REPLACE INTO model_versions (version, kind, path, parent, \
             dataset_version, status, train_meta, created_at) \
             VALUES (?1,?2,?3,?4,?5,'candidate',?6,?7)",
            params![
                version,
                kind,
                path,
                parent,
                dataset_version,
                train_meta.to_string(),
                now()
            ],
        )?;
        Ok(())
    }

    pub fn set_version_status(
        &self,
        version: &str,
        status: &str,
        gate_report: Option<&Value>,
    ) -> Result<()> {
        self.db.execute(
            "UPDATE model_versions SET status=?, gate_report=? WHERE version=?",
            params![status, gate_report.map(|v| v.to_string()), version],
        )?;
        Ok(())
    }

    pub fn current_version(&self) -> Result<Option<ModelVersion>> {
        Ok(self
            .db
            .query_row(
                "SELECT version, kind, path, parent, dataset_version, status, created_at \
             FROM model_versions WHERE status='current' \
             ORDER BY created_at DESC LIMIT 1",
                [],
                |r| {
                    Ok(ModelVersion {
                        version: r.get(0)?,
                        kind: r.get(1)?,
                        path: r.get(2)?,
                        parent: r.get(3)?,
                        dataset_version: r.get(4)?,
                        status: r.get(5)?,
                        created_at: r.get(6)?,
                    })
                },
            )
            .optional()?)
    }

    pub fn latest_candidate(&self) -> Result<Option<String>> {
        Ok(self
            .db
            .query_row(
                "SELECT version FROM model_versions WHERE status='candidate' \
             ORDER BY created_at DESC LIMIT 1",
                [],
                |r| r.get(0),
            )
            .optional()?)
    }

    pub fn next_version_id(&self, prefix: &str) -> Result<String> {
        let like = format!("{prefix}v%");
        let mut stmt = self
            .db
            .prepare("SELECT version FROM model_versions WHERE version LIKE ?")?;
        let rows = stmt.query_map(params![like], |r| r.get::<_, String>(0))?;
        let mut max = 0i64;
        for v in rows.filter_map(|r| r.ok()) {
            if let Some(num) = v.rsplit_once('v').and_then(|(_, n)| n.parse().ok()) {
                max = max.max(num);
            }
        }
        Ok(format!("{prefix}v{}", max + 1))
    }

    // ---- eval & loop state ----------------------------------------------

    pub fn add_eval(&self, model_version: &str, suite: &str, metrics: &Value) -> Result<()> {
        self.db.execute(
            "INSERT INTO eval_runs (model_version, suite, metrics, created_at) \
             VALUES (?1,?2,?3,?4)",
            params![model_version, suite, metrics.to_string(), now()],
        )?;
        Ok(())
    }

    pub fn last_eval(&self, model_version: &str, suite: &str) -> Result<Option<Value>> {
        Ok(self
            .db
            .query_row(
                "SELECT metrics FROM eval_runs WHERE model_version=? AND suite=? \
             ORDER BY created_at DESC LIMIT 1",
                params![model_version, suite],
                |r| r.get::<_, String>(0),
            )
            .optional()?
            .map(|s| serde_json::from_str(&s).unwrap_or(Value::Null)))
    }

    pub fn get_state(&self, key: &str) -> Result<Option<String>> {
        Ok(self
            .db
            .query_row(
                "SELECT value FROM loop_state WHERE key=?",
                params![key],
                |r| r.get(0),
            )
            .optional()?)
    }

    pub fn get_state_i64(&self, key: &str) -> Result<i64> {
        Ok(self
            .get_state(key)?
            .and_then(|v| v.parse().ok())
            .unwrap_or(0))
    }

    pub fn set_state(&self, key: &str, value: &str) -> Result<()> {
        self.db.execute(
            "INSERT OR REPLACE INTO loop_state (key, value) VALUES (?1,?2)",
            params![key, value],
        )?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct ModelVersion {
    pub version: String,
    #[allow(dead_code)]
    pub kind: String,
    #[allow(dead_code)]
    pub path: String,
    #[allow(dead_code)]
    pub parent: Option<String>,
    #[allow(dead_code)]
    pub dataset_version: Option<String>,
    #[allow(dead_code)]
    pub status: String,
    #[allow(dead_code)]
    pub created_at: f64,
}

fn trajectory_row(r: &rusqlite::Row) -> rusqlite::Result<Trajectory> {
    Ok(Trajectory {
        id: r.get(0)?,
        task_id: r.get(1)?,
        model_version: r.get(2)?,
        sample_idx: r.get(3)?,
        prompt_tokens: r.get(4)?,
        completion: r.get(5)?,
        rationale: r.get(6)?,
        code: r.get(7)?,
        latency_s: r.get(8)?,
        tok_s: r.get(9)?,
        passed: r.get::<_, i32>(10)? != 0,
        verifier_detail: serde_json::from_str(&r.get::<_, String>(11)?).unwrap_or(Value::Null),
        curated: r.get::<_, i32>(12)? != 0,
        created_at: r.get(13)?,
        domain: None,
    })
}
