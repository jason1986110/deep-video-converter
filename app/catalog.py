from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1


class Catalog:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.connection = sqlite3.connect(
            str(path), check_same_thread=False, timeout=30
        )
        self.connection.row_factory = sqlite3.Row
        self._initialize()

    def _initialize(self) -> None:
        with self.lock, self.connection:
            self.connection.execute("PRAGMA journal_mode=WAL")
            self.connection.execute("PRAGMA synchronous=NORMAL")
            self.connection.execute("PRAGMA foreign_keys=ON")
            self.connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    source_filename TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    source_hash TEXT,
                    thumbnail_path TEXT,
                    duration REAL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    deleted_at REAL,
                    notes TEXT NOT NULL DEFAULT '',
                    actor_names_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_projects_updated
                    ON projects(deleted_at, pinned DESC, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_projects_hash
                    ON projects(source_hash);
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    queue_order REAL NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    FOREIGN KEY(project_id) REFERENCES projects(id)
                        ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_jobs_queue
                    ON jobs(status, queue_order, created_at);
                CREATE INDEX IF NOT EXISTS idx_jobs_project
                    ON jobs(project_id, created_at DESC);
                """
            )
            self.connection.execute(
                "INSERT OR REPLACE INTO metadata(key, value) VALUES(?, ?)",
                ("schema_version", str(SCHEMA_VERSION)),
            )

    @staticmethod
    def _project_dict(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        data["pinned"] = bool(data["pinned"])
        data["actor_names"] = json.loads(data.pop("actor_names_json") or "{}")
        return data

    def upsert_project(self, project: dict[str, Any]) -> None:
        actor_names = project.get("actor_names", {})
        with self.lock, self.connection:
            self.connection.execute(
                """
                INSERT INTO projects(
                    id, name, source_filename, source_path, source_hash,
                    thumbnail_path, duration, created_at, updated_at, pinned,
                    deleted_at, notes, actor_names_json
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    source_filename=excluded.source_filename,
                    source_path=excluded.source_path,
                    source_hash=COALESCE(excluded.source_hash, projects.source_hash),
                    thumbnail_path=COALESCE(
                        excluded.thumbnail_path, projects.thumbnail_path
                    ),
                    duration=COALESCE(excluded.duration, projects.duration),
                    updated_at=excluded.updated_at,
                    pinned=excluded.pinned,
                    deleted_at=excluded.deleted_at,
                    notes=excluded.notes,
                    actor_names_json=excluded.actor_names_json
                """,
                (
                    project["id"],
                    project["name"],
                    project["source_filename"],
                    project["source_path"],
                    project.get("source_hash"),
                    project.get("thumbnail_path"),
                    project.get("duration"),
                    project["created_at"],
                    project["updated_at"],
                    int(bool(project.get("pinned"))),
                    project.get("deleted_at"),
                    project.get("notes", ""),
                    json.dumps(actor_names, ensure_ascii=False),
                ),
            )

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        with self.lock:
            row = self.connection.execute(
                "SELECT * FROM projects WHERE id=?", (project_id,)
            ).fetchone()
        return self._project_dict(row) if row else None

    def find_project_by_hash(self, source_hash: str) -> dict[str, Any] | None:
        with self.lock:
            row = self.connection.execute(
                """
                SELECT * FROM projects
                WHERE source_hash=? AND deleted_at IS NULL
                ORDER BY created_at LIMIT 1
                """,
                (source_hash,),
            ).fetchone()
        return self._project_dict(row) if row else None

    def list_projects(
        self,
        *,
        include_deleted: bool = False,
        query: str = "",
    ) -> list[dict[str, Any]]:
        clauses = [] if include_deleted else ["deleted_at IS NULL"]
        params: list[Any] = []
        if query:
            clauses.append("(name LIKE ? OR source_filename LIKE ?)")
            value = f"%{query}%"
            params.extend((value, value))
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self.lock:
            rows = self.connection.execute(
                "SELECT * FROM projects"
                + where
                + " ORDER BY pinned DESC, updated_at DESC",
                params,
            ).fetchall()
        return [self._project_dict(row) for row in rows]

    def patch_project(self, project_id: str, **changes: Any) -> dict[str, Any]:
        allowed = {
            "name",
            "pinned",
            "deleted_at",
            "notes",
            "actor_names",
            "thumbnail_path",
            "duration",
        }
        invalid = set(changes) - allowed
        if invalid:
            raise ValueError(f"不支持的项目字段：{', '.join(sorted(invalid))}")
        project = self.get_project(project_id)
        if project is None:
            raise KeyError(project_id)
        project.update(changes)
        project["updated_at"] = time.time()
        self.upsert_project(project)
        return project

    def hard_delete_project(self, project_id: str) -> None:
        with self.lock, self.connection:
            self.connection.execute("DELETE FROM projects WHERE id=?", (project_id,))

    def upsert_job(self, job: dict[str, Any]) -> None:
        payload = json.dumps(job, ensure_ascii=False, separators=(",", ":"))
        with self.lock, self.connection:
            self.connection.execute(
                """
                INSERT INTO jobs(
                    id, project_id, status, queue_order,
                    created_at, updated_at, payload_json
                ) VALUES(?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    project_id=excluded.project_id,
                    status=excluded.status,
                    queue_order=excluded.queue_order,
                    updated_at=excluded.updated_at,
                    payload_json=excluded.payload_json
                """,
                (
                    job["id"],
                    job["project_id"],
                    job["status"],
                    float(job.get("queue_order", job["created_at"])),
                    float(job["created_at"]),
                    float(job["updated_at"]),
                    payload,
                ),
            )

    def load_jobs(self) -> dict[str, dict[str, Any]]:
        with self.lock:
            rows = self.connection.execute(
                "SELECT payload_json FROM jobs ORDER BY created_at"
            ).fetchall()
        result: dict[str, dict[str, Any]] = {}
        for row in rows:
            payload = json.loads(row["payload_json"])
            result[payload["id"]] = payload
        return result

    def delete_job(self, job_id: str) -> None:
        with self.lock, self.connection:
            self.connection.execute("DELETE FROM jobs WHERE id=?", (job_id,))

    def close(self) -> None:
        with self.lock:
            self.connection.close()
