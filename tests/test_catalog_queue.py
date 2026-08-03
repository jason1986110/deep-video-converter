from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from app.catalog import Catalog


class CatalogQueueTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.catalog = Catalog(Path(self.temp.name) / "catalog.sqlite3")
        now = time.time()
        self.project = {
            "id": "project-a",
            "name": "不同视频项目",
            "source_filename": "source-a.mp4",
            "source_path": str(Path(self.temp.name) / "source-a.mp4"),
            "source_hash": "abc",
            "thumbnail_path": None,
            "duration": 4.0,
            "created_at": now,
            "updated_at": now,
            "pinned": False,
            "deleted_at": None,
            "notes": "",
            "actor_names": {},
        }
        self.catalog.upsert_project(self.project)

    def tearDown(self) -> None:
        self.catalog.close()
        self.temp.cleanup()

    def test_project_updates_and_recycle_state_survive_reopen(self) -> None:
        updated = self.catalog.patch_project(
            "project-a", pinned=True, actor_names={"yellow": "男主"}
        )
        self.assertTrue(updated["pinned"])
        self.assertEqual(updated["actor_names"]["yellow"], "男主")
        self.catalog.close()
        self.catalog = Catalog(Path(self.temp.name) / "catalog.sqlite3")
        restored = self.catalog.get_project("project-a")
        self.assertTrue(restored["pinned"])
        self.assertEqual(restored["actor_names"], {"yellow": "男主"})

    def test_ten_different_video_jobs_keep_persistent_fifo_order(self) -> None:
        base = time.time()
        project_ids = []
        for index in range(10):
            project_id = f"project-{index}"
            project_ids.append(project_id)
            project = dict(
                self.project,
                id=project_id,
                name=f"第 {index + 1} 个不同视频",
                source_filename=f"source-{index}.mp4",
                source_hash=f"hash-{index}",
            )
            self.catalog.upsert_project(project)
            self.catalog.upsert_job(
                {
                    "id": f"job-{index:02d}",
                    "project_id": project_id,
                    "status": "queued",
                    "queue_order": base + index,
                    "created_at": base + index,
                    "updated_at": base + index,
                    "modes": ["depth", "pose"] if index == 0 else ["depth"],
                    "job_dir": str(Path(self.temp.name) / f"job-{index}"),
                }
            )
        loaded = self.catalog.load_jobs()
        ordered = sorted(loaded.values(), key=lambda item: item["queue_order"])
        self.assertEqual([item["project_id"] for item in ordered], project_ids)
        self.assertEqual(len(ordered), 10)
        self.assertEqual(ordered[0]["modes"], ["depth", "pose"])

    def test_wal_mode_is_enabled(self) -> None:
        mode = self.catalog.connection.execute("PRAGMA journal_mode").fetchone()[0]
        self.assertEqual(mode.lower(), "wal")


if __name__ == "__main__":
    unittest.main()
