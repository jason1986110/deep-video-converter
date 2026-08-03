from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import server  # noqa: E402


SOURCE = ROOT / "tests" / "fixtures" / "two_people_test.mp4"
RESULTS = ROOT / "tests" / "results"
MODES = ("depth", "pose", "depth_pose", "face", "all")
POSE_MODES = {"pose", "depth_pose", "all"}


def probe(path: Path) -> dict:
    result = subprocess.run(
        [
            str(server._bin("ffprobe")),
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,codec_name,width,height",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return json.loads(result.stdout)


def wait_for_job(client, job_id: str, timeout_seconds: int = 600) -> dict:
    deadline = time.time() + timeout_seconds
    last_progress = -1
    while time.time() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        assert response.status_code == 200, response.get_data(as_text=True)
        payload = response.get_json()
        progress = int(payload.get("progress", 0))
        if progress != last_progress:
            print(
                f"  {payload['mode']}: {progress:3d}% "
                f"{payload.get('message', '')}",
                flush=True,
            )
            last_progress = progress
        if payload["status"] in {"completed", "failed", "cancelled"}:
            return payload
        time.sleep(0.5)
    raise TimeoutError(f"job {job_id} timed out")


def run(selected_modes: tuple[str, ...]) -> int:
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    RESULTS.mkdir(parents=True, exist_ok=True)
    client = server.app.test_client()

    health_response = client.get("/api/health")
    health = health_response.get_json()
    assert health_response.status_code == 200 and health["ok"], health
    assert client.get("/").status_code == 200

    report_path = RESULTS / "e2e_report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
    else:
        report = {"modes": {}}
    report["source"] = str(SOURCE)
    report["health"] = health

    for mode in selected_modes:
        print(f"\n[{mode}] submitting", flush=True)
        with SOURCE.open("rb") as stream:
            response = client.post(
                "/api/jobs",
                data={
                    "mode": mode,
                    "file": (stream, SOURCE.name),
                },
                content_type="multipart/form-data",
            )
        assert response.status_code == 202, response.get_data(as_text=True)
        job_id = response.get_json()["id"]
        payload = wait_for_job(client, job_id)
        if payload["status"] != "completed":
            raise RuntimeError(
                f"{mode} failed: {payload.get('message', payload)}"
            )

        download = client.get(payload["download_url"])
        assert download.status_code == 200
        output = RESULTS / f"{mode}.mp4"
        output.write_bytes(download.data)
        media = probe(output)
        streams = media["streams"]
        assert any(item["codec_type"] == "video" for item in streams)
        assert any(item["codec_type"] == "audio" for item in streams)

        stats = payload.get("stats") or {}
        if not stats:
            internal = server.jobs[job_id]
            candidates = sorted(Path(internal["job_dir"]).glob("*.stats.json"))
            if not candidates:
                raise FileNotFoundError("任务未生成统计文件")
            stats = json.loads(candidates[0].read_text(encoding="utf-8"))
        assert stats["frames"] > 0
        assert stats["draws_tracking_boxes"] is False
        assert stats["draws_visible_identifiers"] is False
        if mode in POSE_MODES:
            assert stats["max_people"] >= 2
            assert stats["skeleton_detected_frames"] == stats["frames"]
            assert stats["skeleton_colors_used"] >= 2
            assert "mask_inference_frames" not in stats
            assert "colored_people_max" not in stats
            assert stats["reidentified_tracks"] >= 0
            assert "character_pack_url" in payload
            pack_response = client.get(payload["character_pack_url"])
            assert pack_response.status_code == 200
            assert "人物骨架对应包" in unquote(
                pack_response.headers.get("Content-Disposition", "")
            )
            pack_path = RESULTS / f"{mode}_人物骨架对应包.zip"
            pack_path.write_bytes(pack_response.data)
            with zipfile.ZipFile(pack_path) as archive:
                names = set(archive.namelist())
                required = {
                    "人物骨架颜色索引视频.mp4",
                    "黄色人物_全身.jpg",
                    "黄色人物_脸部.jpg",
                    "紫色人物_全身.jpg",
                    "紫色人物_脸部.jpg",
                    "character_map.json",
                    "人物颜色对应表.jpg",
                    "Seedance人物骨架对应说明.txt",
                }
                assert required.issubset(names), sorted(names)
                visible_text = "\n".join(names)
                visible_text += archive.read(
                    "Seedance人物骨架对应说明.txt"
                ).decode("utf-8")
                mapping = json.loads(
                    archive.read("character_map.json").decode("utf-8")
                )
                visible_text += json.dumps(mapping, ensure_ascii=False)
                assert re.search(r"\b[PF]\d{2}\b", visible_text) is None
                assert "编号" not in visible_text
                assert mapping["version"] == 2
                assert mapping["maximum_distinct_colors"] == 16
                assert len(mapping["characters"]) >= 2
                for character in mapping["characters"]:
                    assert "id" not in character
                    assert "display_label" not in character
                    assert character["color_name_zh"]
                    assert character["color_name_en"]
                    assert re.fullmatch(
                        r"#[0-9A-F]{6}",
                        character["color_hex"],
                    )
        else:
            assert "character_pack_url" not in payload
        if mode in {"face", "all"}:
            assert stats["face_points"] == 478
            assert stats["face_detected_frames"] == stats["frames"]
        if mode == "all":
            assert (
                stats["render_style"]
                == "high_contrast_depth_colored_skeletons_pose_face"
            )
        if mode == "face":
            assert stats["render_style"] == "high_contrast_depth_face_points"

        report["modes"][mode] = {
            "job_id": job_id,
            "status": payload["status"],
            "result": payload["result"],
            "stats": stats,
            "output": str(output),
            "character_pack": (
                str(RESULTS / f"{mode}_人物骨架对应包.zip")
                if mode in POSE_MODES
                else None
            ),
        }
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    print(f"\nPASS: {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=MODES,
        default=list(MODES),
    )
    arguments = parser.parse_args()
    raise SystemExit(run(tuple(arguments.modes)))
