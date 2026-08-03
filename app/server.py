from __future__ import annotations

import json
import hashlib
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request, send_file, send_from_directory
from werkzeug.utils import secure_filename

from app.catalog import Catalog


ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"
DATA_DIR = ROOT / "data"
JOBS_DIR = DATA_DIR / "jobs"
PROJECTS_DIR = DATA_DIR / "projects"
TRASH_DIR = DATA_DIR / "trash"
CATALOG_PATH = DATA_DIR / "catalog.sqlite3"
MODELS_DIR = ROOT / "models"
MAX_UPLOAD_BYTES = 500 * 1024 * 1024
MAX_DURATION_SECONDS = 60.0
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
MODES = {
    "depth": "灰度深度图",
    "pose": "人体姿态骨架",
    "depth_pose": "深度 + 姿态",
    "face": "面部 478 点云",
    "all": "全部叠加",
}


app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
JOBS_DIR.mkdir(parents=True, exist_ok=True)
PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
TRASH_DIR.mkdir(parents=True, exist_ok=True)

catalog = Catalog(CATALOG_PATH)
jobs: dict[str, dict[str, Any]] = catalog.load_jobs()
job_lock = threading.RLock()
inference_lock = threading.Lock()
queue_condition = threading.Condition(job_lock)
cancel_events: dict[str, threading.Event] = {}
active_processes: dict[str, subprocess.Popen[str]] = {}
dispatcher_thread: threading.Thread | None = None
state_initialized = False
hardware_cache: dict[str, Any] = {"at": 0.0, "value": None}


def _bin(name: str) -> Path:
    suffix = ".exe" if os.name == "nt" else ""
    return ROOT / "runtime" / "ffmpeg" / "bin" / f"{name}{suffix}"


def _run_hidden(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
    """Run console utilities invisibly so Windows never flashes a terminal."""
    if os.name == "nt":
        kwargs.setdefault("creationflags", subprocess.CREATE_NO_WINDOW)
    return subprocess.run(command, **kwargs)


def _face_python() -> Path:
    if os.name == "nt":
        return ROOT / "runtime" / "venvs" / "face" / "Scripts" / "python.exe"
    return ROOT / "runtime" / "venvs" / "face" / "bin" / "python"


def _core_python() -> Path:
    if os.name == "nt":
        return ROOT / "runtime" / "venvs" / "core" / "Scripts" / "python.exe"
    return Path(sys.executable)


def _job_dir(job_id: str) -> Path:
    return JOBS_DIR / job_id


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _directory_size(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for child in path.rglob("*"):
        if child.is_file():
            try:
                total += child.stat().st_size
            except OSError:
                pass
    return total


def _legacy_video_paths(
    job_dir: Path, mode: str
) -> tuple[Path | None, Path | None]:
    videos = [
        path
        for path in job_dir.iterdir()
        if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS
    ]
    output = next(
        (
            path
            for path in videos
            if path.stem.lower().endswith(f"_{mode}")
        ),
        None,
    )
    excluded = {
        "processed_video",
        "character_index",
        "character_index_with_audio",
    }
    source = next(
        (
            path
            for path in videos
            if path != output
            and path.stem.lower() not in excluded
            and not any(
                path.stem.lower().endswith(f"_{candidate}")
                for candidate in MODES
            )
        ),
        None,
    )
    if output is None:
        fallback = job_dir / "processed_video.mp4"
        output = fallback if fallback.exists() else None
    return source, output


def migrate_legacy_jobs() -> int:
    imported = 0
    known_jobs = set(jobs)
    for child in sorted(JOBS_DIR.iterdir()):
        manifest = child / "job.json"
        if not child.is_dir() or not manifest.exists() or child.name in known_jobs:
            continue
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            mode = payload.get("mode")
            if mode not in MODES:
                continue
            source_path, output_path = _legacy_video_paths(child, mode)
            if source_path is None:
                continue
            source_hash = _sha256(source_path)
            project = catalog.find_project_by_hash(source_hash)
            if project is None:
                now = float(payload.get("created_at") or child.stat().st_mtime)
                project = {
                    "id": uuid.uuid4().hex,
                    "name": Path(payload.get("filename") or source_path.name).stem,
                    "source_filename": payload.get("filename") or source_path.name,
                    "source_path": str(source_path),
                    "source_hash": source_hash,
                    "thumbnail_path": None,
                    "duration": payload.get("duration"),
                    "created_at": now,
                    "updated_at": float(payload.get("updated_at") or now),
                    "pinned": False,
                    "deleted_at": None,
                    "notes": "",
                    "actor_names": {},
                }
                catalog.upsert_project(project)
            status = payload.get("status", "completed")
            if status in {"running", "queued"}:
                status = "interrupted"
            stats_path = child / "processed_video.stats.json"
            stats = None
            if stats_path.exists():
                try:
                    stats = json.loads(stats_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    stats = None
            pack_path = child / "人物骨架对应包.zip"
            created_at = float(payload.get("created_at") or child.stat().st_mtime)
            job = {
                **payload,
                "id": child.name,
                "project_id": project["id"],
                "status": status,
                "phase": "interrupted" if status == "interrupted" else payload.get("phase", "done"),
                "message": "服务曾中断，可以重新转换" if status == "interrupted" else payload.get("message", ""),
                "input_path": str(source_path),
                "output_path": str(output_path) if output_path else "",
                "output_paths": {mode: str(output_path)} if output_path else {},
                "job_dir": str(child),
                "character_pack_path": str(pack_path) if pack_path.exists() else None,
                "stats": stats,
                "modes": [mode],
                "queue_order": created_at,
                "created_at": created_at,
                "updated_at": float(payload.get("updated_at") or created_at),
                "is_preview": False,
            }
            jobs[job["id"]] = job
            cancel_events[job["id"]] = threading.Event()
            catalog.upsert_job(job)
            imported += 1
        except Exception as exc:
            print(f"旧任务导入失败 {child.name}: {exc}", file=sys.stderr)
    return imported


def initialize_state() -> None:
    global state_initialized
    with job_lock:
        if state_initialized:
            return
        migrate_legacy_jobs()
        for job_id, job in jobs.items():
            cancel_events.setdefault(job_id, threading.Event())
            if job.get("status") == "running":
                job["status"] = "interrupted"
                job["phase"] = "interrupted"
                job["message"] = "服务曾中断，可以重新转换"
                job["updated_at"] = time.time()
                catalog.upsert_job(job)
            if Path(job.get("job_dir", "")).exists():
                _persist(job)
        for project in catalog.list_projects(include_deleted=True):
            _write_project_manifest(project)
        state_initialized = True


def _public_job(job: dict[str, Any]) -> dict[str, Any]:
    data = {
        key: value
        for key, value in job.items()
        if key not in {
            "input_path",
            "output_path",
            "output_paths",
            "job_dir",
            "character_pack_path",
            "face_cache_path",
        }
    }
    if job.get("started_at") and job.get("status") == "running":
        data["elapsed_seconds"] = max(0, time.time() - job["started_at"])
        progress = float(job.get("progress") or 0)
        if 1 < progress < 100:
            data["eta_seconds"] = round(
                data["elapsed_seconds"] * (100 - progress) / progress
            )
    elif job.get("elapsed_seconds") is not None:
        data["elapsed_seconds"] = job["elapsed_seconds"]
    if job.get("status") == "completed":
        output_paths = job.get("output_paths") or {
            job.get("mode", "output"): job.get("output_path")
        }
        available = {
            mode: path
            for mode, path in output_paths.items()
            if path and Path(path).exists()
        }
        data["outputs"] = {
            mode: {
                "mode": mode,
                "mode_label": MODES.get(mode, mode),
                "download_url": f"/api/jobs/{job['id']}/download?mode={mode}",
                "media_url": f"/api/jobs/{job['id']}/media?mode={mode}",
            }
            for mode in available
        }
        if len(available) == 1:
            data["download_url"] = f"/api/jobs/{job['id']}/download"
        pack_path = job.get("character_pack_path")
        if pack_path and Path(pack_path).exists():
            data["character_pack_url"] = (
                f"/api/jobs/{job['id']}/character-pack"
            )
    return data


def _persist(job: dict[str, Any]) -> None:
    path = Path(job["job_dir"]) / "job.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(job, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp.replace(path)
    catalog.upsert_job(job)
    project = catalog.get_project(job["project_id"])
    if project is not None:
        project["updated_at"] = max(
            float(project["updated_at"]), float(job["updated_at"])
        )
        if job.get("duration") and not project.get("duration"):
            project["duration"] = job["duration"]
        catalog.upsert_project(project)
        _write_project_manifest(project)


def _write_project_manifest(project: dict[str, Any]) -> None:
    project_root = PROJECTS_DIR / project["id"]
    if not project_root.exists():
        return
    path = project_root / "project.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(project, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temp.replace(path)


def update_job(job_id: str, **changes: Any) -> None:
    with job_lock:
        job = jobs[job_id]
        job.update(changes)
        job["updated_at"] = time.time()
        _persist(job)
        if job.get("status") == "queued":
            queue_condition.notify_all()


def _probe(path: Path) -> dict[str, Any]:
    ffprobe = _bin("ffprobe")
    result = _run_hidden(
        [
            str(ffprobe),
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=index,codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate",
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


def _run_worker(
    job_id: str,
    command: list[str],
    phase: str,
    label: str,
    start_progress: float,
    end_progress: float,
) -> None:
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
        creationflags=creationflags,
    )
    active_processes[job_id] = process
    log_path = Path(jobs[job_id]["job_dir"]) / f"{phase}.log"
    try:
        with log_path.open("w", encoding="utf-8") as log:
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                log.flush()
                if cancel_events[job_id].is_set():
                    process.terminate()
                    raise RuntimeError("任务已取消")
                if line.startswith("PROGRESS "):
                    try:
                        payload = json.loads(line[9:])
                        ratio = max(0.0, min(1.0, float(payload["ratio"])))
                        progress = start_progress + (end_progress - start_progress) * ratio
                        message = payload.get("message") or label
                        update_job(
                            job_id,
                            phase=phase,
                            progress=round(progress, 1),
                            message=message,
                        )
                    except (KeyError, ValueError, json.JSONDecodeError):
                        pass
        code = process.wait()
        if code != 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError(f"{label}失败（退出码 {code}）\n{tail}")
    finally:
        active_processes.pop(job_id, None)


def _mux_audio(input_path: Path, video_path: Path, output_path: Path) -> None:
    ffmpeg = _bin("ffmpeg")
    base = [
        str(ffmpeg),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "copy",
        "-movflags",
        "+faststart",
        "-shortest",
    ]
    copy_audio = _run_hidden(
        base + ["-c:a", "copy", str(output_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if copy_audio.returncode == 0:
        return
    transcode_audio = _run_hidden(
        base + ["-c:a", "aac", "-b:a", "192k", str(output_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if transcode_audio.returncode != 0:
        raise RuntimeError(
            "原声合成失败："
            + (transcode_audio.stderr or copy_audio.stderr)[-2000:]
        )


def _make_preview_clip(input_path: Path, output_path: Path, start_seconds: float) -> None:
    command = [
        str(_bin("ffmpeg")),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        str(max(0.0, start_seconds)),
        "-i",
        str(input_path),
        "-t",
        "2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    result = _run_hidden(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError("2 秒预览生成失败：" + result.stderr[-2000:])


def _process_job(job_id: str) -> None:
    job = jobs[job_id]
    source_path = Path(job["input_path"])
    job_dir = Path(job["job_dir"])
    modes = list(job.get("modes") or [job.get("mode", "all")])
    output_paths = {
        mode: Path(path)
        for mode, path in (job.get("output_paths") or {
            modes[0]: job["output_path"]
        }).items()
    }
    video_only_paths = {
        mode: job_dir / f"processed_{mode}.mp4" for mode in modes
    }
    input_path = source_path
    face_cache = job_dir / "face_landmarks.jsonl.gz"
    character_dir = job_dir / "character_assets"
    character_index_video = job_dir / "character_index.mp4"

    try:
        update_job(
            job_id,
            status="running",
            phase="inspect",
            progress=max(2, float(job.get("progress", 0))),
            message="正在检查视频",
            started_at=job.get("started_at") or time.time(),
        )
        with inference_lock:
            if cancel_events[job_id].is_set():
                raise RuntimeError("任务已取消")

            if job.get("is_preview"):
                update_job(
                    job_id,
                    phase="preview",
                    progress=3,
                    message="正在截取 2 秒测试片段",
                )
                input_path = job_dir / "preview_source.mp4"
                _make_preview_clip(
                    source_path,
                    input_path,
                    float(job.get("preview_start") or 0),
                )

            metadata = _probe(input_path)
            duration = float(metadata.get("format", {}).get("duration") or 0)
            video_streams = [
                stream
                for stream in metadata.get("streams", [])
                if stream.get("codec_type") == "video"
            ]
            if not video_streams:
                raise RuntimeError("上传文件中没有可识别的视频轨道")
            if duration <= 0:
                raise RuntimeError("无法读取视频时长")
            if duration > MAX_DURATION_SECONDS + 0.01:
                raise RuntimeError(
                    f"视频时长 {duration:.1f} 秒，超过 {MAX_DURATION_SECONDS:.0f} 秒限制"
                )
            update_job(
                job_id,
                status="running",
                phase="inspect",
                progress=4,
                message="视频检查完成",
                duration=round(duration, 3),
            )

            # Face landmarks plus ArcFace anchors are also needed for stable
            # multi-person pose identity, even when the face cloud is not rendered.
            needs_face = any(mode in {"face", "all", "pose", "depth_pose"} for mode in modes)
            if needs_face:
                _run_worker(
                    job_id,
                    [
                        str(_face_python()),
                        str(ROOT / "app" / "worker_face.py"),
                        "--input",
                        str(input_path),
                        "--output",
                        str(face_cache),
                        "--model",
                        str(MODELS_DIR / "face" / "face_landmarker.task"),
                        "--identity-root",
                        str(MODELS_DIR / "face_reid"),
                    ],
                    "face",
                    "面部捕捉",
                    5,
                    32,
                )

            # MediaPipe 子进程已完全退出后，才允许加载 PyTorch/MPS。
            batch_config = job_dir / "batch_config.json"
            batch_config.write_text(
                json.dumps(
                    {
                        "outputs": {
                            mode: str(video_only_paths[mode]) for mode in modes
                        }
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            _run_worker(
                job_id,
                [
                    str(_core_python()),
                    str(ROOT / "app" / "worker_core.py"),
                    "--input",
                    str(input_path),
                    "--batch-config",
                    str(batch_config),
                    "--models",
                    str(MODELS_DIR),
                    "--ffmpeg",
                    str(_bin("ffmpeg")),
                    "--face-cache",
                    str(face_cache),
                    "--character-dir",
                    str(character_dir),
                    "--index-output",
                    str(character_index_video),
                    "--identity-overrides",
                    str(PROJECTS_DIR / job["project_id"] / "identity_corrections.json"),
                ],
                "inference",
                "画面推理与渲染",
                33 if needs_face else 8,
                90,
            )

            if cancel_events[job_id].is_set():
                raise RuntimeError("任务已取消")
            update_job(
                job_id,
                phase="audio",
                progress=93,
                message="正在恢复原声",
            )
            for index, mode in enumerate(modes):
                _mux_audio(
                    input_path,
                    video_only_paths[mode],
                    output_paths[mode],
                )
                update_job(
                    job_id,
                    progress=round(93 + 3 * ((index + 1) / len(modes)), 1),
                    message=f"正在封装 {MODES[mode]} 原声",
                )
            character_pack_path = None
            if character_index_video.exists() and character_dir.exists():
                character_index_with_audio = (
                    job_dir / "character_index_with_audio.mp4"
                )
                _mux_audio(
                    input_path,
                    character_index_video,
                    character_index_with_audio,
                )
                pack_root = job_dir / "人物骨架对应包"
                pack_root.mkdir(exist_ok=True)
                shutil.copy2(
                    character_index_with_audio,
                    pack_root / "人物骨架颜色索引视频.mp4",
                )
                for asset in character_dir.iterdir():
                    if asset.is_file():
                        shutil.copy2(asset, pack_root / asset.name)
                guide = (
                    "Seedance 2.0 人物骨架对应说明\n"
                    "==============================\n\n"
                    "人物骨架颜色索引视频中，同一人物的动态骨架始终使用同一种颜色。\n"
                    "黄色人物_全身.jpg / 黄色人物_脸部.jpg 等文件"
                    "是对应颜色人物的自动精选参考截图。\n"
                    "character_map.json 记录颜色名称、颜色值、出现时间和轨迹范围。\n\n"
                    "提示词示例：\n"
                    "“参考人物图片替换骨架颜色索引视频中的黄色骨架人物；"
                    "另一张参考人物图片替换紫色人物，"
                    "保持各自运动轨迹、站位和遮挡关系。”\n\n"
                    "若人物完全离场较久、发生硬切镜头或严重遮挡，系统会优先分配新颜色，"
                    "避免把两个不同人物错误合并。\n"
                )
                (pack_root / "Seedance人物骨架对应说明.txt").write_text(
                    guide, encoding="utf-8"
                )
                archive_base = job_dir / "人物骨架对应包"
                character_pack_path = shutil.make_archive(
                    str(archive_base), "zip", root_dir=pack_root
                )
            results: dict[str, Any] = {}
            stats_by_mode: dict[str, Any] = {}
            for mode in modes:
                result_probe = _probe(output_paths[mode])
                streams = result_probe.get("streams", [])
                results[mode] = {
                    "duration": result_probe.get("format", {}).get("duration"),
                    "has_audio": any(
                        stream.get("codec_type") == "audio" for stream in streams
                    ),
                    "video_codec": next(
                        (
                            stream.get("codec_name")
                            for stream in streams
                            if stream.get("codec_type") == "video"
                        ),
                        None,
                    ),
                }
                stats_path = video_only_paths[mode].with_suffix(".stats.json")
                if stats_path.exists():
                    stats_by_mode[mode] = json.loads(
                        stats_path.read_text(encoding="utf-8")
                    )
            quality_warnings: list[str] = []
            pose_stats = next(
                (stats_by_mode[m] for m in ("all", "depth_pose", "pose") if m in stats_by_mode),
                None,
            )
            face_stats = next(
                (stats_by_mode[m] for m in ("all", "face") if m in stats_by_mode),
                None,
            )
            if pose_stats is not None:
                if not pose_stats.get("max_people"):
                    quality_warnings.append("未检测到清晰的人体骨架")
                elif (pose_stats.get("pose_detection_coverage") or 0) < 0.5:
                    quality_warnings.append("人体骨架覆盖率偏低，建议检查遮挡或画面清晰度")
                raw_tracks = int(pose_stats.get("raw_tracks_created") or 0)
                max_people = int(pose_stats.get("max_people") or 0)
                if max_people and raw_tracks > max(10, max_people * 2):
                    quality_warnings.append(
                        "人物轨迹变化较多，请先预览检查多人交叉处的骨架颜色"
                    )
                for warning in pose_stats.get("identity_stability_warnings") or []:
                    if warning not in quality_warnings:
                        quality_warnings.append(str(warning))
            if face_stats is not None and (face_stats.get("face_detection_coverage") or 0) < 0.35:
                quality_warnings.append("面部点云覆盖率偏低，建议使用脸部更清晰的素材")
            update_job(
                job_id,
                status="completed",
                phase="done",
                progress=100,
                message="转换完成，可以下载",
                completed_at=time.time(),
                elapsed_seconds=max(0, time.time() - jobs[job_id]["started_at"]),
                results=results,
                result=results[modes[0]],
                stats_by_mode=stats_by_mode,
                stats=stats_by_mode.get(modes[0], {}),
                quality_warnings=quality_warnings,
                character_pack_path=character_pack_path,
            )
    except Exception as exc:
        cancelled = cancel_events[job_id].is_set() or str(exc) == "任务已取消"
        update_job(
            job_id,
            status="cancelled" if cancelled else "failed",
            phase="cancelled" if cancelled else "error",
            message="任务已取消" if cancelled else str(exc),
        )


def _next_queued_job() -> str | None:
    candidates = [
        job
        for job in jobs.values()
        if job.get("status") == "queued"
        and not (catalog.get_project(job["project_id"]) or {}).get("deleted_at")
    ]
    if not candidates:
        return None
    candidates.sort(
        key=lambda item: (
            float(item.get("queue_order", item["created_at"])),
            float(item["created_at"]),
        )
    )
    return candidates[0]["id"]


def _dispatcher_loop() -> None:
    while True:
        with queue_condition:
            job_id = _next_queued_job()
            if job_id is None:
                queue_condition.wait(timeout=1.0)
                continue
            job = jobs[job_id]
            job["status"] = "running"
            job["phase"] = "starting"
            job["message"] = "正在启动本地推理"
            job["started_at"] = time.time()
            job["updated_at"] = time.time()
            _persist(job)
        _process_job(job_id)


def start_dispatcher() -> None:
    global dispatcher_thread
    if os.environ.get("DVC_DISABLE_DISPATCHER") == "1":
        return
    with job_lock:
        if dispatcher_thread is not None and dispatcher_thread.is_alive():
            return
        dispatcher_thread = threading.Thread(
            target=_dispatcher_loop,
            name="depth-video-queue",
            daemon=True,
        )
        dispatcher_thread.start()


@app.before_request
def _prepare_state() -> None:
    initialize_state()
    start_dispatcher()


@app.get("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


@app.get("/assets/<path:filename>")
def assets(filename: str):
    return send_from_directory(WEB_DIR / "assets", filename)


@app.get("/api/health")
def health():
    ffmpeg = _bin("ffmpeg")
    ffprobe = _bin("ffprobe")
    model_status = {
        "depth": (MODELS_DIR / "depth-anything-v2-small" / "model.safetensors").exists(),
        "pose": any((MODELS_DIR / "torch").rglob("keypointrcnn*.pth")),
        "face": (MODELS_DIR / "face" / "face_landmarker.task").exists(),
        "reid": (MODELS_DIR / "reid" / "osnet_x0_25_msmt17.pth").exists(),
        "face_identity": (MODELS_DIR / "face_reid" / "models" / "buffalo_sc" / "w600k_mbf.onnx").exists(),
    }
    return jsonify(
        {
            "app": "depth-video-converter",
            "ok": ffmpeg.exists()
            and ffprobe.exists()
            and _face_python().exists()
            and all(model_status.values()),
            "platform": sys.platform,
            "python": sys.version.split()[0],
            "ffmpeg": ffmpeg.exists(),
            "face_python": _face_python().exists(),
            "models": model_status,
            "accelerator": _accelerator_status(),
            "queue": {
                "running": sum(job.get("status") == "running" for job in jobs.values()),
                "waiting": sum(job.get("status") == "queued" for job in jobs.values()),
            },
            "limits": {
                "max_duration_seconds": MAX_DURATION_SECONDS,
                "max_upload_mb": MAX_UPLOAD_BYTES // 1024 // 1024,
            },
        }
    )


def _accelerator_status() -> dict[str, Any]:
    now = time.time()
    if hardware_cache["value"] is not None and now - hardware_cache["at"] < 5:
        return hardware_cache["value"]
    value: dict[str, Any] = {"type": "cpu", "name": "CPU", "memory": None}
    if sys.platform == "darwin":
        value = {"type": "mps", "name": "Apple Silicon / MPS", "memory": None}
    elif sys.platform == "win32":
        executable = shutil.which("nvidia-smi")
        if executable:
            result = _run_hidden(
                [
                    executable,
                    "--query-gpu=name,memory.total,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=4,
            )
            if result.returncode == 0 and result.stdout.strip():
                name, total, used = [part.strip() for part in result.stdout.splitlines()[0].split(",")]
                value = {
                    "type": "cuda",
                    "name": name,
                    "memory": {"total_mb": int(total), "used_mb": int(used)},
                }
    hardware_cache.update({"at": now, "value": value})
    return value


def _make_thumbnail(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    _run_hidden(
        [
            str(_bin("ffmpeg")),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            "0.5",
            "-i",
            str(source),
            "-frames:v",
            "1",
            "-vf",
            "scale=480:-2",
            str(destination),
        ],
        capture_output=True,
        timeout=30,
        check=False,
    )


def _parse_modes(values: Any) -> list[str]:
    if isinstance(values, str):
        try:
            parsed = json.loads(values)
            values = parsed if isinstance(parsed, list) else [values]
        except json.JSONDecodeError:
            values = [item for item in values.split(",") if item]
    if not isinstance(values, list):
        values = [values]
    result = []
    for value in values:
        if value in MODES and value not in result:
            result.append(value)
    if not result:
        raise ValueError("请选择至少一个转换模式")
    return result


def _create_project(upload, name: str | None = None) -> dict[str, Any]:
    extension = Path(upload.filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError(f"不支持 {extension or '未知'} 格式")
    now = time.time()
    project_id = uuid.uuid4().hex
    project_dir = PROJECTS_DIR / project_id
    source_dir = project_dir / "source"
    source_dir.mkdir(parents=True)
    safe_stem = secure_filename(Path(upload.filename).stem) or "input"
    source_path = source_dir / f"{safe_stem}{extension}"
    upload.save(source_path)
    thumbnail_path = project_dir / "thumbnail.jpg"
    _make_thumbnail(source_path, thumbnail_path)
    project = {
        "id": project_id,
        "name": (name or Path(upload.filename).stem).strip() or "未命名项目",
        "source_filename": upload.filename,
        "source_path": str(source_path),
        "source_hash": _sha256(source_path),
        "thumbnail_path": str(thumbnail_path) if thumbnail_path.exists() else None,
        "duration": None,
        "created_at": now,
        "updated_at": now,
        "pinned": False,
        "deleted_at": None,
        "notes": "",
        "actor_names": {},
    }
    catalog.upsert_project(project)
    _write_project_manifest(project)
    return project


def _create_project_job(
    project: dict[str, Any],
    modes: list[str],
    *,
    is_preview: bool = False,
    preview_start: float = 0.0,
) -> dict[str, Any]:
    now = time.time()
    job_id = uuid.uuid4().hex
    job_dir = PROJECTS_DIR / project["id"] / "jobs" / job_id
    job_dir.mkdir(parents=True)
    safe_stem = secure_filename(Path(project["source_filename"]).stem) or "input"
    suffix = "preview" if is_preview else "output"
    output_paths = {
        mode: str(job_dir / f"{safe_stem}_{mode}_{suffix}.mp4")
        for mode in modes
    }
    primary_mode = modes[0]
    job = {
        "id": job_id,
        "project_id": project["id"],
        "mode": primary_mode if len(modes) == 1 else "multi",
        "modes": modes,
        "mode_label": " + ".join(MODES[mode] for mode in modes),
        "filename": project["source_filename"],
        "status": "queued",
        "phase": "queue",
        "progress": 1,
        "message": "等待本地推理资源",
        "created_at": now,
        "updated_at": now,
        "queue_order": now,
        "input_path": project["source_path"],
        "output_path": output_paths[primary_mode],
        "output_paths": output_paths,
        "job_dir": str(job_dir),
        "character_pack_path": None,
        "is_preview": is_preview,
        "preview_start": max(0.0, float(preview_start)),
        "preview_duration": 2.0 if is_preview else None,
    }
    with queue_condition:
        jobs[job_id] = job
        cancel_events[job_id] = threading.Event()
        _persist(job)
        queue_condition.notify_all()
    return job


def _project_payload(project: dict[str, Any]) -> dict[str, Any]:
    project_jobs = [
        _public_job(job)
        for job in sorted(
            (
                item
                for item in jobs.values()
                if item.get("project_id") == project["id"]
            ),
            key=lambda item: item["created_at"],
            reverse=True,
        )
    ]
    statuses = [item["status"] for item in project_jobs]
    if "running" in statuses:
        status = "running"
    elif "queued" in statuses:
        status = "queued"
    elif "failed" in statuses:
        status = "failed"
    elif "interrupted" in statuses:
        status = "interrupted"
    elif statuses and all(value == "completed" for value in statuses):
        status = "completed"
    else:
        status = "idle"
    paths = {
        Path(job["job_dir"])
        for job in jobs.values()
        if job.get("project_id") == project["id"] and job.get("job_dir")
    }
    project_root = PROJECTS_DIR / project["id"]
    if project_root.exists():
        size_bytes = _directory_size(project_root)
        paths = {
            path
            for path in paths
            if path != project_root and project_root not in path.parents
        }
        size_bytes += sum(_directory_size(path) for path in paths)
    else:
        size_bytes = sum(_directory_size(path) for path in paths)
    payload = {
        **project,
        "status": status,
        "size_bytes": size_bytes,
        "job_count": len(project_jobs),
        "output_count": sum(
            len(item.get("outputs", {}))
            for item in project_jobs
            if item["status"] == "completed"
        ),
        "jobs": project_jobs,
        "source_url": f"/api/projects/{project['id']}/source",
    }
    if project.get("thumbnail_path") and Path(project["thumbnail_path"]).exists():
        payload["thumbnail_url"] = f"/api/projects/{project['id']}/thumbnail"
    return payload


@app.post("/api/projects")
def create_project():
    uploads = request.files.getlist("files") or request.files.getlist("file")
    if not uploads or not any(upload.filename for upload in uploads):
        return jsonify({"error": "请选择至少一个视频文件"}), 400
    try:
        modes = _parse_modes(request.form.get("modes") or request.form.get("mode"))
        project_name = request.form.get("name")
        created = []
        for upload in uploads:
            if not upload.filename:
                continue
            project = _create_project(upload, project_name if len(uploads) == 1 else None)
            job = _create_project_job(project, modes)
            created.append({"project": _project_payload(project), "job": _public_job(job)})
        return jsonify({"items": created}), 202
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/api/projects")
def list_projects():
    include_deleted = request.args.get("deleted") == "1"
    query = request.args.get("q", "").strip()
    return jsonify(
        {"items": [_project_payload(item) for item in catalog.list_projects(
            include_deleted=include_deleted, query=query
        )]}
    )


@app.get("/api/projects/<project_id>")
def get_project(project_id: str):
    project = catalog.get_project(project_id)
    if project is None:
        return jsonify({"error": "项目不存在"}), 404
    return jsonify(_project_payload(project))


@app.patch("/api/projects/<project_id>")
def patch_project(project_id: str):
    body = request.get_json(silent=True) or {}
    changes = {
        key: body[key]
        for key in ("name", "pinned", "notes", "actor_names")
        if key in body
    }
    try:
        project = catalog.patch_project(project_id, **changes)
    except KeyError:
        return jsonify({"error": "项目不存在"}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    _write_project_manifest(project)
    return jsonify(_project_payload(project))


@app.delete("/api/projects/<project_id>")
def delete_project(project_id: str):
    project = catalog.get_project(project_id)
    if project is None:
        return jsonify({"error": "项目不存在"}), 404
    if project.get("pinned"):
        return jsonify({"error": "固定项目不能删除，请先取消固定"}), 409
    if request.args.get("permanent") == "1":
        delete_paths: set[Path] = set()
        for job in list(jobs.values()):
            if job.get("project_id") == project_id:
                if job.get("status") == "running":
                    return jsonify({"error": "运行中的项目不能永久删除"}), 409
                delete_paths.add(Path(job["job_dir"]))
                jobs.pop(job["id"], None)
                cancel_events.pop(job["id"], None)
        project_root = PROJECTS_DIR / project_id
        delete_paths.add(project_root)
        for path in sorted(delete_paths, key=lambda value: len(value.parts), reverse=True):
            resolved = path.resolve()
            allowed = (
                PROJECTS_DIR.resolve() in resolved.parents
                or JOBS_DIR.resolve() in resolved.parents
                or resolved in {PROJECTS_DIR.resolve(), JOBS_DIR.resolve()}
            )
            if allowed and resolved.exists():
                shutil.rmtree(resolved)
        catalog.hard_delete_project(project_id)
        return ("", 204)
    project = catalog.patch_project(project_id, deleted_at=time.time())
    _write_project_manifest(project)
    return jsonify(_project_payload(project))


@app.post("/api/projects/<project_id>/restore")
def restore_project(project_id: str):
    try:
        project = catalog.patch_project(project_id, deleted_at=None)
    except KeyError:
        return jsonify({"error": "项目不存在"}), 404
    _write_project_manifest(project)
    return jsonify(_project_payload(project))


@app.post("/api/projects/<project_id>/jobs")
def create_project_task(project_id: str):
    project = catalog.get_project(project_id)
    if project is None or project.get("deleted_at"):
        return jsonify({"error": "项目不存在"}), 404
    try:
        modes = _parse_modes((request.get_json(silent=True) or {}).get("modes"))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    job = _create_project_job(project, modes)
    return jsonify(_public_job(job)), 202


@app.post("/api/projects/<project_id>/preview")
def create_preview(project_id: str):
    project = catalog.get_project(project_id)
    if project is None or project.get("deleted_at"):
        return jsonify({"error": "项目不存在"}), 404
    body = request.get_json(silent=True) or {}
    try:
        modes = _parse_modes([body.get("mode")])
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    job = _create_project_job(
        project,
        modes,
        is_preview=True,
        preview_start=float(body.get("start_seconds", 0)),
    )
    return jsonify(_public_job(job)), 202


@app.get("/api/projects/<project_id>/identity-review")
def project_identity_review(project_id: str):
    project = catalog.get_project(project_id)
    if project is None or project.get("deleted_at"):
        return jsonify({"error": "项目不存在"}), 404
    candidates = [
        item for item in jobs.values()
        if item.get("project_id") == project_id and item.get("status") == "completed"
    ]
    candidates.sort(key=lambda item: float(item.get("completed_at") or 0), reverse=True)
    payload: dict[str, Any] = {"review_segments": [], "tracks": [], "corrections": []}
    if candidates:
        review = Path(candidates[0]["job_dir"]) / "character_assets" / "identity_review.json"
        if review.exists():
            try:
                payload = json.loads(review.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
    correction_path = PROJECTS_DIR / project_id / "identity_corrections.json"
    if correction_path.exists():
        try:
            payload["corrections"] = json.loads(correction_path.read_text(encoding="utf-8")).get("corrections", [])
        except (OSError, json.JSONDecodeError):
            pass
    return jsonify(payload)


@app.post("/api/projects/<project_id>/identity-review/corrections")
def save_identity_corrections(project_id: str):
    project = catalog.get_project(project_id)
    if project is None or project.get("deleted_at"):
        return jsonify({"error": "项目不存在"}), 404
    body = request.get_json(silent=True) or {}
    corrections = body.get("corrections")
    if not isinstance(corrections, list):
        return jsonify({"error": "修正内容格式无效"}), 400
    clean = []
    for item in corrections[:64]:
        try:
            track_id = int(item["track_id"])
            color_index = int(item["color_index"])
        except (KeyError, TypeError, ValueError):
            continue
        if track_id < 1 or not 0 <= color_index < 16:
            continue
        clean.append({"track_id": track_id, "color_index": color_index})
    path = PROJECTS_DIR / project_id / "identity_corrections.json"
    path.write_text(json.dumps({"corrections": clean}, ensure_ascii=False, indent=2), encoding="utf-8")
    return jsonify({"corrections": clean})


@app.post("/api/projects/<project_id>/identity-review/rerender")
def rerender_identity_review(project_id: str):
    project = catalog.get_project(project_id)
    if project is None or project.get("deleted_at"):
        return jsonify({"error": "项目不存在"}), 404
    body = request.get_json(silent=True) or {}
    modes = _parse_modes(body.get("modes") or ["all"])
    job = _create_project_job(project, modes)
    return jsonify(_public_job(job)), 202


@app.get("/api/projects/<project_id>/source")
def project_source(project_id: str):
    project = catalog.get_project(project_id)
    if project is None or not Path(project["source_path"]).exists():
        return jsonify({"error": "源视频不存在"}), 404
    return send_file(Path(project["source_path"]), conditional=True)


@app.get("/api/projects/<project_id>/thumbnail")
def project_thumbnail(project_id: str):
    project = catalog.get_project(project_id)
    path = Path(project.get("thumbnail_path") or "") if project else None
    if path is None or not path.exists():
        return jsonify({"error": "缩略图不存在"}), 404
    return send_file(path, conditional=True)


@app.post("/api/projects/<project_id>/open-folder")
def open_project_folder(project_id: str):
    project = catalog.get_project(project_id)
    if project is None:
        return jsonify({"error": "项目不存在"}), 404
    path = PROJECTS_DIR / project_id
    if not path.exists():
        path = Path(project["source_path"]).parent
    if os.name == "nt":
        os.startfile(str(path))
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])
    return jsonify({"ok": True})


@app.get("/api/storage")
def storage_status():
    usage = shutil.disk_usage(DATA_DIR)
    active = catalog.list_projects()
    deleted = [item for item in catalog.list_projects(include_deleted=True) if item.get("deleted_at")]
    return jsonify({
        "total_bytes": usage.total,
        "free_bytes": usage.free,
        "used_by_projects_bytes": _directory_size(DATA_DIR),
        "project_count": len(active),
        "trash_count": len(deleted),
    })


@app.post("/api/jobs")
def create_job():
    upload = request.files.get("file")
    mode = request.form.get("mode", "")
    if upload is None or not upload.filename:
        return jsonify({"error": "请选择一个视频文件"}), 400
    try:
        modes = _parse_modes([mode])
        project = _create_project(upload)
        job = _create_project_job(project, modes)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(_public_job(job)), 202


@app.get("/api/jobs")
def list_jobs():
    status_filter = request.args.get("status")
    project_filter = request.args.get("project_id")
    ordered = sorted(jobs.values(), key=lambda item: item["created_at"], reverse=True)
    queued = sorted(
        (item for item in jobs.values() if item.get("status") == "queued"),
        key=lambda item: item.get("queue_order", item["created_at"]),
    )
    queue_positions = {item["id"]: index + 1 for index, item in enumerate(queued)}
    items = []
    for job in ordered:
        if status_filter and job.get("status") != status_filter:
            continue
        if project_filter and job.get("project_id") != project_filter:
            continue
        payload = _public_job(job)
        payload["queue_position"] = queue_positions.get(job["id"])
        items.append(payload)
    return jsonify({"items": items})


@app.get("/api/jobs/<job_id>")
def get_job(job_id: str):
    with job_lock:
        job = jobs.get(job_id)
        if job is None:
            return jsonify({"error": "任务不存在"}), 404
        payload = _public_job(job)
        queued = sorted(
            (item for item in jobs.values() if item.get("status") == "queued"),
            key=lambda item: item.get("queue_order", item["created_at"]),
        )
        payload["queue_position"] = next(
            (index + 1 for index, item in enumerate(queued) if item["id"] == job_id),
            None,
        )
        return jsonify(payload)


@app.post("/api/jobs/<job_id>/cancel")
def cancel_job(job_id: str):
    with job_lock:
        if job_id not in jobs:
            return jsonify({"error": "任务不存在"}), 404
        if jobs[job_id]["status"] in {"completed", "failed", "cancelled", "interrupted"}:
            return jsonify(_public_job(jobs[job_id]))
        cancel_events[job_id].set()
        process = active_processes.get(job_id)
        if process is not None:
            process.terminate()
        update_job(job_id, message="正在取消")
        return jsonify(_public_job(jobs[job_id]))


@app.post("/api/jobs/<job_id>/retry")
def retry_job(job_id: str):
    with queue_condition:
        job = jobs.get(job_id)
        if job is None:
            return jsonify({"error": "任务不存在"}), 404
        if job.get("status") not in {"failed", "cancelled", "interrupted"}:
            return jsonify({"error": "只有失败、取消或中断的任务可以重试"}), 409
        cancel_events[job_id] = threading.Event()
        job.update({
            "status": "queued",
            "phase": "queue",
            "progress": 1,
            "message": "等待本地推理资源",
            "queue_order": time.time(),
            "started_at": None,
            "updated_at": time.time(),
        })
        _persist(job)
        queue_condition.notify_all()
        return jsonify(_public_job(job)), 202


@app.post("/api/jobs/<job_id>/move")
def move_job(job_id: str):
    direction = (request.get_json(silent=True) or {}).get("direction")
    if direction not in {"up", "down"}:
        return jsonify({"error": "direction 必须是 up 或 down"}), 400
    with queue_condition:
        ordered = sorted(
            (item for item in jobs.values() if item.get("status") == "queued"),
            key=lambda item: item.get("queue_order", item["created_at"]),
        )
        index = next((i for i, item in enumerate(ordered) if item["id"] == job_id), None)
        if index is None:
            return jsonify({"error": "任务不在等待队列中"}), 409
        other_index = index - 1 if direction == "up" else index + 1
        if 0 <= other_index < len(ordered):
            current, other = ordered[index], ordered[other_index]
            current_order = current.get("queue_order", current["created_at"])
            current["queue_order"] = other.get("queue_order", other["created_at"])
            other["queue_order"] = current_order
            current["updated_at"] = other["updated_at"] = time.time()
            _persist(current)
            _persist(other)
        queue_condition.notify_all()
        return jsonify({"ok": True})


@app.get("/api/jobs/<job_id>/download")
def download_job(job_id: str):
    with job_lock:
        job = jobs.get(job_id)
        if job is None:
            return jsonify({"error": "任务不存在"}), 404
        if job["status"] != "completed":
            return jsonify({"error": "任务尚未完成"}), 409
        mode = request.args.get("mode")
        output_paths = job.get("output_paths") or {
            job.get("mode", "output"): job.get("output_path")
        }
        if mode is None:
            if len(output_paths) != 1:
                return jsonify({"error": "此任务有多个成片，请指定 mode"}), 400
            mode = next(iter(output_paths))
        output_value = output_paths.get(mode)
        if not output_value or not Path(output_value).exists():
            return jsonify({"error": "成片不存在"}), 404
        output_path = Path(output_value)
    return send_file(
        output_path,
        as_attachment=True,
        download_name=output_path.name,
        mimetype="video/mp4",
    )


@app.get("/api/jobs/<job_id>/media")
def stream_job(job_id: str):
    with job_lock:
        job = jobs.get(job_id)
        if job is None:
            return jsonify({"error": "任务不存在"}), 404
        mode = request.args.get("mode")
        output_paths = job.get("output_paths") or {
            job.get("mode", "output"): job.get("output_path")
        }
        if mode is None and len(output_paths) == 1:
            mode = next(iter(output_paths))
        output_value = output_paths.get(mode or "")
        if job.get("status") != "completed" or not output_value:
            return jsonify({"error": "成片尚不可播放"}), 409
        output_path = Path(output_value)
        if not output_path.exists():
            return jsonify({"error": "成片不存在"}), 404
    return send_file(output_path, mimetype="video/mp4", conditional=True)


@app.get("/api/projects/<project_id>/bundle")
def download_project_bundle(project_id: str):
    project = catalog.get_project(project_id)
    if project is None:
        return jsonify({"error": "项目不存在"}), 404
    project_root = PROJECTS_DIR / project_id
    bundle = project_root / f"{secure_filename(project['name']) or 'project'}_全部成片.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        manifest = project_root / "project.json"
        if manifest.exists():
            archive.write(manifest, "project.json")
        for job in jobs.values():
            if job.get("project_id") != project_id or job.get("status") != "completed":
                continue
            prefix = (
                time.strftime("%Y%m%d-%H%M%S", time.localtime(job.get("created_at") or 0))
                + f"_{job['id'][:8]}"
            )
            for mode, value in (job.get("output_paths") or {}).items():
                path = Path(value)
                if path.exists():
                    archive.write(path, f"{prefix}/{MODES.get(mode, mode)}.mp4")
            pack = Path(job.get("character_pack_path") or "")
            if pack.is_file():
                archive.write(pack, f"{prefix}/人物骨架对应包.zip")
    return send_file(bundle, as_attachment=True, download_name=bundle.name)


@app.get("/api/jobs/<job_id>/character-pack")
def download_character_pack(job_id: str):
    with job_lock:
        job = jobs.get(job_id)
        if job is None:
            return jsonify({"error": "任务不存在"}), 404
        pack_path_value = job.get("character_pack_path")
        if not pack_path_value or not Path(pack_path_value).exists():
            return jsonify({"error": "此模式没有生成人物骨架对应包"}), 404
        pack_path = Path(pack_path_value)
    return send_file(
        pack_path,
        as_attachment=True,
        download_name="人物骨架对应包.zip",
        mimetype="application/zip",
    )


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "文件超过 500MB 上传限制"}), 413


def cleanup_expired_trash(max_age_days: int = 7) -> None:
    cutoff = time.time() - max_age_days * 86400
    for project in catalog.list_projects(include_deleted=True):
        deleted_at = project.get("deleted_at")
        if not deleted_at or deleted_at >= cutoff or project.get("pinned"):
            continue
        project_id = project["id"]
        project_jobs = [
            item for item in jobs.values() if item.get("project_id") == project_id
        ]
        if any(item.get("status") == "running" for item in project_jobs):
            continue
        roots = [PROJECTS_DIR.resolve(), JOBS_DIR.resolve()]
        paths = {PROJECTS_DIR / project_id}
        paths.update(Path(item["job_dir"]) for item in project_jobs if item.get("job_dir"))
        for path in paths:
            try:
                resolved = path.resolve()
                if any(resolved == root or root in resolved.parents for root in roots):
                    if resolved.exists() and resolved not in roots:
                        shutil.rmtree(resolved)
            except OSError:
                pass
        for item in project_jobs:
            jobs.pop(item["id"], None)
            cancel_events.pop(item["id"], None)
        catalog.hard_delete_project(project_id)


def run(host: str = "127.0.0.1", port: int = 8765) -> None:
    initialize_state()
    cleanup_expired_trash()
    start_dispatcher()
    app.run(host=host, port=port, debug=False, threaded=True, use_reloader=False)


if __name__ == "__main__":
    run(
        host=os.environ.get("DVC_HOST", "127.0.0.1"),
        port=int(os.environ.get("DVC_PORT", "8765")),
    )
