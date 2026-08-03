from __future__ import annotations

import argparse
import gzip
import json
import platform
import sys
import tempfile
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


class ArcFaceEncoder:
    """Small local ArcFace encoder fed by MediaPipe landmarks."""

    def __init__(self, root: Path):
        import onnxruntime as ort
        model = root / "models" / "buffalo_sc" / "w600k_mbf.onnx"
        if not model.exists():
            raise FileNotFoundError(f"ArcFace model missing: {model}")
        self.session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def extract(self, frame: np.ndarray, points: list[list[float]]) -> list[float] | None:
        if len(points) < 292:
            return None
        height, width = frame.shape[:2]
        source = np.asarray([points[33][:2], points[263][:2], points[1][:2], points[61][:2], points[291][:2]], dtype=np.float32)
        source *= np.asarray([width, height], dtype=np.float32)
        target = np.asarray([[38.3, 51.7], [73.5, 51.5], [56.0, 71.7], [41.6, 92.4], [70.4, 92.2]], dtype=np.float32)
        matrix, _ = cv2.estimateAffinePartial2D(source, target, method=cv2.LMEDS)
        if matrix is None:
            return None
        aligned = cv2.warpAffine(frame, matrix, (112, 112), borderValue=0)
        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32)
        tensor = np.transpose((rgb - 127.5) / 128.0, (2, 0, 1))[None]
        feature = self.session.run(None, {self.input_name: tensor})[0][0].astype(np.float32)
        norm = float(np.linalg.norm(feature))
        return (feature / norm).round(6).tolist() if norm > 1e-8 else None


def emit(ratio: float, message: str) -> None:
    print(
        "PROGRESS "
        + json.dumps(
            {"ratio": max(0.0, min(1.0, ratio)), "message": message},
            ensure_ascii=False,
        ),
        flush=True,
    )


def create_landmarker(model_path: Path):
    BaseOptions = mp.tasks.BaseOptions
    FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    kwargs = {
        # MediaPipe 的 Windows 原生层不能稳定打开含中文字符的路径，
        # 直接传模型字节可保持用户指定的中文工具目录。
        "model_asset_buffer": model_path.read_bytes(),
    }
    # Apple Silicon 优先使用 Metal/GPU；失败时自动回退 CPU。
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        try:
            kwargs["delegate"] = BaseOptions.Delegate.GPU
            options = FaceLandmarkerOptions(
                base_options=BaseOptions(**kwargs),
                running_mode=RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.10,
                min_face_presence_confidence=0.10,
                min_tracking_confidence=0.20,
            )
            return mp.tasks.vision.FaceLandmarker.create_from_options(options)
        except Exception as exc:
            print(f"MediaPipe GPU 初始化失败，回退 CPU：{exc}", flush=True)

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_buffer=model_path.read_bytes(),
            delegate=BaseOptions.Delegate.CPU,
        ),
        running_mode=RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.10,
        min_face_presence_confidence=0.10,
        min_tracking_confidence=0.20,
    )
    return mp.tasks.vision.FaceLandmarker.create_from_options(options)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--identity-root")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    model_path = Path(args.model)
    identity_root = Path(args.identity_root) if args.identity_root else None
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    if not model_path.exists():
        raise FileNotFoundError(model_path)

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError("OpenCV 无法打开输入视频")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0:
        fps = 30.0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cascade_source = model_path.parent / "haarcascade_frontalface_default.xml"
    cascade = None
    if cascade_source.exists():
        # OpenCV 原生层同样不稳定支持中文 XML 路径，复制到系统 ASCII 临时路径。
        cascade_temp = Path(tempfile.gettempdir()) / "dvc_face_cascade.xml"
        cascade_temp.write_bytes(cascade_source.read_bytes())
        cascade = cv2.CascadeClassifier(str(cascade_temp))
        if cascade.empty():
            cascade = None

    emit(0, "正在初始化 478 点面部模型")
    encoder = None
    if identity_root and (identity_root / "models" / "buffalo_sc" / "w600k_mbf.onnx").exists():
        encoder = ArcFaceEncoder(identity_root)
    elif identity_root:
        print("ArcFace identity model is not installed; using body-only tracking.", flush=True)
    frame_index = 0
    detected_frames = 0
    with create_landmarker(model_path) as landmarker:
        with gzip.open(output_path, "wt", encoding="utf-8") as handle:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                faces = []
                height, width = frame.shape[:2]
                face_boxes = []
                if cascade is not None:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    face_boxes = list(
                        cascade.detectMultiScale(
                            gray,
                            scaleFactor=1.08,
                            minNeighbors=4,
                            minSize=(28, 28),
                        )
                    )
                for x, y, box_width, box_height in face_boxes:
                    size = max(box_width, box_height)
                    cx = x + box_width / 2
                    cy = y + box_height / 2
                    crop_size = size * 2.5
                    x1 = max(0, int(cx - crop_size / 2))
                    y1 = max(0, int(cy - crop_size / 2))
                    x2 = min(width, int(cx + crop_size / 2))
                    y2 = min(height, int(cy + crop_size / 2))
                    crop = frame[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
                    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    image = mp.Image(
                        image_format=mp.ImageFormat.SRGB, data=crop_rgb
                    )
                    result = landmarker.detect(image)
                    if not result.face_landmarks:
                        continue
                    crop_width = x2 - x1
                    crop_height = y2 - y1
                    face = result.face_landmarks[0]
                    points = [
                        [
                            round((point.x * crop_width + x1) / width, 6),
                            round((point.y * crop_height + y1) / height, 6),
                            round(point.z * crop_width / width, 6),
                        ]
                        for point in face
                    ]
                    record = {"points": points}
                    if encoder is not None:
                        embedding = encoder.extract(frame, points)
                        if embedding is not None:
                            record["embedding"] = embedding
                            record["quality"] = round(min(1.0, (box_width * box_height) / 3600.0), 3)
                    faces.append(record)
                if not face_boxes:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image = mp.Image(
                        image_format=mp.ImageFormat.SRGB, data=rgb
                    )
                    result = landmarker.detect(image)
                    for face in result.face_landmarks:
                        points = [
                                [
                                    round(point.x, 6),
                                    round(point.y, 6),
                                    round(point.z, 6),
                                ]
                                for point in face
                            ]
                        record = {"points": points}
                        if encoder is not None:
                            embedding = encoder.extract(frame, points)
                            if embedding is not None:
                                record["embedding"] = embedding
                                record["quality"] = 0.5
                        faces.append(record)
                if faces:
                    detected_frames += 1
                handle.write(
                    json.dumps(
                        {"frame": frame_index, "faces": faces},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                frame_index += 1
                if frame_index == 1 or frame_index % 5 == 0:
                    denominator = frame_count if frame_count > 0 else frame_index + 1
                    emit(
                        frame_index / denominator,
                        f"面部捕捉 {frame_index}/{frame_count or '?'} 帧",
                    )

    capture.release()
    emit(
        1,
        f"面部捕捉完成：{detected_frames}/{frame_index} 帧检测到面部",
    )
    print(
        json.dumps(
            {
                "frames": frame_index,
                "detected_frames": detected_frames,
                "points_per_face": 478,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"FACE_WORKER_ERROR: {exc}", file=sys.stderr, flush=True)
        raise
