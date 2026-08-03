from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

try:
    from app.bot_sort_lite import (
        BoxKalmanFilter,
        CameraMotionCompensator,
        ReIDEncoder,
        cosine_distance,
        warp_bbox,
    )
except ModuleNotFoundError:
    from bot_sort_lite import (  # type: ignore
        BoxKalmanFilter,
        CameraMotionCompensator,
        ReIDEncoder,
        cosine_distance,
        warp_bbox,
    )


os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

PALETTE = [
    (0, 212, 255),    # 黄 #FFD400
    (255, 77, 155),   # 紫 #9B4DFF
    (83, 200, 0),     # 绿 #00C853
    (255, 119, 0),    # 蓝 #0077FF
    (0, 109, 255),    # 橙 #FF6D00
    (139, 0, 245),    # 品红 #F5008B
    (212, 188, 0),    # 青 #00BCD4
    (68, 23, 255),    # 红 #FF1744
    (3, 255, 118),    # 青柠 #76FF03
    (254, 79, 48),    # 深蓝 #304FFE
    (165, 191, 0),    # 青绿 #00BFA5
    (171, 128, 255),  # 浅粉 #FF80AB
    (99, 110, 141),   # 棕 #8D6E63
    (0, 179, 255),    # 琥珀 #FFB300
    (234, 0, 98),     # 深紫 #6200EA
    (89, 255, 178),   # 浅绿 #B2FF59
]

COLOR_NAMES_ZH = [
    "黄色",
    "紫色",
    "绿色",
    "蓝色",
    "橙色",
    "品红色",
    "青色",
    "红色",
    "青柠色",
    "深蓝色",
    "青绿色",
    "浅粉色",
    "棕色",
    "琥珀色",
    "深紫色",
    "浅绿色",
]

COLOR_NAMES_EN = [
    "yellow",
    "purple",
    "green",
    "blue",
    "orange",
    "magenta",
    "cyan",
    "red",
    "lime",
    "deep-blue",
    "turquoise",
    "light_pink",
    "brown",
    "amber",
    "deep-purple",
    "light-green",
]

COLOR_GROUPS = [
    "yellow", "purple", "green", "blue",
    "orange", "magenta", "cyan", "red",
    "lime", "deep-blue", "turquoise", "light_pink",
    "brown", "amber", "deep-purple", "light-green",
]

COCO_BONES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]


def palette_index(track_id: int) -> int:
    return (track_id - 1) % len(PALETTE)


def color_for_track(track_id: int) -> tuple[int, int, int]:
    return PALETTE[palette_index(track_id)]


def darker_color(
    color: tuple[int, int, int], factor: float = 0.58
) -> tuple[int, int, int]:
    return tuple(max(18, int(round(channel * factor))) for channel in color)


def color_metadata(track_id: int) -> dict[str, Any]:
    index = palette_index(track_id)
    return color_metadata_for_index(index)


def color_metadata_for_index(index: int) -> dict[str, Any]:
    index %= len(PALETTE)
    b, g, r = PALETTE[index]
    return {
        "color_name_zh": COLOR_NAMES_ZH[index],
        "color_name_en": COLOR_NAMES_EN[index],
        "color_bgr": [b, g, r],
        "color_hex": f"#{r:02X}{g:02X}{b:02X}",
    }


def emit(ratio: float, message: str) -> None:
    print(
        "PROGRESS "
        + json.dumps(
            {"ratio": max(0.0, min(1.0, ratio)), "message": message},
            ensure_ascii=False,
        ),
        flush=True,
    )


def select_device():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resize_for_inference(frame: np.ndarray, max_edge: int = 1280) -> np.ndarray:
    height, width = frame.shape[:2]
    edge = max(height, width)
    if edge <= max_edge:
        return frame
    scale = max_edge / edge
    return cv2.resize(
        frame,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


class DepthEstimator:
    def __init__(self, model_dir: Path, device):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.torch = torch
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(
            str(model_dir), local_files_only=True
        )
        self.model = AutoModelForDepthEstimation.from_pretrained(
            str(model_dir), local_files_only=True
        ).to(device)
        self.model.eval()
        self.low_ema: float | None = None
        self.high_ema: float | None = None

    def infer(self, frame: np.ndarray) -> np.ndarray:
        from PIL import Image

        work = resize_for_inference(frame)
        rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)
        inputs = self.processor(
            images=Image.fromarray(rgb), return_tensors="pt"
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            output = self.model(**inputs)
            prediction = self.torch.nn.functional.interpolate(
                output.predicted_depth.unsqueeze(1),
                size=frame.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
        depth = prediction.detach().float().cpu().numpy()
        low, high = np.percentile(depth, (2.0, 98.0))
        if self.low_ema is None:
            self.low_ema, self.high_ema = float(low), float(high)
        else:
            alpha = 0.15
            self.low_ema = (1 - alpha) * self.low_ema + alpha * float(low)
            self.high_ema = (1 - alpha) * self.high_ema + alpha * float(high)
        denominator = max(1e-6, self.high_ema - self.low_ema)
        normalized = np.clip((depth - self.low_ema) / denominator, 0, 1)
        # Depth Anything V2 的相对深度响应为近处数值更高，故近处显示更亮。
        return (normalized * 255).astype(np.uint8)


class PoseEstimator:
    def __init__(self, models_dir: Path, device):
        import torch
        from torchvision.models.detection import (
            KeypointRCNN_ResNet50_FPN_Weights,
            keypointrcnn_resnet50_fpn,
        )

        os.environ["TORCH_HOME"] = str(models_dir / "torch")
        self.torch = torch
        self.device = device
        self.weights = KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
        self.model = keypointrcnn_resnet50_fpn(
            weights=self.weights,
            min_size=720,
            max_size=1280,
        ).to(device)
        self.model.eval()
        self.duplicate_skeletons_suppressed = 0

    def infer(self, frame: np.ndarray) -> list[dict[str, Any]]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = self.torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        tensor = tensor.to(self.device)
        with self.torch.inference_mode():
            output = self.model([tensor])[0]
        scores = output["scores"].detach().float().cpu().numpy()
        boxes = output["boxes"].detach().float().cpu().numpy()
        keypoints = output["keypoints"].detach().float().cpu().numpy()
        kp_scores = output.get("keypoints_scores")
        if kp_scores is not None:
            kp_scores_np = kp_scores.detach().float().cpu().numpy()
        else:
            kp_scores_np = keypoints[:, :, 2]
        detections: list[dict[str, Any]] = []
        for index, score in enumerate(scores):
            if score < 0.35:
                continue
            detections.append(
                {
                    "score": float(score),
                    "bbox": boxes[index].tolist(),
                    "keypoints": keypoints[index, :, :2].tolist(),
                    "kp_scores": kp_scores_np[index].tolist(),
                }
            )
            if len(detections) >= 24:
                break
        filtered = suppress_duplicate_pose_detections(detections)
        self.duplicate_skeletons_suppressed += max(
            0, len(detections) - len(filtered)
        )
        return filtered[:8]


def bbox_iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return intersection / max(1e-6, area_a + area_b - intersection)


def bbox_containment(a: list[float], b: list[float]) -> float:
    """Return intersection divided by the smaller box area.

    KeypointRCNN can emit a small limb-only pose inside the correct full-body
    pose. IoU alone misses that duplicate because the small box contributes
    little union area.
    """
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return intersection / max(1e-6, min(area_a, area_b))


def center_of_bbox(box: list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def suppress_duplicate_pose_detections(
    detections: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Remove duplicate skeletons emitted for the same visible person."""
    kept: list[dict[str, Any]] = []
    ordered = sorted(detections, key=lambda item: item["score"], reverse=True)
    for candidate in ordered:
        duplicate = False
        candidate_points = np.asarray(candidate["keypoints"], dtype=np.float32)
        candidate_scores = np.asarray(candidate["kp_scores"], dtype=np.float32)
        for existing in kept:
            overlap = bbox_iou(candidate["bbox"], existing["bbox"])
            containment = bbox_containment(candidate["bbox"], existing["bbox"])
            if overlap < 0.18 and containment < 0.72:
                continue
            existing_points = np.asarray(existing["keypoints"], dtype=np.float32)
            existing_scores = np.asarray(existing["kp_scores"], dtype=np.float32)
            valid = (candidate_scores >= 0.50) & (existing_scores >= 0.50)
            valid_count = int(np.count_nonzero(valid))
            if valid_count < 5:
                candidate_confident = int(np.count_nonzero(candidate_scores >= 0.50))
                existing_confident = int(np.count_nonzero(existing_scores >= 0.50))
                incomplete_fragment = min(
                    candidate_confident, existing_confident
                ) <= 5
                if overlap >= 0.72 or (
                    containment >= 0.82 and incomplete_fragment
                ):
                    duplicate = True
                    break
                continue
            candidate_box = candidate["bbox"]
            existing_box = existing["bbox"]
            scale = min(
                math.hypot(
                    candidate_box[2] - candidate_box[0],
                    candidate_box[3] - candidate_box[1],
                ),
                math.hypot(
                    existing_box[2] - existing_box[0],
                    existing_box[3] - existing_box[1],
                ),
            )
            distances = np.linalg.norm(
                candidate_points[valid] - existing_points[valid], axis=1
            ) / max(1.0, scale)
            if (
                float(np.median(distances)) <= 0.035
                and float(np.percentile(distances, 80)) <= 0.080
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return kept


def minimum_cost_assignments(
    detection_count: int,
    candidates: list[tuple[float, int, int, bool]],
    ambiguous_reid: set[int],
) -> dict[int, tuple[int, bool]]:
    """Globally match detections to tracks; dummy columns represent new tracks."""
    if detection_count == 0 or not candidates:
        return {}
    track_ids = sorted({track_id for _, _, track_id, _ in candidates})
    track_column = {track_id: index for index, track_id in enumerate(track_ids)}
    columns = len(track_ids) + detection_count
    unmatched_cost = 1.52
    matrix = [[50.0] * columns for _ in range(detection_count)]
    edge_types: dict[tuple[int, int], bool] = {}
    for row in range(detection_count):
        matrix[row][len(track_ids) + row] = unmatched_cost
    for cost, det_index, track_id, is_reid in candidates:
        if is_reid and det_index in ambiguous_reid:
            continue
        column = track_column[track_id]
        if cost < matrix[det_index][column]:
            matrix[det_index][column] = cost
            edge_types[(det_index, column)] = is_reid

    # Rectangular Hungarian algorithm (rows <= columns).
    rows = detection_count
    u = [0.0] * (rows + 1)
    v = [0.0] * (columns + 1)
    p = [0] * (columns + 1)
    way = [0] * (columns + 1)
    for i in range(1, rows + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (columns + 1)
        used = [False] * (columns + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, columns + 1):
                if used[j]:
                    continue
                current = matrix[i0 - 1][j - 1] - u[i0] - v[j]
                if current < minv[j]:
                    minv[j] = current
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(columns + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    result: dict[int, tuple[int, bool]] = {}
    for column in range(1, columns + 1):
        if p[column] == 0:
            continue
        row = p[column] - 1
        column_index = column - 1
        if column_index >= len(track_ids):
            continue
        if matrix[row][column_index] >= unmatched_cost:
            continue
        result[row] = (
            track_ids[column_index],
            edge_types.get((row, column_index), False),
        )
    return result


@dataclass
class Track:
    track_id: int
    bbox: list[float]
    color_index: int = 0
    hits: int = 1
    missing: int = 0
    histogram: np.ndarray | None = None
    first_frame: int = 0
    last_frame: int = 0
    best_quality: float = 0.0
    best_crop: np.ndarray | None = None
    trajectory: list[list[float]] | None = None
    velocity: tuple[float, float] = (0.0, 0.0)
    smoothed_keypoints: np.ndarray | None = None
    smoothed_scores: np.ndarray | None = None
    pose_descriptor: np.ndarray | None = None
    embedding: np.ndarray | None = None
    first_bbox: list[float] | None = None
    kalman: BoxKalmanFilter | None = None
    kalman_frame: int = 0
    last_score: float = 0.0
    linked_from_track_id: int | None = None
    observed_frames: list[int] | None = None
    appearance_signature: np.ndarray | None = None
    face_gallery: list[np.ndarray] | None = None
    body_gallery: list[np.ndarray] | None = None


class PersonTracker:
    def __init__(
        self,
        fps: float = 30.0,
        reid_encoder: ReIDEncoder | None = None,
        enable_camera_motion: bool = False,
    ):
        self.tracks: dict[int, Track] = {}
        self.all_tracks: dict[int, Track] = {}
        self.next_id = 1
        self.review_frames: list[tuple[int, int, str]] = []
        self.fps = fps
        self.confirmation_hits = max(3, int(round(fps * 0.5)))
        self.continuous_gap_frames = max(2, int(round(fps * 0.35)))
        self.tentative_gap_frames = max(2, int(round(fps * 0.45)))
        self.active_gap_frames = max(2, int(round(fps * 2.0)))
        self.reid_gap_frames = max(
            self.active_gap_frames + 1,
            int(round(fps * 8.0)),
        )
        self.reidentified_tracks = 0
        self.prevented_color_conflicts = 0
        self.color_transfers = 0
        self.reid_encoder = reid_encoder
        self.camera_motion = (
            CameraMotionCompensator() if enable_camera_motion else None
        )
        self.tracklet_merges = 0
        self.final_track_count = 0
        self.identity_warnings: list[str] = []
        self.reid_comparisons = 0
        self.last_color_map: dict[int, int] = {}

    @staticmethod
    def shifted_box(
        box: list[float], velocity: tuple[float, float], gap: int
    ) -> list[float]:
        dx = velocity[0] * gap
        dy = velocity[1] * gap
        return [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy]

    @staticmethod
    def local_motion_distance(
        detection_box: list[float], predicted_box: list[float]
    ) -> float:
        dcx, dcy = center_of_bbox(detection_box)
        pcx, pcy = center_of_bbox(predicted_box)
        detection_diagonal = math.hypot(
            detection_box[2] - detection_box[0],
            detection_box[3] - detection_box[1],
        )
        predicted_diagonal = math.hypot(
            predicted_box[2] - predicted_box[0],
            predicted_box[3] - predicted_box[1],
        )
        local_scale = max(24.0, (detection_diagonal + predicted_diagonal) * 0.5)
        return math.hypot(dcx - pcx, dcy - pcy) / local_scale

    @staticmethod
    def appearance_histogram(
        frame: np.ndarray, box: list[float]
    ) -> np.ndarray | None:
        height, width = frame.shape[:2]
        x1 = max(0, min(width - 1, int(box[0])))
        y1 = max(0, min(height - 1, int(box[1])))
        x2 = max(x1 + 1, min(width, int(box[2])))
        y2 = max(y1 + 1, min(height, int(box[3])))
        box_width = x2 - x1
        box_height = y2 - y1
        # 只取躯干中心区域，减少舞台背景、相邻人物和摆动手臂的污染。
        tx1 = x1 + int(box_width * 0.18)
        tx2 = x2 - int(box_width * 0.18)
        ty1 = y1 + int(box_height * 0.12)
        ty2 = y1 + int(box_height * 0.72)
        crop = frame[ty1:max(ty1 + 1, ty2), tx1:max(tx1 + 1, tx2)]
        if crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # 加入明度维度，能可靠区分白衣主角与深色服装舞者。
        hist = cv2.calcHist(
            [hsv], [0, 1, 2], None, [18, 8, 8], [0, 180, 0, 256, 0, 256]
        )
        cv2.normalize(hist, hist)
        return hist

    @staticmethod
    def appearance_signature(
        frame: np.ndarray, box: list[float]
    ) -> np.ndarray | None:
        """Compact torso colour/brightness signature robust to scale changes.

        OSNet is useful for continuous tracking, but a close-up and a wide shot
        of the same actor can be farther apart than two similarly dressed
        dancers. This gives the offline pass an explicit clothing cue without
        depending on the surrounding stage background.
        """
        height, width = frame.shape[:2]
        x1 = max(0, min(width - 1, int(box[0])))
        y1 = max(0, min(height - 1, int(box[1])))
        x2 = max(x1 + 1, min(width, int(box[2])))
        y2 = max(y1 + 1, min(height, int(box[3])))
        box_width = x2 - x1
        box_height = y2 - y1
        tx1 = x1 + int(box_width * 0.24)
        tx2 = x2 - int(box_width * 0.24)
        ty1 = y1 + int(box_height * 0.16)
        ty2 = y1 + int(box_height * 0.66)
        crop = frame[ty1:max(ty1 + 1, ty2), tx1:max(tx1 + 1, tx2)]
        if crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.float32)
        saturation = hsv[:, :, 1] / 255.0
        value = hsv[:, :, 2] / 255.0
        return np.asarray(
            [
                float(np.mean(saturation)),
                float(np.median(saturation)),
                float(np.mean(value)),
                float(np.median(value)),
                float(np.mean(value >= 0.72)),
                float(np.mean(value <= 0.28)),
            ],
            dtype=np.float32,
        )

    @staticmethod
    def signature_distance(
        first: np.ndarray | None, second: np.ndarray | None
    ) -> float:
        if first is None or second is None or first.shape != second.shape:
            return 0.55
        weights = np.asarray(
            [0.65, 0.85, 0.80, 1.05, 1.10, 0.95], dtype=np.float32
        )
        return min(2.0, float(np.linalg.norm((first - second) * weights)))

    @staticmethod
    def keypoint_descriptor(detection: dict[str, Any]) -> np.ndarray | None:
        points = np.asarray(detection["keypoints"], dtype=np.float32)
        scores = np.asarray(detection["kp_scores"], dtype=np.float32)
        if points.shape != (17, 2) or np.count_nonzero(scores >= 0.35) < 5:
            return None
        x1, y1, x2, y2 = detection["bbox"]
        scale = max(1.0, math.hypot(x2 - x1, y2 - y1))
        center = points[scores >= 0.35].mean(axis=0)
        descriptor = (points - center) / scale
        descriptor[scores < 0.35] = 0
        return descriptor.reshape(-1)

    @staticmethod
    def pose_distance(
        first: np.ndarray | None, second: np.ndarray | None
    ) -> float:
        if first is None or second is None or first.shape != second.shape:
            return 0.35
        return min(1.0, float(np.linalg.norm(first - second) / 2.4))

    def allocate_color_index(
        self,
        frame_index: int,
        used_current: set[int] | None = None,
    ) -> int:
        used_current = used_current or set()
        reserved: set[int] = set()
        for track in self.tracks.values():
            gap = max(0, frame_index - track.last_frame)
            if (
                track.hits >= self.confirmation_hits
                and gap <= self.reid_gap_frames
            ) or (
                track.hits < self.confirmation_hits
                and gap <= self.tentative_gap_frames
            ):
                reserved.add(track.color_index)
        available = [
            index for index in range(len(PALETTE))
            if index not in used_current
        ]
        if not available:
            self.prevented_color_conflicts += 1
            return 0
        unreserved = [index for index in available if index not in reserved]
        if unreserved:
            available = unreserved
        if available:
            if not used_current:
                return available[0]
            palette_pixels = np.asarray(PALETTE, dtype=np.uint8).reshape(1, -1, 3)
            lab = cv2.cvtColor(palette_pixels, cv2.COLOR_BGR2LAB)[0].astype(np.float32)
            return max(
                available,
                key=lambda index: min(
                    float(np.linalg.norm(lab[index] - lab[active_index]))
                    for active_index in used_current
                ),
            )
        return available[0]

    @staticmethod
    def crop_for_box(frame: np.ndarray, box: list[float]) -> np.ndarray | None:
        height, width = frame.shape[:2]
        margin_x = (box[2] - box[0]) * 0.08
        margin_y = (box[3] - box[1]) * 0.05
        x1 = max(0, int(box[0] - margin_x))
        y1 = max(0, int(box[1] - margin_y))
        x2 = min(width, int(box[2] + margin_x))
        y2 = min(height, int(box[3] + margin_y))
        crop = frame[y1:y2, x1:x2]
        return crop.copy() if crop.size else None

    def update(
        self,
        detections: list[dict[str, Any]],
        frame: np.ndarray,
        frame_index: int,
        face_records: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        frame_shape = frame.shape
        motion_matrix = np.asarray(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
        )
        scene_cut = False
        if self.camera_motion is not None:
            motion_matrix, scene_cut, _ = self.camera_motion.update(frame)
        predicted_boxes: dict[int, list[float]] = {}
        for track_id, track in self.tracks.items():
            if track.kalman is None:
                track.kalman = BoxKalmanFilter(track.bbox)
                track.kalman_frame = track.last_frame
            prediction_gap = max(1, frame_index - track.kalman_frame)
            predicted_box = track.kalman.predict(prediction_gap)
            if not scene_cut:
                track.kalman.apply_affine(motion_matrix)
                predicted_box = warp_bbox(predicted_box, motion_matrix)
            track.kalman_frame = frame_index
            predicted_boxes[track_id] = predicted_box
        detection_crops = [
            self.crop_for_box(frame, detection["bbox"])
            for detection in detections
        ]
        if self.reid_encoder is not None:
            detection_embeddings = self.reid_encoder.extract(detection_crops)
        else:
            detection_embeddings = [None] * len(detections)
        detection_hists = [
            self.appearance_histogram(frame, detection["bbox"])
            for detection in detections
        ]
        detection_signatures = [
            self.appearance_signature(frame, detection["bbox"])
            for detection in detections
        ]
        detection_poses = [
            self.keypoint_descriptor(detection) for detection in detections
        ]
        detection_faces: list[list[np.ndarray]] = [[] for _ in detections]
        for record in face_records or []:
            if not isinstance(record, dict):
                continue
            embedding, points = record.get("embedding"), record.get("points")
            if not embedding or not points:
                continue
            vector = np.asarray(embedding, dtype=np.float32)
            if vector.size < 64:
                continue
            center = np.asarray(points, dtype=np.float32)[:, :2].mean(axis=0)
            px, py = float(center[0] * frame.shape[1]), float(center[1] * frame.shape[0])
            for det_index, detection in enumerate(detections):
                x1, y1, x2, y2 = detection["bbox"]
                if x1 <= px <= x2 and y1 <= py <= y2:
                    detection_faces[det_index].append(vector)
                    break
        detection_occluded = [
            any(
                other_index != det_index
                and bbox_iou(detection["bbox"], other["bbox"]) >= 0.08
                for other_index, other in enumerate(detections)
            )
            for det_index, detection in enumerate(detections)
        ]
        candidates: list[tuple[float, int, int, bool]] = []
        for det_index, detection in enumerate(detections):
            dcx, dcy = center_of_bbox(detection["bbox"])
            detection_area = max(
                1.0,
                (detection["bbox"][2] - detection["bbox"][0])
                * (detection["bbox"][3] - detection["bbox"][1]),
            )
            for track_id, track in self.tracks.items():
                gap = max(1, frame_index - track.last_frame)
                predicted_box = predicted_boxes.get(
                    track_id,
                    self.shifted_box(track.bbox, track.velocity, gap),
                )
                distance = self.local_motion_distance(
                    detection["bbox"], predicted_box
                )
                iou = bbox_iou(detection["bbox"], predicted_box)
                histogram_distance = 1.0
                if (
                    track.histogram is not None
                    and detection_hists[det_index] is not None
                ):
                    histogram_distance = cv2.compareHist(
                        track.histogram,
                        detection_hists[det_index],
                        cv2.HISTCMP_BHATTACHARYYA,
                    )
                reid_distance = cosine_distance(
                    track.embedding,
                    detection_embeddings[det_index],
                )
                has_reid = (
                    track.embedding is not None
                    and detection_embeddings[det_index] is not None
                )
                face_distance = 1.0
                if track.face_gallery and detection_faces[det_index]:
                    face_distance = min(
                        cosine_distance(old, new)
                        for old in track.face_gallery
                        for new in detection_faces[det_index]
                    )
                has_face_anchor = face_distance <= 0.40
                if has_reid:
                    self.reid_comparisons += 1
                    appearance = min(
                        [reid_distance] + [
                            cosine_distance(old, detection_embeddings[det_index])
                            for old in (track.body_gallery or [])
                        ]
                    )
                else:
                    appearance = histogram_distance
                pose_delta = self.pose_distance(
                    track.pose_descriptor, detection_poses[det_index]
                )
                signature_delta = self.signature_distance(
                    track.appearance_signature,
                    detection_signatures[det_index],
                )
                track_area = max(
                    1.0,
                    (track.bbox[2] - track.bbox[0])
                    * (track.bbox[3] - track.bbox[1]),
                )
                size_ratio = detection_area / track_area
                size_penalty = abs(math.log(max(size_ratio, 1e-6)))
                continuous = gap <= self.continuous_gap_frames
                color_claimed_by_visible_track = any(
                    other_id != track_id
                    and other.color_index == track.color_index
                    and frame_index - other.last_frame <= 1
                    for other_id, other in self.tracks.items()
                )
                motion_limit = 0.62 + 0.15 * min(gap, 4)
                if (
                    continuous
                    and not scene_cut
                    and appearance <= (0.78 if has_reid else 0.85)
                    and (not track.face_gallery or not detection_faces[det_index] or face_distance <= 0.52)
                    and signature_delta <= 0.90
                    and 0.35 <= size_ratio <= 2.85
                    and distance <= motion_limit
                ):
                    cost = (
                        (1.0 - iou) * 0.36
                        + min(distance, 2.0) * 0.48
                        + appearance * (0.95 if has_reid else 0.78)
                        + face_distance * (1.80 if has_face_anchor else 0.0)
                        + histogram_distance * (0.18 if has_reid else 0.32)
                        + size_penalty * 0.18
                        + pose_delta * 0.12
                        + signature_delta * 0.24
                        + (0.34 if detection["score"] < 0.82 else 0.0)
                    )
                    if (
                        detection["score"] >= 0.82
                        or iou >= 0.16
                        or distance <= 0.42
                    ) and cost <= 1.92:
                        candidates.append(
                            (cost, det_index, track_id, False)
                        )
                elif (
                    gap <= self.reid_gap_frames
                    and track.hits >= min(3, self.confirmation_hits)
                    and not color_claimed_by_visible_track
                    and appearance <= (
                        (0.34 if gap <= self.active_gap_frames else 0.22)
                        if has_reid
                        else (0.50 if gap <= self.active_gap_frames else 0.24)
                    )
                    and signature_delta <= (
                        0.72 if gap <= self.active_gap_frames else 0.52
                    )
                    and (not track.face_gallery or not detection_faces[det_index] or face_distance <= 0.42)
                    and 0.40 <= size_ratio <= 2.50
                    and (
                        distance <= min(3.0, 1.10 + gap * 0.09)
                        or appearance <= (0.12 if has_reid else 0.08)
                        or scene_cut
                    )
                ):
                    cost = (
                        appearance * (2.00 if has_reid else 1.60)
                        + face_distance * (2.80 if has_face_anchor else 0.0)
                        + histogram_distance * (0.20 if has_reid else 0.0)
                        + min(distance, 3.0) * 0.24
                        + size_penalty * 0.25
                        + pose_delta * 0.15
                        + signature_delta * 0.42
                        + min(gap / max(1.0, self.reid_gap_frames), 1.0) * 0.10
                        + (0.25 if scene_cut else 0.0)
                    )
                    if detection["score"] >= 0.82 and cost <= 1.35:
                        candidates.append(
                            (cost, det_index, track_id, True)
                        )

        dormant_by_detection: dict[int, list[float]] = {}
        for cost, det_index, _, is_reid in candidates:
            if is_reid:
                dormant_by_detection.setdefault(det_index, []).append(cost)
        ambiguous_reid = {
            det_index
            for det_index, costs in dormant_by_detection.items()
            if len(costs) > 1
            and sorted(costs)[1] - sorted(costs)[0] < 0.08
        }
        # BoT-SORT/ByteTrack-style association: reliable detections claim tracks
        # first; low-confidence poses may only recover a still-unmatched track.
        high_indices = [
            index for index, detection in enumerate(detections)
            if detection["score"] >= 0.82
        ]
        high_lookup = {original: local for local, original in enumerate(high_indices)}
        high_candidates = [
            (cost, high_lookup[det_index], track_id, is_reid)
            for cost, det_index, track_id, is_reid in candidates
            if det_index in high_lookup
        ]
        high_ambiguous = {
            high_lookup[index] for index in ambiguous_reid if index in high_lookup
        }
        high_assignments = minimum_cost_assignments(
            len(high_indices), high_candidates, high_ambiguous
        )
        assignments = {
            high_indices[local]: assignment
            for local, assignment in high_assignments.items()
        }
        claimed_tracks = {assignment[0] for assignment in assignments.values()}
        low_indices = [
            index for index, detection in enumerate(detections)
            if detection["score"] < 0.82
        ]
        low_lookup = {original: local for local, original in enumerate(low_indices)}
        low_candidates = [
            (cost, low_lookup[det_index], track_id, False)
            for cost, det_index, track_id, is_reid in candidates
            if det_index in low_lookup
            and track_id not in claimed_tracks
            and not is_reid
        ]
        low_assignments = minimum_cost_assignments(
            len(low_indices), low_candidates, set()
        )
        assignments.update(
            {
                low_indices[local]: assignment
                for local, assignment in low_assignments.items()
            }
        )

        assigned_track_ids = {
            assignment[0] for assignment in assignments.values()
        }
        assigned_by_color: dict[int, list[int]] = {}
        for track_id in assigned_track_ids:
            assigned_by_color.setdefault(
                self.tracks[track_id].color_index, []
            ).append(track_id)
        recolor_track_ids: set[int] = set()
        used_colors: set[int] = set()
        for color_index, track_ids in assigned_by_color.items():
            winner = max(track_ids, key=lambda value: self.tracks[value].hits)
            used_colors.add(color_index)
            recolor_track_ids.update(
                track_id for track_id in track_ids if track_id != winner
            )
        unmatched_track_ids = [
            track_id for track_id in self.tracks
            if track_id not in assigned_track_ids
        ]
        donated_track_ids: set[int] = set()
        tracked_detections: list[dict[str, Any]] = []

        for track in self.tracks.values():
            track.missing = max(0, frame_index - track.last_frame)
        for det_index, detection in enumerate(detections):
            assignment = assignments.get(det_index)
            is_reidentified = False
            if assignment is None:
                if detection["score"] < 0.82:
                    continue
                donor_candidates: list[tuple[float, int]] = []
                for donor_id in unmatched_track_ids:
                    if donor_id in donated_track_ids:
                        continue
                    donor = self.tracks[donor_id]
                    gap = max(1, frame_index - donor.last_frame)
                    if gap > self.continuous_gap_frames:
                        continue
                    if donor.color_index in used_colors:
                        continue
                    predicted_box = self.shifted_box(
                        donor.bbox, donor.velocity, gap
                    )
                    motion = self.local_motion_distance(
                        detection["bbox"], predicted_box
                    )
                    if motion > 1.45:
                        continue
                    appearance = 1.0
                    if (
                        donor.histogram is not None
                        and detection_hists[det_index] is not None
                    ):
                        appearance = cv2.compareHist(
                            donor.histogram,
                            detection_hists[det_index],
                            cv2.HISTCMP_BHATTACHARYYA,
                        )
                    if appearance <= 0.85:
                        donor_reid = cosine_distance(
                            donor.embedding,
                            detection_embeddings[det_index],
                        )
                        donor_has_reid = (
                            donor.embedding is not None
                            and detection_embeddings[det_index] is not None
                        )
                        if donor_has_reid and donor_reid > 0.34:
                            continue
                        donor_signature = self.signature_distance(
                            donor.appearance_signature,
                            detection_signatures[det_index],
                        )
                        if donor_signature > 0.62:
                            continue
                        donor_candidates.append(
                            (
                                motion
                                + appearance * 0.30
                                + donor_reid * (1.2 if donor_has_reid else 0.0)
                                + donor_signature * 0.35
                                + gap * 0.02,
                                donor_id,
                            )
                        )
                donor_id = (
                    min(donor_candidates)[1] if donor_candidates else None
                )
                if donor_id is not None:
                    color_index = self.tracks[donor_id].color_index
                    donated_track_ids.add(donor_id)
                    self.color_transfers += 1
                else:
                    color_index = self.allocate_color_index(
                        frame_index, used_colors
                    )
                track_id = self.next_id
                self.next_id += 1
                self.tracks[track_id] = Track(
                    track_id,
                    detection["bbox"],
                    color_index=color_index,
                    histogram=detection_hists[det_index],
                    first_frame=frame_index,
                    last_frame=frame_index,
                    trajectory=[],
                    embedding=detection_embeddings[det_index],
                    body_gallery=([detection_embeddings[det_index]] if detection_embeddings[det_index] is not None and not detection_occluded[det_index] else []),
                    first_bbox=list(detection["bbox"]),
                    kalman=BoxKalmanFilter(detection["bbox"]),
                    kalman_frame=frame_index,
                    last_score=float(detection["score"]),
                    linked_from_track_id=donor_id,
                    observed_frames=[],
                    appearance_signature=detection_signatures[det_index],
                )
                self.all_tracks[track_id] = self.tracks[track_id]
            else:
                track_id, is_reidentified = assignment
            track = self.tracks[track_id]
            if track_id in recolor_track_ids:
                track.color_index = self.allocate_color_index(
                    frame_index, used_colors
                )
                recolor_track_ids.remove(track_id)
                self.prevented_color_conflicts += 1
            used_colors.add(track.color_index)
            if assignment is not None:
                track.hits += 1
            previous_center = center_of_bbox(track.bbox)
            frame_gap = max(1, frame_index - track.last_frame)
            current_center = center_of_bbox(detection["bbox"])
            observed_velocity = (
                (current_center[0] - previous_center[0]) / frame_gap,
                (current_center[1] - previous_center[1]) / frame_gap,
            )
            track.velocity = (
                track.velocity[0] * 0.65 + observed_velocity[0] * 0.35,
                track.velocity[1] * 0.65 + observed_velocity[1] * 0.35,
            )
            track.bbox = detection["bbox"]
            if track.kalman is None:
                track.kalman = BoxKalmanFilter(detection["bbox"])
            else:
                track.kalman.update(detection["bbox"])
            track.kalman_frame = frame_index
            track.missing = 0
            track.last_frame = frame_index
            track.last_score = float(detection["score"])
            if detection_occluded[det_index] and detection["score"] < 0.88:
                self.review_frames.append((frame_index, track_id, "遮挡且姿态置信度偏低"))
            if track.observed_frames is None:
                track.observed_frames = []
            track.observed_frames.append(frame_index)
            if detection_poses[det_index] is not None:
                if track.pose_descriptor is None:
                    track.pose_descriptor = detection_poses[det_index]
                else:
                    track.pose_descriptor = (
                        track.pose_descriptor * 0.78
                        + detection_poses[det_index] * 0.22
                    )
            if is_reidentified:
                self.reidentified_tracks += 1
            if detection_hists[det_index] is not None and (
                track.histogram is None or not detection_occluded[det_index]
            ):
                if track.histogram is None:
                    track.histogram = detection_hists[det_index]
                else:
                    track.histogram = (
                        track.histogram * 0.82
                        + detection_hists[det_index] * 0.18
                    )
            if detection_embeddings[det_index] is not None and (
                track.embedding is None
                or (
                    not detection_occluded[det_index]
                    and detection["score"] >= 0.82
                )
            ):
                if track.embedding is None:
                    track.embedding = detection_embeddings[det_index]
                else:
                    track.embedding = (
                        track.embedding * 0.88
                        + detection_embeddings[det_index] * 0.12
                    )
                    norm = float(np.linalg.norm(track.embedding))
                    if norm > 1e-8:
                        track.embedding = track.embedding / norm
                if not detection_occluded[det_index] and detection["score"] >= 0.82:
                    if track.body_gallery is None:
                        track.body_gallery = []
                    feature = detection_embeddings[det_index]
                    if not track.body_gallery or min(
                        cosine_distance(feature, old) for old in track.body_gallery
                    ) > 0.08:
                        track.body_gallery.append(feature)
                    track.body_gallery = track.body_gallery[-5:]
            if detection_signatures[det_index] is not None and (
                track.appearance_signature is None
                or not detection_occluded[det_index]
            ):
                if track.appearance_signature is None:
                    track.appearance_signature = detection_signatures[det_index]
                else:
                    track.appearance_signature = (
                        track.appearance_signature * 0.88
                        + detection_signatures[det_index] * 0.12
                    )
            if detection_faces[det_index] and detection["score"] >= 0.82:
                if track.face_gallery is None:
                    track.face_gallery = []
                for feature in detection_faces[det_index]:
                    if not track.face_gallery or min(
                        cosine_distance(feature, old) for old in track.face_gallery
                    ) > 0.10:
                        track.face_gallery.append(feature)
                track.face_gallery = track.face_gallery[-5:]

            keypoints = np.asarray(
                detection["keypoints"],
                dtype=np.float32,
            )
            scores = np.asarray(
                detection["kp_scores"],
                dtype=np.float32,
            )
            if (
                track.smoothed_keypoints is not None
                and track.smoothed_scores is not None
                and track.smoothed_keypoints.shape == keypoints.shape
                and frame_gap <= 2
            ):
                valid = (scores >= 0.35) & (
                    track.smoothed_scores >= 0.35
                )
                smoothed = keypoints.copy()
                smoothed[valid] = (
                    keypoints[valid] * 0.68
                    + track.smoothed_keypoints[valid] * 0.32
                )
            else:
                smoothed = keypoints.copy()
            track.smoothed_keypoints = smoothed
            track.smoothed_scores = scores
            detection["keypoints"] = smoothed.tolist()
            if track.trajectory is None:
                track.trajectory = []
            if frame_index % 3 == 0:
                track.trajectory.append(
                    [frame_index]
                    + [round(float(value), 2) for value in detection["bbox"]]
                )
            box = detection["bbox"]
            area_ratio = max(0.0, box[2] - box[0]) * max(
                0.0, box[3] - box[1]
            ) / max(1.0, frame_shape[0] * frame_shape[1])
            crop = detection_crops[det_index]
            sharpness = 0.0
            if crop is not None and crop.size:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                sharpness = min(500.0, cv2.Laplacian(gray, cv2.CV_64F).var())
            quality = (
                float(detection["score"])
                * min(1.0, area_ratio * 6.0)
                * (0.55 + 0.45 * min(1.0, sharpness / 120.0))
            )
            if crop is not None and quality > track.best_quality:
                track.best_quality = quality
                track.best_crop = crop
            detection["track_id"] = track_id
            detection["color"] = PALETTE[track.color_index]
            detection["reidentified"] = is_reidentified
            tracked_detections.append(detection)

        self.tracks = {
            track_id: track
            for track_id, track in self.tracks.items()
            if max(0, frame_index - track.last_frame)
            <= self.reid_gap_frames
        }
        return tracked_detections

    def finalize_tracklets(self) -> dict[int, int]:
        """Conservatively join fragmented tracklets and assign final colors.

        This offline pass is intentionally stricter than online association.
        A false split is preferable to merging two different actors.
        """
        stable = [
            track for track in self.all_tracks.values()
            if track.hits >= self.confirmation_hits
            and track.last_frame - track.first_frame >= 2
        ]
        parent = {track.track_id: track.track_id for track in stable}
        members = {track.track_id: [track] for track in stable}

        def find(track_id: int) -> int:
            while parent[track_id] != track_id:
                parent[track_id] = parent[parent[track_id]]
                track_id = parent[track_id]
            return track_id

        def intervals_overlap(first: list[Track], second: list[Track]) -> bool:
            first_frames = {
                frame for track in first for frame in (track.observed_frames or [])
            }
            second_frames = {
                frame for track in second for frame in (track.observed_frames or [])
            }
            if first_frames and second_frames:
                return bool(first_frames & second_frames)
            return any(
                a.first_frame <= b.last_frame and b.first_frame <= a.last_frame
                for a in first for b in second
            )

        for track in stable:
            linked_id = track.linked_from_track_id
            if linked_id is None or linked_id not in parent:
                continue
            first_root = find(linked_id)
            second_root = find(track.track_id)
            if first_root == second_root:
                continue
            if intervals_overlap(members[first_root], members[second_root]):
                continue
            parent[second_root] = first_root
            members[first_root].extend(members.pop(second_root))
            self.tracklet_merges += 1

        candidates: list[tuple[float, int, int]] = []
        for first in stable:
            for second in stable:
                if first.track_id >= second.track_id:
                    continue
                first_seen = set(first.observed_frames or [])
                second_seen = set(second.observed_frames or [])
                if first_seen and second_seen and first_seen & second_seen:
                    continue
                bridged_gap = False
                if first_seen and second_seen:
                    first_min, first_max = min(first_seen), max(first_seen)
                    second_min, second_max = min(second_seen), max(second_seen)
                    bridged_gap = (
                        first_min < second_min
                        and first_max > second_max
                    ) or (
                        second_min < first_min
                        and second_max > first_max
                    )
                separated = (
                    first.last_frame < second.first_frame
                    or second.last_frame < first.first_frame
                )
                earlier, later = (
                    (first, second)
                    if first.first_frame <= second.first_frame
                    else (second, first)
                )
                if separated:
                    if earlier.last_frame >= later.first_frame:
                        earlier, later = later, earlier
                    gap = later.first_frame - earlier.last_frame
                else:
                    frames_a = first_seen or {first.first_frame, first.last_frame}
                    frames_b = second_seen or {second.first_frame, second.last_frame}
                    gap = min(abs(a - b) for a in frames_a for b in frames_b)
                if gap > self.reid_gap_frames:
                    continue
                appearance = cosine_distance(earlier.embedding, later.embedding)
                histogram = 1.0
                if earlier.histogram is not None and later.histogram is not None:
                    histogram = cv2.compareHist(
                        earlier.histogram,
                        later.histogram,
                        cv2.HISTCMP_BHATTACHARYYA,
                    )
                signature = self.signature_distance(
                    earlier.appearance_signature,
                    later.appearance_signature,
                )
                first_box = later.first_bbox or later.bbox
                motion = self.local_motion_distance(first_box, earlier.bbox)
                if bridged_gap:
                    # A sparse long-lived track can disappear during a full
                    # occlusion and resume afterwards. Treat a short track
                    # entirely inside that observation gap as a continuation
                    # when its torso signature agrees; otherwise one actor
                    # visibly changes colour for the duration of the gap.
                    appearance_limit = 0.90
                    histogram_limit = 0.95
                    signature_limit = 0.20
                    motion_limit = 2.20
                elif not separated:
                    appearance_limit = 0.24
                    histogram_limit = 0.48
                    signature_limit = 0.42
                    motion_limit = float("inf")
                elif gap <= self.continuous_gap_frames:
                    appearance_limit = 0.62
                    histogram_limit = 0.76
                    signature_limit = 0.82
                    motion_limit = 1.40
                elif gap <= self.active_gap_frames:
                    appearance_limit = 0.42
                    histogram_limit = 0.62
                    signature_limit = 0.66
                    motion_limit = 2.8
                else:
                    appearance_limit = 0.28
                    histogram_limit = 0.50
                    signature_limit = 0.52
                    motion_limit = 3.4
                if (
                    appearance > appearance_limit
                    or histogram > histogram_limit
                    or signature > signature_limit
                ):
                    continue
                strong_scale_invariant_match = (
                    appearance <= 0.46
                    and histogram <= 0.68
                    and signature <= 0.72
                )
                if motion > motion_limit and not strong_scale_invariant_match:
                    continue
                earlier_area = max(
                    1.0,
                    (earlier.bbox[2] - earlier.bbox[0])
                    * (earlier.bbox[3] - earlier.bbox[1]),
                )
                later_area = max(
                    1.0,
                    (first_box[2] - first_box[0])
                    * (first_box[3] - first_box[1]),
                )
                size_penalty = abs(math.log(later_area / earlier_area))
                if size_penalty > 1.0 and not strong_scale_invariant_match:
                    continue
                score = (
                    appearance * 2.4
                    + histogram * 0.35
                    + signature * 0.58
                    + min(motion, 3.0) * 0.10
                    + min(size_penalty, 2.0) * 0.12
                    + gap / max(1.0, self.reid_gap_frames) * 0.08
                )
                candidates.append((score, earlier.track_id, later.track_id))

        for _, first_id, second_id in sorted(candidates):
            first_root = find(first_id)
            second_root = find(second_id)
            if first_root == second_root:
                continue
            if intervals_overlap(members[first_root], members[second_root]):
                continue
            parent[second_root] = first_root
            members[first_root].extend(members.pop(second_root))
            self.tracklet_merges += 1

        groups = list(members.values())
        groups.sort(key=lambda group: min(track.first_frame for track in group))
        group_frames = [
            {
                frame for track in group for frame in (track.observed_frames or [])
            }
            for group in groups
        ]
        for index, frames in enumerate(group_frames):
            if frames:
                continue
            group = groups[index]
            first_frame = min(track.first_frame for track in group)
            last_frame = max(track.last_frame for track in group)
            group_frames[index] = set(range(first_frame, last_frame + 1))

        # Color the actual co-visibility graph.  This is more accurate than
        # reserving colors for a whole first..last interval with missed frames.
        adjacency = {index: set() for index in range(len(groups))}
        for first_index in range(len(groups)):
            for second_index in range(first_index + 1, len(groups)):
                if group_frames[first_index] & group_frames[second_index]:
                    adjacency[first_index].add(second_index)
                    adjacency[second_index].add(first_index)
        group_colors: dict[int, int] = {}

        def color_graph() -> bool:
            if len(group_colors) == len(groups):
                return True
            uncolored = [index for index in range(len(groups)) if index not in group_colors]
            node = max(
                uncolored,
                key=lambda index: (
                    len({group_colors[n] for n in adjacency[index] if n in group_colors}),
                    len(adjacency[index]),
                ),
            )
            occupied = {
                group_colors[neighbor]
                for neighbor in adjacency[node]
                if neighbor in group_colors
            }
            for color in range(len(PALETTE)):
                if color in occupied:
                    continue
                group_colors[node] = color
                if color_graph():
                    return True
                del group_colors[node]
            return False

        if len(groups) <= len(PALETTE):
            group_colors.update(
                {index: index for index in range(len(groups))}
            )
            colorable = True
        else:
            colorable = color_graph()
        if not colorable:
            group_colors.clear()
            self.identity_warnings.append(
                f"同一画面的人物关系超过 {len(PALETTE)} 色可稳定区分范围。"
            )

        color_map: dict[int, int] = {}
        for group_index, group in enumerate(groups):
            first_frame = min(track.first_frame for track in group)
            last_frame = max(track.last_frame for track in group)
            preferred = group_colors.get(group_index, group_index % len(PALETTE))
            representative = max(group, key=lambda track: track.hits)
            for track in group:
                track.color_index = preferred
                color_map[track.track_id] = preferred
                if track is representative:
                    continue
                representative.hits += track.hits
                representative.first_frame = min(
                    representative.first_frame, track.first_frame
                )
                representative.last_frame = max(
                    representative.last_frame, track.last_frame
                )
                representative.trajectory = sorted(
                    (representative.trajectory or []) + (track.trajectory or []),
                    key=lambda point: point[0],
                )
                representative.observed_frames = sorted(
                    set(representative.observed_frames or [])
                    | set(track.observed_frames or [])
                )
                if track.best_quality > representative.best_quality:
                    representative.best_quality = track.best_quality
                    representative.best_crop = track.best_crop
                track.hits = 0

        if len(groups) > len(PALETTE) and not colorable:
            self.identity_warnings.append(
                f"检测到 {len(groups)} 个有效人物轨迹，超过 {len(PALETTE)} 色映射容量。"
            )
        self.final_track_count = len(groups)
        self.last_color_map = color_map
        return color_map


class FaceTracker:
    def __init__(self, fps: float = 30.0):
        self.centers: dict[int, tuple[float, float, int]] = {}
        self.next_id = 1
        self.max_missing = max(2, int(round(fps * 2.0)))

    def update(self, faces: list[list[list[float]]]) -> list[int]:
        face_centers = []
        for face in faces:
            points = np.asarray(face, dtype=np.float32)
            face_centers.append((float(points[:, 0].mean()), float(points[:, 1].mean())))
        candidates = []
        for face_index, center in enumerate(face_centers):
            for track_id, (x, y, _) in self.centers.items():
                distance = math.hypot(center[0] - x, center[1] - y)
                if distance < 0.22:
                    candidates.append((distance, face_index, track_id))
        candidates.sort()
        assigned_faces: set[int] = set()
        assigned_tracks: set[int] = set()
        result: dict[int, int] = {}
        for _, face_index, track_id in candidates:
            if face_index in assigned_faces or track_id in assigned_tracks:
                continue
            result[face_index] = track_id
            assigned_faces.add(face_index)
            assigned_tracks.add(track_id)
        updated: dict[int, tuple[float, float, int]] = {}
        for face_index, center in enumerate(face_centers):
            track_id = result.get(face_index)
            if track_id is None:
                track_id = self.next_id
                self.next_id += 1
                result[face_index] = track_id
            updated[track_id] = (center[0], center[1], 0)
        for track_id, (x, y, missing) in self.centers.items():
            if track_id not in updated and missing < self.max_missing:
                updated[track_id] = (x, y, missing + 1)
        self.centers = updated
        return [result[index] for index in range(len(faces))]


def draw_pose(frame: np.ndarray, detections: list[dict[str, Any]]) -> None:
    scale = max(0.75, min(frame.shape[:2]) / 720.0)
    outer_width = max(4, int(round(6 * scale)))
    inner_width = max(2, int(round(3 * scale)))
    joint_outer = max(4, int(round(6 * scale)))
    joint_inner = max(2, int(round(3 * scale)))
    for detection in detections:
        main_color = tuple(int(value) for value in detection["color"])
        outline_color = darker_color(main_color, 0.42)
        keypoints = detection["keypoints"]
        scores = detection["kp_scores"]
        for start, end in COCO_BONES:
            if scores[start] >= 0.5 and scores[end] >= 0.5:
                p1 = tuple(int(round(v)) for v in keypoints[start])
                p2 = tuple(int(round(v)) for v in keypoints[end])
                cv2.line(
                    frame,
                    p1,
                    p2,
                    outline_color,
                    outer_width,
                    cv2.LINE_AA,
                )
                cv2.line(
                    frame,
                    p1,
                    p2,
                    main_color,
                    inner_width,
                    cv2.LINE_AA,
                )
        for index, point in enumerate(keypoints):
            if scores[index] >= 0.5:
                p = tuple(int(round(v)) for v in point)
                cv2.circle(
                    frame,
                    p,
                    joint_outer,
                    outline_color,
                    -1,
                    cv2.LINE_AA,
                )
                cv2.circle(frame, p, joint_inner, main_color, -1, cv2.LINE_AA)


def face_center_pixels(
    face: list[list[float]], width: int, height: int
) -> tuple[float, float]:
    points = np.asarray(face, dtype=np.float32)
    return float(points[:, 0].mean() * width), float(points[:, 1].mean() * height)


def face_color(
    face: list[list[float]],
    detections: list[dict[str, Any]],
    fallback_id: int,
    width: int,
    height: int,
) -> tuple[int, int, int]:
    cx, cy = face_center_pixels(face, width, height)
    best = None
    best_area = float("inf")
    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        margin_x = (x2 - x1) * 0.12
        margin_y = (y2 - y1) * 0.12
        if x1 - margin_x <= cx <= x2 + margin_x and y1 - margin_y <= cy <= y2 + margin_y:
            area = (x2 - x1) * (y2 - y1)
            if area < best_area:
                best = detection
                best_area = area
    if best is not None:
        return tuple(best["color"])
    return color_for_track(fallback_id)


def draw_faces(
    frame: np.ndarray,
    faces: list[list[list[float]]],
    face_ids: list[int],
    detections: list[dict[str, Any]],
) -> None:
    height, width = frame.shape[:2]
    for face, face_id in zip(faces, face_ids):
        if not face:
            continue
        color = face_color(
            face, detections, face_id, width, height
        )
        points = np.asarray(face, dtype=np.float32)
        z_values = points[:, 2]
        z_low, z_high = np.percentile(z_values, (5, 95))
        z_span = max(1e-6, z_high - z_low)
        for index, (x, y, z) in enumerate(points):
            px = int(round(x * width))
            py = int(round(y * height))
            if not (0 <= px < width and 0 <= py < height):
                continue
            proximity = 1.0 - float(np.clip((z - z_low) / z_span, 0, 1))
            point_color = tuple(
                int(np.clip(channel * (0.65 + 0.35 * proximity), 0, 255))
                for channel in color
            )
            radius = 2 if index >= 468 else 1
            cv2.circle(frame, (px, py), radius, point_color, -1, cv2.LINE_AA)


def pastel_depth_background(depth_gray: np.ndarray) -> np.ndarray:
    depth = depth_gray.astype(np.float32) / 255.0
    # DepthEstimator 已通过跨帧平滑的 2%~98% 分位数自适应深度范围。
    # 这里保留近亮远暗，同时扩大灰阶跨度，避免浅色人物融入浅色背景。
    contrast_depth = np.power(np.clip(depth, 0.0, 1.0), 0.82)
    luminance = 120.0 + contrast_depth * 124.0
    blue = np.clip(luminance + 3.0, 0, 255)
    green = np.clip(luminance, 0, 255)
    red = np.clip(luminance + 2.0, 0, 255)
    return np.stack((blue, green, red), axis=2).astype(np.uint8)


def draw_character_index(
    frame: np.ndarray,
    detections: list[dict[str, Any]],
) -> np.ndarray:
    indexed = cv2.convertScaleAbs(frame, alpha=0.30, beta=155)
    draw_pose(indexed, detections)
    return indexed


def export_character_assets(
    output_dir: Path,
    tracker: PersonTracker,
    fps: float,
    frame_size: tuple[int, int],
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    def write_jpeg(path: Path, image: np.ndarray, quality: int) -> None:
        ok, encoded = cv2.imencode(
            ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality]
        )
        if not ok:
            raise RuntimeError(f"无法编码人物截图：{path.name}")
        encoded.tofile(str(path))

    def load_font(size: int):
        candidates = [
            Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "msyh.ttc",
            Path("/System/Library/Fonts/PingFang.ttc"),
            Path("/System/Library/Fonts/STHeiti Medium.ttc"),
            Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        ]
        for candidate in candidates:
            if candidate.exists():
                return ImageFont.truetype(str(candidate), size), True
        return ImageFont.load_default(), False

    output_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    crops: list[tuple[str, str, tuple[int, int, int], np.ndarray]] = []
    best_by_color: dict[int, Track] = {}
    for track in tracker.all_tracks.values():
        if (
            track.hits < tracker.confirmation_hits
            or track.last_frame - track.first_frame < 2
        ):
            continue
        previous = best_by_color.get(track.color_index)
        if previous is None or track.hits > previous.hits:
            best_by_color[track.color_index] = track
    stable_tracks = list(best_by_color.values())
    stable_tracks.sort(key=lambda track: (track.color_index, track.first_frame))
    for track in stable_tracks[: len(PALETTE)]:
        track_id = track.track_id
        metadata = color_metadata_for_index(track.color_index)
        color = PALETTE[track.color_index]
        entry = {
            **metadata,
            "first_frame": track.first_frame,
            "last_frame": track.last_frame,
            "first_time_seconds": round(track.first_frame / fps, 3),
            "last_time_seconds": round(track.last_frame / fps, 3),
            "trajectory_sample_every_frames": 3,
            "trajectory": track.trajectory or [],
        }
        entries.append(entry)
        if track.best_crop is None or not track.best_crop.size:
            continue
        crop = track.best_crop
        color_name_zh = metadata["color_name_zh"]
        full_path = output_dir / f"{color_name_zh}人物_全身.jpg"
        write_jpeg(full_path, crop, 94)
        face_height = max(1, int(crop.shape[0] * 0.43))
        face_crop = crop[:face_height]
        write_jpeg(
            output_dir / f"{color_name_zh}人物_脸部.jpg",
            face_crop,
            94,
        )
        crops.append(
            (
                color_name_zh,
                metadata["color_name_en"],
                color,
                crop,
            )
        )

    payload = {
        "version": 2,
        "mapping_policy": "stable_named_color_by_first_appearance",
        "frame_width": frame_size[0],
        "frame_height": frame_size[1],
        "fps": fps,
        "maximum_distinct_colors": len(PALETTE),
        "characters": entries,
        "notes": [
            "同一人物在骨架颜色索引视频中保持同一种动态骨架颜色。",
            "人物长时间离场、硬切镜头或严重遮挡后可能分配新的颜色，以避免错误合并。",
            f"颜色映射最多保留 {len(PALETTE)} 种高区分度颜色。",
        ],
    }
    (output_dir / "character_map.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not crops:
        return
    cell_width, cell_height = 320, 420
    columns = min(3, len(crops))
    rows = math.ceil(len(crops) / columns)
    sheet = np.full(
        (rows * cell_height, columns * cell_width, 3),
        (242, 238, 244),
        dtype=np.uint8,
    )
    labels: list[tuple[int, int, int, str, str]] = []
    for index, (color_name_zh, color_name_en, color, crop) in enumerate(crops):
        row, column = divmod(index, columns)
        x0, y0 = column * cell_width, row * cell_height
        available_width, available_height = 280, 330
        scale = min(
            available_width / crop.shape[1],
            available_height / crop.shape[0],
        )
        resized = cv2.resize(
            crop,
            (
                max(1, int(crop.shape[1] * scale)),
                max(1, int(crop.shape[0] * scale)),
            ),
            interpolation=cv2.INTER_AREA,
        )
        px = x0 + (cell_width - resized.shape[1]) // 2
        py = y0 + 18 + (available_height - resized.shape[0]) // 2
        sheet[py : py + resized.shape[0], px : px + resized.shape[1]] = resized
        cv2.rectangle(
            sheet,
            (x0 + 18, y0 + 360),
            (x0 + cell_width - 18, y0 + 404),
            color,
            -1,
            cv2.LINE_AA,
        )
        labels.append((x0 + 18, y0 + 360, cell_width - 36, color_name_zh, color_name_en))

    pil_sheet = Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_sheet)
    font, supports_chinese = load_font(25)
    for x, y, width, color_name_zh, color_name_en in labels:
        text = f"{color_name_zh}人物" if supports_chinese else f"{color_name_en} person"
        bounds = draw.textbbox((0, 0), text, font=font)
        text_width = bounds[2] - bounds[0]
        text_height = bounds[3] - bounds[1]
        draw.text(
            (x + (width - text_width) / 2, y + (44 - text_height) / 2 - bounds[1]),
            text,
            font=font,
            fill=(22, 24, 30),
        )
    sheet = cv2.cvtColor(np.asarray(pil_sheet), cv2.COLOR_RGB2BGR)
    write_jpeg(output_dir / "人物颜色对应表.jpg", sheet, 95)


def read_face_records(path: Path) -> Iterator[list[dict[str, Any]]]:
    if not path.exists():
        while True:
            yield []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            payload = json.loads(line)
            records = payload.get("faces", [])
            yield [item if isinstance(item, dict) else {"points": item} for item in records]
    while True:
        yield []


def read_face_cache(path: Path) -> Iterator[list[list[list[float]]]]:
    for records in read_face_records(path):
        yield [item.get("points", []) for item in records]


def write_identity_review(
    path: Path,
    tracker: PersonTracker,
    color_map: dict[int, int],
    fps: float,
) -> None:
    """Persist only review metadata; no face embedding is exposed to the UI."""
    events = sorted(tracker.review_frames)
    segments: list[dict[str, Any]] = []
    for frame, track_id, reason in events:
        if segments and segments[-1]["track_id"] == track_id and frame <= segments[-1]["end_frame"] + max(2, int(fps * 0.35)):
            segments[-1]["end_frame"] = frame
        else:
            segments.append({"track_id": track_id, "start_frame": frame, "end_frame": frame, "reason": reason})
    segments = [
        {
            **item,
            "start_seconds": round(item["start_frame"] / fps, 3),
            "end_seconds": round((item["end_frame"] + 1) / fps, 3),
            "color_index": color_map.get(item["track_id"]),
        }
        for item in segments
        if item["end_frame"] - item["start_frame"] >= 2
    ][:24]
    tracks = [
        {
            "track_id": track_id,
            "color_index": color_map.get(track_id),
            "start_frame": track.first_frame,
            "end_frame": track.last_frame,
            "face_anchor_count": len(track.face_gallery or []),
            "body_samples": min(track.hits, 5),
        }
        for track_id, track in tracker.all_tracks.items()
        if track_id in color_map
    ]
    previous = {}
    if path.exists():
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous = {}
    path.write_text(json.dumps({
        "version": 1,
        "review_segments": segments,
        "tracks": tracks,
        "corrections": previous.get("corrections", []),
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def create_encoder(
    ffmpeg: Path, output: Path, width: int, height: int, fps: float
) -> Any:
    command = [
        str(ffmpeg),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
        "-an",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    return __import__("subprocess").Popen(
        command,
        stdin=__import__("subprocess").PIPE,
        stdout=__import__("subprocess").DEVNULL,
        stderr=__import__("subprocess").PIPE,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output")
    parser.add_argument(
        "--mode",
        choices=["depth", "pose", "depth_pose", "face", "all"],
    )
    parser.add_argument("--batch-config")
    parser.add_argument("--models", required=True)
    parser.add_argument("--ffmpeg", required=True)
    parser.add_argument("--face-cache", required=True)
    parser.add_argument("--character-dir", required=True)
    parser.add_argument("--index-output", required=True)
    parser.add_argument("--identity-overrides")
    args = parser.parse_args()

    input_path = Path(args.input)
    models_dir = Path(args.models)
    ffmpeg_path = Path(args.ffmpeg)
    if not input_path.exists() or not ffmpeg_path.exists():
        raise FileNotFoundError("输入视频或 ffmpeg 不存在")
    if args.batch_config:
        batch_payload = json.loads(
            Path(args.batch_config).read_text(encoding="utf-8")
        )
        output_paths = {
            mode: Path(path)
            for mode, path in batch_payload.get("outputs", {}).items()
            if mode in {"depth", "pose", "depth_pose", "face", "all"}
        }
    elif args.mode and args.output:
        output_paths = {args.mode: Path(args.output)}
    else:
        raise ValueError("必须提供 --mode/--output 或 --batch-config")
    if not output_paths:
        raise ValueError("没有可处理的输出模式")
    modes = list(output_paths)
    for path in output_paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError("OpenCV 无法打开输入视频")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if fps <= 0:
        fps = 30.0
    if width <= 0 or height <= 0:
        ok, first_frame = capture.read()
        if not ok:
            raise RuntimeError("无法读取第一帧")
        height, width = first_frame.shape[:2]
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

    needs_depth = any(
        mode in {"depth", "depth_pose", "face", "all"} for mode in modes
    )
    needs_pose = any(
        mode in {"pose", "depth_pose", "all"} for mode in modes
    )
    needs_face = any(mode in {"face", "all"} for mode in modes)
    device = select_device() if needs_depth or needs_pose else None
    if device is not None:
        emit(0.01, f"正在加载 PyTorch 模型（{device.type.upper()}）")

    character_dir = Path(args.character_dir)
    character_dir.mkdir(parents=True, exist_ok=True)
    tracking_cache_path = character_dir / ".tracking_cache.jsonl.gz"
    identity_overrides_path = Path(args.identity_overrides) if args.identity_overrides else None
    identity_overrides: list[dict[str, Any]] = []
    if identity_overrides_path and identity_overrides_path.exists():
        try:
            identity_overrides = json.loads(identity_overrides_path.read_text(encoding="utf-8")).get("corrections", [])
        except (OSError, json.JSONDecodeError):
            identity_overrides = []
    person_tracker = PersonTracker(fps, enable_camera_motion=False)
    final_color_map: dict[int, int] = {}
    skeleton_detected_frames = 0
    face_detected_frames = 0
    max_people = 0
    duplicate_skeletons_suppressed = 0
    reid_embeddings = 0

    # Identity analysis is deliberately completed before rendering.  This lets
    # fragmented tracklets share one final color from their very first frame.
    face_analysis_frames = read_face_records(Path(args.face_cache)) if needs_pose else None
    if needs_pose:
        emit(0.02, "正在加载轻量 BoT-SORT 与人物重识别模型")
        reid_encoder = ReIDEncoder(models_dir / "reid" / "osnet_x0_25_msmt17.pth")
        pose_estimator = PoseEstimator(models_dir, device)
        person_tracker = PersonTracker(
            fps,
            reid_encoder=reid_encoder,
            enable_camera_motion=True,
        )
        analysed = 0
        try:
            with gzip.open(tracking_cache_path, "wt", encoding="utf-8") as cache:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if frame.shape[1] != width or frame.shape[0] != height:
                        frame = cv2.resize(
                            frame, (width, height), interpolation=cv2.INTER_LINEAR
                        )
                    detections = person_tracker.update(
                        pose_estimator.infer(frame),
                        frame,
                        analysed,
                        next(face_analysis_frames, []) if face_analysis_frames else [],
                    )
                    cache.write(
                        json.dumps(
                            {
                                "detections": [
                                    {
                                        "score": detection["score"],
                                        "bbox": detection["bbox"],
                                        "keypoints": detection["keypoints"],
                                        "kp_scores": detection["kp_scores"],
                                        "track_id": detection["track_id"],
                                    }
                                    for detection in detections
                                ]
                            },
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
                    if detections:
                        skeleton_detected_frames += 1
                    max_people = max(max_people, len(detections))
                    analysed += 1
                    if analysed == 1 or analysed % 3 == 0:
                        denominator = frame_count if frame_count > 0 else analysed + 1
                        emit(
                            min(0.50, 0.02 + analysed / denominator * 0.48),
                            f"正在分析人物身份 {analysed}/{frame_count or '?'} 帧"
                            + f" · 最多 {max_people} 人",
                        )
        finally:
            capture.release()
        duplicate_skeletons_suppressed = (
            pose_estimator.duplicate_skeletons_suppressed
        )
        final_color_map = person_tracker.finalize_tracklets()
        for correction in identity_overrides:
            try:
                track_id = int(correction["track_id"])
                color_index = int(correction["color_index"])
                if track_id in final_color_map and 0 <= color_index < len(PALETTE):
                    final_color_map[track_id] = color_index
            except (KeyError, TypeError, ValueError):
                continue
        write_identity_review(
            character_dir / "identity_review.json",
            person_tracker,
            final_color_map,
            fps,
        )
        reid_embeddings = reid_encoder.embedding_count
        person_tracker.reid_encoder = None
        del pose_estimator
        del reid_encoder
        try:
            import torch

            if device is not None and device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception:
            pass
        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            raise RuntimeError("无法重新打开输入视频进行最终渲染")

    depth_estimator = None
    if needs_depth:
        emit(0.51 if needs_pose else 0.02, "正在加载深度模型")
        depth_estimator = DepthEstimator(
            models_dir / "depth-anything-v2-small", device
        )

    tracking_frames: Iterator[dict[str, Any]] | None = None
    tracking_handle = None
    if needs_pose:
        tracking_handle = gzip.open(tracking_cache_path, "rt", encoding="utf-8")
        tracking_frames = (json.loads(line) for line in tracking_handle)
    face_frames = read_face_cache(Path(args.face_cache)) if needs_face else None
    face_tracker = FaceTracker(fps)
    encoders = {
        mode: create_encoder(ffmpeg_path, path, width, height, fps)
        for mode, path in output_paths.items()
    }
    index_encoder = None
    if needs_pose:
        index_encoder = create_encoder(
            ffmpeg_path, Path(args.index_output), width, height, fps
        )
    processed = 0
    auto_hidden: dict[int, list[tuple[int, int]]] = {}
    review_file = character_dir / "identity_review.json"
    if review_file.exists():
        try:
            for item in json.loads(review_file.read_text(encoding="utf-8")).get("review_segments", []):
                auto_hidden.setdefault(int(item["track_id"]), []).append((int(item["start_frame"]), int(item["end_frame"])))
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            auto_hidden = {}
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(
                    frame, (width, height), interpolation=cv2.INTER_LINEAR
                )

            depth_gray = depth_estimator.infer(frame) if depth_estimator else None
            detections: list[dict[str, Any]] = []
            if tracking_frames is not None:
                cached = next(tracking_frames, {"detections": []})
                for detection in cached.get("detections", []):
                    color_index = final_color_map.get(int(detection["track_id"]))
                    if color_index is None:
                        continue
                    if any(start <= processed <= end for start, end in auto_hidden.get(int(detection["track_id"]), [])):
                        continue
                    detection["color"] = PALETTE[color_index]
                    detections.append(detection)
            faces = next(face_frames) if face_frames is not None else []
            face_ids = face_tracker.update(faces)
            if faces:
                face_detected_frames += 1

            for mode, encoder in encoders.items():
                if mode in {"face", "all"} and depth_gray is not None:
                    rendered = pastel_depth_background(depth_gray)
                elif mode in {"depth", "depth_pose"} and depth_gray is not None:
                    rendered = cv2.cvtColor(depth_gray, cv2.COLOR_GRAY2BGR)
                else:
                    rendered = frame.copy()
                if mode in {"pose", "depth_pose", "all"}:
                    draw_pose(rendered, detections)
                if mode in {"face", "all"}:
                    draw_faces(rendered, faces, face_ids, detections)
                assert encoder.stdin is not None
                encoder.stdin.write(rendered.tobytes())
            if index_encoder is not None:
                indexed = draw_character_index(frame, detections)
                assert index_encoder.stdin is not None
                index_encoder.stdin.write(indexed.tobytes())
            processed += 1
            if processed == 1 or processed % 3 == 0:
                denominator = frame_count if frame_count > 0 else processed + 1
                start = 0.52 if needs_pose else 0.03
                span = 0.47 if needs_pose else 0.96
                emit(
                    min(0.99, start + processed / denominator * span),
                    f"正在渲染 {processed}/{frame_count or '?'} 帧"
                    + (f" · 最多 {max_people} 人" if needs_pose else ""),
                )
    finally:
        capture.release()
        if tracking_handle is not None:
            tracking_handle.close()
        for mode, encoder in encoders.items():
            if encoder.stdin is not None:
                encoder.stdin.close()
            stderr = (
                encoder.stderr.read().decode("utf-8", errors="replace")
                if encoder.stderr
                else ""
            )
            return_code = encoder.wait()
            if return_code != 0:
                raise RuntimeError(f"{mode} 视频编码失败：{stderr[-2000:]}")
        if index_encoder is not None:
            if index_encoder.stdin is not None:
                index_encoder.stdin.close()
            index_stderr = (
                index_encoder.stderr.read().decode("utf-8", errors="replace")
                if index_encoder.stderr
                else ""
            )
            index_return_code = index_encoder.wait()
            if index_return_code != 0:
                raise RuntimeError(
                    f"人物索引视频编码失败：{index_stderr[-2000:]}"
                )

    if needs_pose:
        export_character_assets(
            Path(args.character_dir),
            person_tracker,
            fps,
            (width, height),
        )
        # Keep the cache for project identity review and correction rerenders.

    all_stats: dict[str, dict[str, Any]] = {}
    for mode, output_path in output_paths.items():
        mode_needs_pose = mode in {"pose", "depth_pose", "all"}
        mode_needs_face = mode in {"face", "all"}
        stats = {
            "mode": mode,
            "frames": processed,
            "fps": fps,
            "width": width,
            "height": height,
            "device": device.type if device is not None else "cpu-no-torch",
            "skeleton_detected_frames": (
                skeleton_detected_frames if mode_needs_pose else 0
            ),
            "face_detected_frames": (
                face_detected_frames if mode_needs_face else 0
            ),
            "pose_detection_coverage": (
                round(skeleton_detected_frames / processed, 4)
                if mode_needs_pose and processed
                else None
            ),
            "face_detection_coverage": (
                round(face_detected_frames / processed, 4)
                if mode_needs_face and processed
                else None
            ),
            "max_people": max_people if mode_needs_pose else 0,
            "tracked_person_count": (
                person_tracker.final_track_count if mode_needs_pose else 0
            ),
            "tracker_backend": (
                "bot_sort_lite_osnet_arcface_v3" if mode_needs_pose else None
            ),
            "face_identity_anchors": (
                sum(len(track.face_gallery or []) for track in person_tracker.all_tracks.values())
                if mode_needs_pose else 0
            ),
            "identity_review_segments": (
                len(person_tracker.review_frames) if mode_needs_pose else 0
            ),
            "duplicate_skeletons_suppressed": (
                duplicate_skeletons_suppressed if mode_needs_pose else 0
            ),
            "skeleton_colors_used": (
                len({
                    track.color_index
                    for track in person_tracker.all_tracks.values()
                    if track.hits >= person_tracker.confirmation_hits
                }) if mode_needs_pose else 0
            ),
            "colors_used": (
                len({
                    track.color_index
                    for track in person_tracker.all_tracks.values()
                    if track.hits >= person_tracker.confirmation_hits
                }) if mode_needs_pose else 0
            ),
            "reidentified_tracks": (
                person_tracker.reidentified_tracks if mode_needs_pose else 0
            ),
            "raw_tracks_created": (
                len(person_tracker.all_tracks) if mode_needs_pose else 0
            ),
            "color_conflicts_prevented": (
                person_tracker.prevented_color_conflicts if mode_needs_pose else 0
            ),
            "color_continuity_transfers": (
                person_tracker.color_transfers if mode_needs_pose else 0
            ),
            "tracklet_merges": (
                person_tracker.tracklet_merges if mode_needs_pose else 0
            ),
            "reid_comparisons": (
                person_tracker.reid_comparisons if mode_needs_pose else 0
            ),
            "reid_embeddings": (
                reid_embeddings if mode_needs_pose else 0
            ),
            "camera_motion_orb_frames": (
                person_tracker.camera_motion.orb_frames
                if mode_needs_pose and person_tracker.camera_motion is not None
                else 0
            ),
            "camera_motion_ecc_frames": (
                person_tracker.camera_motion.ecc_frames
                if mode_needs_pose and person_tracker.camera_motion is not None
                else 0
            ),
            "scene_cuts": (
                person_tracker.camera_motion.scene_cuts
                if mode_needs_pose and person_tracker.camera_motion is not None
                else 0
            ),
            "identity_stability_warnings": (
                person_tracker.identity_warnings if mode_needs_pose else []
            ),
            "face_points": 478 if mode_needs_face else 0,
            "draws_tracking_boxes": False,
            "draws_visible_identifiers": False,
            "render_style": (
                "high_contrast_depth_colored_skeletons_pose_face"
                if mode == "all"
                else (
                    "high_contrast_depth_face_points"
                    if mode == "face"
                    else mode
                )
            ),
        }
        output_path.with_suffix(".stats.json").write_text(
            json.dumps(stats, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        all_stats[mode] = stats
    emit(1, f"画面处理完成：{processed} 帧")
    print(json.dumps({"modes": all_stats}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"CORE_WORKER_ERROR: {exc}", file=sys.stderr, flush=True)
        raise
