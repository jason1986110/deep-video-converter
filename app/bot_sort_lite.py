from __future__ import annotations

"""Small, Windows-friendly building blocks for BoT-SORT style tracking.

The tracker keeps the existing KeypointRCNN detector.  This module only adds
camera-motion compensation, an XYAH Kalman filter, and an OSNet appearance
encoder.  It deliberately avoids the original BoT-SORT YOLOX/FastReID stack.
"""

import importlib.metadata
import importlib.util
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def bbox_to_xyah(box: list[float]) -> np.ndarray:
    width = max(1.0, float(box[2] - box[0]))
    height = max(1.0, float(box[3] - box[1]))
    return np.asarray(
        [
            (box[0] + box[2]) * 0.5,
            (box[1] + box[3]) * 0.5,
            width / height,
            height,
        ],
        dtype=np.float64,
    )


def xyah_to_bbox(value: np.ndarray) -> list[float]:
    center_x, center_y, aspect, height = [float(item) for item in value[:4]]
    height = max(1.0, height)
    width = max(1.0, aspect * height)
    return [
        center_x - width * 0.5,
        center_y - height * 0.5,
        center_x + width * 0.5,
        center_y + height * 0.5,
    ]


class BoxKalmanFilter:
    """Constant-velocity Kalman filter using BoT-SORT's XYAH state."""

    def __init__(self, box: list[float]):
        measurement = bbox_to_xyah(box)
        self.mean = np.r_[measurement, np.zeros(4, dtype=np.float64)]
        height = max(1.0, measurement[3])
        position_std = np.asarray(
            [2 * height / 20, 2 * height / 20, 1e-2, 2 * height / 20]
        )
        velocity_std = np.asarray(
            [10 * height / 160, 10 * height / 160, 1e-5, 10 * height / 160]
        )
        self.covariance = np.diag(np.square(np.r_[position_std, velocity_std]))

    def predict(self, frames: int = 1) -> list[float]:
        dt = float(max(1, frames))
        motion = np.eye(8, dtype=np.float64)
        for index in range(4):
            motion[index, index + 4] = dt
        height = max(1.0, self.mean[3])
        std_position = np.asarray(
            [height / 20, height / 20, 1e-2, height / 20]
        ) * math.sqrt(dt)
        std_velocity = np.asarray(
            [height / 160, height / 160, 1e-5, height / 160]
        ) * math.sqrt(dt)
        motion_covariance = np.diag(
            np.square(np.r_[std_position, std_velocity])
        )
        self.mean = motion @ self.mean
        self.covariance = (
            motion @ self.covariance @ motion.T + motion_covariance
        )
        return xyah_to_bbox(self.mean)

    def update(self, box: list[float]) -> list[float]:
        measurement = bbox_to_xyah(box)
        projection = np.eye(4, 8, dtype=np.float64)
        height = max(1.0, self.mean[3])
        innovation_covariance = np.diag(
            np.square(
                np.asarray([height / 20, height / 20, 0.1, height / 20])
            )
        )
        projected_mean = projection @ self.mean
        projected_covariance = (
            projection @ self.covariance @ projection.T + innovation_covariance
        )
        gain = (
            self.covariance
            @ projection.T
            @ np.linalg.pinv(projected_covariance)
        )
        self.mean = self.mean + gain @ (measurement - projected_mean)
        self.covariance = (
            self.covariance - gain @ projected_covariance @ gain.T
        )
        return xyah_to_bbox(self.mean)

    def apply_affine(self, matrix: np.ndarray) -> None:
        center = np.asarray([self.mean[0], self.mean[1], 1.0])
        transformed = matrix @ center
        linear = matrix[:, :2]
        scale_x = float(np.linalg.norm(linear[:, 0]))
        scale_y = float(np.linalg.norm(linear[:, 1]))
        scale = max(0.5, min(2.0, (scale_x + scale_y) * 0.5))
        self.mean[0] = transformed[0]
        self.mean[1] = transformed[1]
        self.mean[3] = max(1.0, self.mean[3] * scale)
        velocity = linear @ self.mean[4:6]
        self.mean[4:6] = velocity
        self.mean[7] *= scale


def warp_bbox(box: list[float], matrix: np.ndarray) -> list[float]:
    corners = np.asarray(
        [
            [box[0], box[1], 1.0],
            [box[2], box[1], 1.0],
            [box[2], box[3], 1.0],
            [box[0], box[3], 1.0],
        ],
        dtype=np.float64,
    )
    transformed = corners @ matrix.T
    return [
        float(transformed[:, 0].min()),
        float(transformed[:, 1].min()),
        float(transformed[:, 0].max()),
        float(transformed[:, 1].max()),
    ]


class CameraMotionCompensator:
    """ORB global motion estimation with ECC fallback and cut detection."""

    def __init__(self, max_edge: int = 640):
        self.max_edge = max_edge
        self.previous_gray: np.ndarray | None = None
        self.orb = cv2.ORB_create(nfeatures=900, fastThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.orb_frames = 0
        self.ecc_frames = 0
        self.identity_frames = 0
        self.scene_cuts = 0

    def _gray(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edge = max(gray.shape)
        scale = min(1.0, self.max_edge / max(1, edge))
        if scale < 1.0:
            gray = cv2.resize(
                gray,
                (max(1, round(gray.shape[1] * scale)), max(1, round(gray.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )
        return gray, scale

    @staticmethod
    def _valid(matrix: np.ndarray | None, shape: tuple[int, int]) -> bool:
        if matrix is None or matrix.shape != (2, 3) or not np.isfinite(matrix).all():
            return False
        linear = matrix[:, :2]
        scale_x = float(np.linalg.norm(linear[:, 0]))
        scale_y = float(np.linalg.norm(linear[:, 1]))
        translation = math.hypot(float(matrix[0, 2]), float(matrix[1, 2]))
        diagonal = math.hypot(shape[1], shape[0])
        return (
            0.82 <= scale_x <= 1.22
            and 0.82 <= scale_y <= 1.22
            and translation <= diagonal * 0.35
        )

    def update(self, frame: np.ndarray) -> tuple[np.ndarray, bool, str]:
        current, scale = self._gray(frame)
        identity = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        if self.previous_gray is None or self.previous_gray.shape != current.shape:
            self.previous_gray = current
            self.identity_frames += 1
            return identity, False, "identity"

        difference = float(cv2.absdiff(self.previous_gray, current).mean())
        if difference >= 68.0:
            self.previous_gray = current
            self.scene_cuts += 1
            return identity, True, "cut"

        matrix: np.ndarray | None = None
        keypoints_a, descriptors_a = self.orb.detectAndCompute(self.previous_gray, None)
        keypoints_b, descriptors_b = self.orb.detectAndCompute(current, None)
        if descriptors_a is not None and descriptors_b is not None:
            matches = sorted(
                self.matcher.match(descriptors_a, descriptors_b),
                key=lambda match: match.distance,
            )[:180]
            if len(matches) >= 10:
                source = np.float32([keypoints_a[m.queryIdx].pt for m in matches])
                target = np.float32([keypoints_b[m.trainIdx].pt for m in matches])
                estimated, inliers = cv2.estimateAffinePartial2D(
                    source,
                    target,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=3.0,
                    maxIters=1500,
                    confidence=0.995,
                )
                if (
                    inliers is not None
                    and int(inliers.sum()) >= 8
                    and self._valid(estimated, current.shape)
                ):
                    matrix = estimated.astype(np.float64)
                    self.orb_frames += 1

        method = "orb"
        if matrix is None and difference <= 42.0:
            try:
                warp = identity.astype(np.float32)
                criteria = (
                    cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                    20,
                    1e-4,
                )
                _, estimated = cv2.findTransformECC(
                    self.previous_gray,
                    current,
                    warp,
                    cv2.MOTION_AFFINE,
                    criteria,
                    None,
                    3,
                )
                if self._valid(estimated, current.shape):
                    matrix = estimated.astype(np.float64)
                    self.ecc_frames += 1
                    method = "ecc"
            except cv2.error:
                matrix = None

        if matrix is None:
            matrix = identity
            method = "identity"
            self.identity_frames += 1
        elif scale < 1.0:
            matrix[0, 2] /= scale
            matrix[1, 2] /= scale
        self.previous_gray = current
        return matrix, False, method


class ReIDEncoder:
    """CPU OSNet-x0.25 encoder loaded without importing torchreid's datasets."""

    def __init__(self, weights_path: Path):
        import torch

        if not weights_path.exists():
            raise FileNotFoundError(f"人物重识别模型不存在：{weights_path}")
        distribution = importlib.metadata.distribution("torchreid")
        module_path = Path(
            distribution.locate_file("torchreid/reid/models/osnet.py")
        )
        specification = importlib.util.spec_from_file_location(
            "depth_converter_osnet", module_path
        )
        if specification is None or specification.loader is None:
            raise RuntimeError("无法加载 OSNet 模型结构")
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        self.torch = torch
        self.model = module.osnet_x0_25(
            num_classes=4101,
            pretrained=False,
            loss="softmax",
        ).cpu()
        payload = torch.load(weights_path, map_location="cpu", weights_only=True)
        state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
        model_state = self.model.state_dict()
        compatible = {
            key.removeprefix("module."): value
            for key, value in state.items()
            if key.removeprefix("module.") in model_state
            and model_state[key.removeprefix("module.")].shape == value.shape
        }
        if len(compatible) < 100:
            raise RuntimeError("OSNet 权重不完整或版本不兼容")
        self.model.load_state_dict(compatible, strict=False)
        self.model.eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        self.embedding_count = 0

    def extract(self, crops: list[np.ndarray | None]) -> list[np.ndarray | None]:
        tensors: list[Any] = []
        valid_indices: list[int] = []
        result: list[np.ndarray | None] = [None] * len(crops)
        for index, crop in enumerate(crops):
            if crop is None or crop.size == 0 or min(crop.shape[:2]) < 8:
                continue
            resized = cv2.resize(crop, (128, 256), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            tensor = self.torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
            tensors.append((tensor - self.mean) / self.std)
            valid_indices.append(index)
        if not tensors:
            return result
        with self.torch.inference_mode():
            features = self.model(self.torch.stack(tensors)).float()
            features = self.torch.nn.functional.normalize(features, dim=1)
        for index, feature in zip(valid_indices, features.cpu().numpy()):
            result[index] = feature.astype(np.float32)
            self.embedding_count += 1
        return result


def cosine_distance(first: np.ndarray | None, second: np.ndarray | None) -> float:
    if first is None or second is None or first.shape != second.shape:
        return 1.0
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator <= 1e-8:
        return 1.0
    return float(np.clip(1.0 - float(np.dot(first, second)) / denominator, 0.0, 2.0))
