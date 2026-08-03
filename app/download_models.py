from __future__ import annotations

import hashlib
import json
import os
import urllib.request
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MODELS.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(MODELS / ".cache" / "huggingface"))
os.environ.setdefault(
    "HF_HUB_CACHE", str(MODELS / ".cache" / "huggingface" / "hub")
)


def download_depth() -> None:
    target = MODELS / "depth-anything-v2-small"
    target.mkdir(parents=True, exist_ok=True)
    print("下载 Depth Anything V2 Small...")
    base = (
        "https://huggingface.co/depth-anything/"
        "Depth-Anything-V2-Small-hf/resolve/main"
    )
    for filename in (
        "config.json",
        "preprocessor_config.json",
        "model.safetensors",
    ):
        destination = target / filename
        minimum_size = 1_000_000 if filename.endswith(".safetensors") else 100
        if destination.exists() and destination.stat().st_size > minimum_size:
            continue
        request = urllib.request.Request(
            f"{base}/{filename}?download=true",
            headers={"User-Agent": "DepthVideoConverter/1.0"},
        )
        with urllib.request.urlopen(request) as response:
            with destination.open("wb") as handle:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    handle.write(block)


def download_torchvision() -> None:
    os.environ["TORCH_HOME"] = str(MODELS / "torch")
    print("下载 KeypointRCNN 权重...")
    from torchvision.models.detection import (
        KeypointRCNN_ResNet50_FPN_Weights,
        keypointrcnn_resnet50_fpn,
    )

    keypointrcnn_resnet50_fpn(
        weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
    )


def download_face() -> None:
    target = MODELS / "face" / "face_landmarker.task"
    target.parent.mkdir(parents=True, exist_ok=True)
    cascade = target.parent / "haarcascade_frontalface_default.xml"
    if not cascade.exists() or cascade.stat().st_size < 100_000:
        cascade_url = (
            "https://raw.githubusercontent.com/opencv/opencv/4.x/"
            "data/haarcascades/haarcascade_frontalface_default.xml"
        )
        urllib.request.urlretrieve(cascade_url, cascade)
    if target.exists() and target.stat().st_size > 1_000_000:
        print("FaceLandmarker 模型已存在。")
        return
    print("下载 MediaPipe FaceLandmarker 模型...")
    url = (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
    )
    urllib.request.urlretrieve(url, target)


def download_reid() -> None:
    target = MODELS / "reid" / "osnet_x0_25_msmt17.pth"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 8_000_000:
        print("OSNet 人物重识别模型已存在。")
        return
    print("下载 OSNet-x0.25 人物重识别模型...")
    url = (
        "https://huggingface.co/kaiyangzhou/osnet/resolve/main/"
        "osnet_x0_25_msmt17_combineall_256x128_amsgrad_ep150_"
        "stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth"
        "?download=true"
    )
    temporary = target.with_suffix(".download")
    request = urllib.request.Request(
        url, headers={"User-Agent": "DepthVideoConverter/2.0"}
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            with temporary.open("wb") as handle:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    handle.write(block)
        if temporary.stat().st_size < 8_000_000:
            raise RuntimeError("OSNet 模型下载不完整")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def download_face_reid() -> None:
    """Download InsightFace buffalo_sc into the tool directory, never C:."""
    root = MODELS / "face_reid"
    target = root / "models" / "buffalo_sc"
    marker = target / "w600k_mbf.onnx"
    if marker.exists() and marker.stat().st_size > 1_000_000:
        print("ArcFace 人脸身份模型已存在。")
        return
    root.mkdir(parents=True, exist_ok=True)
    temporary = root / "buffalo_sc.zip.download"
    print("下载 ArcFace buffalo_sc 人脸身份模型...")
    url = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip"
    try:
        urllib.request.urlretrieve(url, temporary)
        with zipfile.ZipFile(temporary) as archive:
            archive.extractall(target)
        if not marker.exists():
            raise RuntimeError("ArcFace 人脸身份模型下载不完整")
    finally:
        temporary.unlink(missing_ok=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest() -> None:
    files = []
    for path in sorted(MODELS.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            files.append(
                {
                    "path": path.relative_to(ROOT).as_posix(),
                    "size": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )
    (MODELS / "manifest.json").write_text(
        json.dumps(
            {
                "depth_model": "depth-anything/Depth-Anything-V2-Small-hf",
                "pose_model": "KeypointRCNN_ResNet50_FPN_Weights.DEFAULT",
                "face_model": "MediaPipe FaceLandmarker float16",
                "reid_model": "OSNet-x0.25 MSMT17 (CPU)",
                "face_identity_model": "InsightFace buffalo_sc ArcFace (CPU)",
                "files": files,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    download_depth()
    download_torchvision()
    download_face()
    download_reid()
    # ArcFace identity weights are intentionally not bundled or downloaded by
    # default in the public edition. Their licence must be accepted separately
    # by a deployer before running download_face_reid().
    write_manifest()
    print("模型下载与校验清单生成完成。")


if __name__ == "__main__":
    main()
