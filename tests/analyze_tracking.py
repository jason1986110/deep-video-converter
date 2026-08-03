from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.bot_sort_lite import ReIDEncoder, cosine_distance
from app.worker_core import PersonTracker, PoseEstimator, select_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--models", required=True)
    args = parser.parse_args()
    models = Path(args.models)
    capture = cv2.VideoCapture(args.video)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 30)
    pose = PoseEstimator(models, select_device())
    reid = ReIDEncoder(models / "reid" / "osnet_x0_25_msmt17.pth")
    tracker = PersonTracker(fps, reid_encoder=reid, enable_camera_motion=True)
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        tracker.update(pose.infer(frame), frame, frame_index)
        frame_index += 1
    capture.release()
    online_tracks = [
        track for track in tracker.all_tracks.values()
        if track.hits >= tracker.confirmation_hits
    ]
    final_color_map = tracker.finalize_tracklets()
    tracks = [
        track for track in tracker.all_tracks.values()
        if track.track_id in final_color_map
    ]
    pairs = []
    for first in tracks:
        for second in tracks:
            if first.last_frame >= second.first_frame:
                continue
            gap = second.first_frame - first.last_frame
            if gap > tracker.active_gap_frames:
                continue
            histogram = None
            if first.histogram is not None and second.histogram is not None:
                histogram = cv2.compareHist(
                    first.histogram,
                    second.histogram,
                    cv2.HISTCMP_BHATTACHARYYA,
                )
            pairs.append(
                {
                    "from": first.track_id,
                    "to": second.track_id,
                    "gap": gap,
                    "appearance": round(cosine_distance(first.embedding, second.embedding), 4),
                    "histogram": round(float(histogram), 4) if histogram is not None else None,
                    "motion": round(
                        tracker.local_motion_distance(
                            second.first_bbox or second.bbox, first.bbox
                        ),
                        4,
                    ),
                }
            )
    payload = {
        "tracks": [
                {
                    "track": track.track_id,
                    "first": track.first_frame,
                    "last": track.last_frame,
                    "hits": track.hits,
                    "linked_from": track.linked_from_track_id,
                    "final_color": final_color_map.get(track.track_id),
                    "trajectory": track.trajectory or [],
                    "signature": (
                        [round(float(value), 5) for value in track.appearance_signature]
                        if track.appearance_signature is not None
                        else None
                    ),
                }
                for track in tracks
            ],
        "online_stable_track_count": len(online_tracks),
        "final_track_count": tracker.final_track_count,
        "tracklet_merges": tracker.tracklet_merges,
        "identity_warnings": tracker.identity_warnings,
        "candidate_pairs": sorted(
            pairs, key=lambda pair: (pair["gap"], pair["motion"], pair["appearance"])
        ),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
