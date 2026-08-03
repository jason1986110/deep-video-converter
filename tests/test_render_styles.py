from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import worker_core  # noqa: E402


def make_detection(
    track_id: int,
    box: tuple[int, int, int, int],
) -> dict:
    x1, y1, x2, y2 = box
    xs = np.linspace(x1 + 4, x2 - 4, 17)
    ys = np.linspace(y1 + 5, y2 - 5, 17)
    return {
        "score": 0.99,
        "bbox": [float(x1), float(y1), float(x2), float(y2)],
        "keypoints": np.stack((xs, ys), axis=1).tolist(),
        "kp_scores": [0.99] * 17,
        "track_id": track_id,
        "color": worker_core.color_for_track(track_id),
    }


def make_frame(
    shape: tuple[int, int],
    people: list[tuple[tuple[int, int, int, int], tuple[int, int, int]]],
) -> np.ndarray:
    frame = np.zeros((shape[0], shape[1], 3), dtype=np.uint8)
    for (x1, y1, x2, y2), color in people:
        frame[y1:y2, x1:x2] = color
    return frame


class RenderStyleTests(unittest.TestCase):
    def test_all_palette_colors_are_unique_and_named(self):
        count = len(worker_core.PALETTE)
        colors = [worker_core.color_for_track(index) for index in range(1, count + 1)]
        names = [
            worker_core.color_metadata(index)["color_name_zh"]
            for index in range(1, count + 1)
        ]
        self.assertEqual(len(set(colors)), count)
        self.assertEqual(len(set(names)), count)

    def test_duplicate_pose_detections_are_suppressed(self):
        primary = make_detection(1, (100, 20, 300, 390))
        duplicate = make_detection(2, (105, 25, 295, 385))
        duplicate["score"] = 0.80
        adjacent = make_detection(3, (310, 20, 430, 390))
        result = worker_core.suppress_duplicate_pose_detections(
            [primary, duplicate, adjacent]
        )
        self.assertEqual(len(result), 2)
        self.assertIn(primary, result)
        self.assertIn(adjacent, result)

    def test_contained_limb_fragment_is_suppressed(self):
        primary = make_detection(1, (100, 20, 300, 390))
        fragment = make_detection(2, (120, 60, 185, 185))
        fragment["score"] = 0.72
        fragment["kp_scores"] = [0.70] * 4 + [0.10] * 13
        result = worker_core.suppress_duplicate_pose_detections(
            [primary, fragment]
        )
        self.assertEqual(result, [primary])

    def test_two_complete_overlapping_people_are_preserved(self):
        first = make_detection(1, (100, 20, 300, 390))
        second = make_detection(2, (130, 25, 310, 390))
        second["keypoints"] = (
            np.asarray(second["keypoints"], dtype=np.float32)
            + np.asarray([35.0, 0.0], dtype=np.float32)
        ).tolist()
        result = worker_core.suppress_duplicate_pose_detections([first, second])
        self.assertEqual(len(result), 2)

    def test_pastel_depth_keeps_near_bright_far_dark(self):
        depth = np.tile(np.arange(256, dtype=np.uint8), (40, 1))
        result = worker_core.pastel_depth_background(depth)
        far_luminance = float(result[:, 0].mean())
        near_luminance = float(result[:, -1].mean())
        self.assertGreater(near_luminance, far_luminance)
        self.assertGreaterEqual(far_luminance, 118)
        self.assertLessEqual(far_luminance, 126)
        self.assertGreaterEqual(near_luminance, 242)
        self.assertLessEqual(near_luminance, 250)
        self.assertGreater(near_luminance - far_luminance, 115)
        middle_far = float(result[:, 64].mean())
        middle_near = float(result[:, 192].mean())
        self.assertGreater(middle_near - middle_far, 35)

    def test_zero_one_four_and_eight_people_render(self):
        for count in (0, 1, 4, 8):
            width = max(80, count * 50)
            frame = np.full((120, width, 3), 232, dtype=np.uint8)
            detections = []
            for index in range(count):
                x1 = index * 50 + 5
                box = (x1, 10, x1 + 38, 110)
                detections.append(make_detection(index + 1, box))
            rendered = frame.copy()
            worker_core.draw_pose(rendered, detections)
            indexed = worker_core.draw_character_index(
                frame,
                detections,
            )
            self.assertEqual(rendered.shape, frame.shape)
            self.assertEqual(indexed.shape, frame.shape)
            if count:
                changed_ratio = float(
                    np.any(rendered != frame, axis=2).mean()
                )
                self.assertGreater(changed_ratio, 0.001)
                self.assertLess(changed_ratio, 0.35)

    def test_pose_and_face_renderers_never_draw_rectangles(self):
        frame = np.full((160, 160, 3), 230, dtype=np.uint8)
        detection = make_detection(1, (25, 15, 135, 150))
        face = [
            [0.35 + (index % 22) * 0.014, 0.20 + (index // 22) * 0.012, 0.0]
            for index in range(478)
        ]
        with patch.object(cv2, "rectangle") as rectangle:
            worker_core.draw_pose(frame, [detection])
            worker_core.draw_faces(frame, [face], [1], [detection])
        rectangle.assert_not_called()
        source = inspect.getsource(worker_core.draw_pose)
        source += inspect.getsource(worker_core.draw_faces)
        self.assertNotIn("draw_label", source)
        self.assertNotIn("FACE 478", source)

    def test_tracker_keeps_colors_through_crossing_and_short_occlusion(self):
        tracker = worker_core.PersonTracker(fps=10)
        color_a = (30, 40, 220)
        color_b = (40, 210, 50)
        positions = [
            ((10, 20, 60, 180), (140, 20, 190, 180)),
            ((50, 20, 100, 180), (100, 20, 150, 180)),
            ((90, 20, 140, 180), (60, 20, 110, 180)),
        ]
        assigned = []
        for frame_index, (box_a, box_b) in enumerate(positions):
            frame = make_frame(
                (200, 200),
                [(box_a, color_a), (box_b, color_b)],
            )
            detections = [
                make_detection(1, box_a),
                make_detection(2, box_b),
            ]
            for detection in detections:
                detection.pop("track_id")
                detection.pop("color")
            tracked = tracker.update(detections, frame, frame_index)
            assigned.append([item["track_id"] for item in tracked])
        self.assertEqual(assigned[0], assigned[1])
        self.assertEqual(assigned[1], assigned[2])

        tracker.update([], np.zeros((200, 200, 3), dtype=np.uint8), 17)
        box_a, box_b = positions[-1]
        frame = make_frame((200, 200), [(box_a, color_a), (box_b, color_b)])
        detections = [make_detection(1, box_a), make_detection(2, box_b)]
        for detection in detections:
            detection.pop("track_id")
            detection.pop("color")
        tracked = tracker.update(detections, frame, 18)
        self.assertEqual(
            assigned[-1],
            [item["track_id"] for item in tracked],
        )

    def test_tracker_reidentifies_within_eight_seconds_but_rejects_new_person(self):
        tracker = worker_core.PersonTracker(fps=10)
        box_a = (10, 20, 70, 180)
        box_b = (125, 20, 190, 180)
        color_a = (30, 40, 220)
        color_b = (40, 210, 50)
        first_frame = make_frame(
            (200, 200),
            [(box_a, color_a), (box_b, color_b)],
        )
        first = [make_detection(1, box_a), make_detection(2, box_b)]
        for detection in first:
            detection.pop("track_id")
            detection.pop("color")
        first_ids = []
        for frame_index in range(5):
            repeated = [make_detection(1, box_a), make_detection(2, box_b)]
            for detection in repeated:
                detection.pop("track_id")
                detection.pop("color")
            first_ids = [
                item["track_id"]
                for item in tracker.update(repeated, first_frame, frame_index)
            ]

        tracker.update([], np.zeros_like(first_frame), 30)
        reentry_frame = make_frame(
            (200, 200),
            [(box_b, color_a), (box_a, color_b)],
        )
        reentry = [make_detection(1, box_b), make_detection(2, box_a)]
        for detection in reentry:
            detection.pop("track_id")
            detection.pop("color")
        reentry_ids = [
            item["track_id"]
            for item in tracker.update(reentry, reentry_frame, 31)
        ]
        self.assertEqual(first_ids, reentry_ids)
        self.assertEqual(tracker.reidentified_tracks, 2)

        tracker.update([], np.zeros_like(first_frame), 55)
        new_color = (220, 80, 40)
        new_frame = make_frame((200, 200), [(box_b, new_color)])
        new_detection = make_detection(1, box_b)
        new_detection.pop("track_id")
        new_detection.pop("color")
        new_track = tracker.update([new_detection], new_frame, 56)[0]
        self.assertNotIn(new_track["track_id"], first_ids)

    def test_crossing_people_keep_identity_when_detection_order_reverses(self):
        tracker = worker_core.PersonTracker(fps=10)
        white = (245, 245, 245)
        black = (18, 18, 18)
        frames = [
            [((10, 20, 70, 180), white), ((130, 20, 190, 180), black)],
            [((55, 20, 115, 180), white), ((85, 20, 145, 180), black)],
            [((130, 20, 190, 180), white), ((10, 20, 70, 180), black)],
        ]
        first_colors = None
        final_colors = None
        for frame_index, people in enumerate(frames):
            frame = make_frame((200, 200), people)
            ordered = sorted(people, key=lambda item: item[0][0])
            detections = [make_detection(1, item[0]) for item in ordered]
            for detection in detections:
                detection.pop("track_id")
                detection.pop("color")
            tracked = tracker.update(detections, frame, frame_index)
            if frame_index == 0:
                first_colors = [item["color"] for item in tracked]
            if frame_index == 2:
                final_colors = [item["color"] for item in tracked]
        # 最后一帧从左到右是黑衣、白衣，颜色应分别跟随最初的右、左人物。
        self.assertEqual(final_colors, [first_colors[1], first_colors[0]])

    def test_identical_appearance_cannot_teleport_to_another_person(self):
        tracker = worker_core.PersonTracker(fps=10)
        box_a = (10, 20, 70, 180)
        frame = make_frame((220, 1000), [(box_a, (245, 245, 245))])
        first = make_detection(1, box_a)
        first.pop("track_id")
        first.pop("color")
        first_id = tracker.update([first], frame, 0)[0]["track_id"]

        far_box = (900, 20, 960, 180)
        far_frame = make_frame((220, 1000), [(far_box, (245, 245, 245))])
        far = make_detection(1, far_box)
        far.pop("track_id")
        far.pop("color")
        far_id = tracker.update([far], far_frame, 1)[0]["track_id"]
        self.assertNotEqual(first_id, far_id)

    def test_transient_track_churn_never_reuses_active_person_colors(self):
        tracker = worker_core.PersonTracker(fps=10)
        for index in range(12):
            frame_index = index * 6
            color = ((index * 37) % 255, (index * 71) % 255, (index * 109) % 255)
            box = (5, 10, 45, 110)
            frame = make_frame((120, 500), [(box, color)])
            detection = make_detection(1, box)
            detection.pop("track_id")
            detection.pop("color")
            tracker.update([detection], frame, frame_index)
            tracker.update([], np.zeros_like(frame), frame_index + 5)

        people = []
        for index in range(8):
            x1 = 5 + index * 60
            people.append(((x1, 10, x1 + 45, 110), (20 + index * 20, 220 - index * 19, 45 + index * 17)))
        frame = make_frame((120, 500), people)
        detections = [make_detection(1, box) for box, _ in people]
        for detection in detections:
            detection.pop("track_id")
            detection.pop("color")
        tracked = tracker.update(detections, frame, 80)
        colors = [tuple(item["color"]) for item in tracked]
        self.assertEqual(len(colors), 8)
        self.assertEqual(len(set(colors)), 8)

    def test_keypoint_smoothing_reduces_single_frame_jitter(self):
        tracker = worker_core.PersonTracker(fps=10)
        frame = make_frame(
            (200, 200),
            [((20, 20, 100, 180), (30, 40, 220))],
        )
        first = make_detection(1, (20, 20, 100, 180))
        first.pop("track_id")
        first.pop("color")
        tracked_first = tracker.update([first], frame, 0)[0]

        second = make_detection(1, (20, 20, 100, 180))
        second.pop("track_id")
        second.pop("color")
        raw_x = second["keypoints"][0][0] + 10.0
        second["keypoints"][0][0] = raw_x
        tracked_second = tracker.update([second], frame, 1)[0]
        previous_x = tracked_first["keypoints"][0][0]
        smoothed_x = tracked_second["keypoints"][0][0]
        self.assertGreater(smoothed_x, previous_x)
        self.assertLess(smoothed_x, raw_x)

    def test_mask_rcnn_and_person_fill_code_are_absent(self):
        source = inspect.getsource(worker_core)
        self.assertNotIn("MaskRCNN", source)
        self.assertNotIn("tint_people", source)
        self.assertNotIn("match_person_masks", source)


if __name__ == "__main__":
    unittest.main()
