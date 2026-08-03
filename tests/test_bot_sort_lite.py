from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.bot_sort_lite import CameraMotionCompensator, ReIDEncoder, cosine_distance
from app.worker_core import PersonTracker, Track


class BotSortLiteTests(unittest.TestCase):
    def test_osnet_weight_loads_and_returns_normalized_embedding(self):
        weights = ROOT / "models" / "reid" / "osnet_x0_25_msmt17.pth"
        if not weights.exists():
            self.skipTest("Optional OSNet weights are not bundled with the source tree")
        encoder = ReIDEncoder(weights)
        crop = np.full((256, 128, 3), (30, 120, 220), dtype=np.uint8)
        first, second = encoder.extract([crop, crop])
        self.assertIsNotNone(first)
        self.assertEqual(first.shape, (512,))
        self.assertAlmostEqual(float(np.linalg.norm(first)), 1.0, places=4)
        self.assertLess(cosine_distance(first, second), 1e-5)

    def test_offline_tracklet_merge_keeps_one_color(self):
        tracker = PersonTracker(fps=10)
        embedding = np.zeros(512, dtype=np.float32)
        embedding[10] = 1.0
        histogram = np.zeros((18, 8, 8), dtype=np.float32)
        histogram[2, 3, 4] = 1.0
        first = Track(
            1,
            [10.0, 10.0, 50.0, 110.0],
            hits=8,
            first_frame=0,
            last_frame=7,
            first_bbox=[10.0, 10.0, 50.0, 110.0],
            embedding=embedding.copy(),
            histogram=histogram.copy(),
            trajectory=[],
        )
        second = Track(
            2,
            [16.0, 10.0, 56.0, 110.0],
            hits=7,
            first_frame=12,
            last_frame=18,
            first_bbox=[14.0, 10.0, 54.0, 110.0],
            embedding=embedding.copy(),
            histogram=histogram.copy(),
            trajectory=[],
        )
        tracker.all_tracks = {1: first, 2: second}
        colors = tracker.finalize_tracklets()
        self.assertEqual(colors[1], colors[2])
        self.assertEqual(tracker.tracklet_merges, 1)
        self.assertEqual(tracker.final_track_count, 1)

    def test_occlusion_fragment_inside_sparse_track_is_merged(self):
        tracker = PersonTracker(fps=10)
        first_embedding = np.zeros(512, dtype=np.float32)
        first_embedding[0] = 1.0
        second_embedding = np.zeros(512, dtype=np.float32)
        second_embedding[0] = 0.5
        second_embedding[1] = np.sqrt(0.75)
        histogram = np.zeros((18, 8, 8), dtype=np.float32)
        histogram[4, 2, 3] = 1.0
        signature = np.asarray(
            [0.44, 0.45, 0.19, 0.14, 0.01, 0.83], dtype=np.float32
        )
        sparse = Track(
            1,
            [20.0, 10.0, 70.0, 120.0],
            hits=20,
            first_frame=0,
            last_frame=90,
            first_bbox=[20.0, 10.0, 70.0, 120.0],
            embedding=first_embedding,
            histogram=histogram.copy(),
            appearance_signature=signature.copy(),
            trajectory=[],
            observed_frames=list(range(0, 11)) + list(range(80, 91)),
        )
        fragment = Track(
            2,
            [22.0, 10.0, 72.0, 120.0],
            hits=10,
            first_frame=40,
            last_frame=50,
            first_bbox=[22.0, 10.0, 72.0, 120.0],
            embedding=second_embedding,
            histogram=histogram.copy(),
            appearance_signature=signature.copy(),
            trajectory=[],
            observed_frames=list(range(40, 51)),
        )
        tracker.all_tracks = {1: sparse, 2: fragment}
        colors = tracker.finalize_tracklets()
        self.assertEqual(colors[1], colors[2])
        self.assertEqual(tracker.final_track_count, 1)

    def test_overlapping_people_never_share_a_color(self):
        tracker = PersonTracker(fps=10)
        for index in range(8):
            tracker.all_tracks[index + 1] = Track(
                index + 1,
                [index * 20.0, 0.0, index * 20.0 + 16.0, 100.0],
                hits=8,
                first_frame=0,
                last_frame=20,
                first_bbox=[index * 20.0, 0.0, index * 20.0 + 16.0, 100.0],
                trajectory=[],
            )
        colors = tracker.finalize_tracklets()
        self.assertEqual(len(colors), 8)
        self.assertEqual(len(set(colors.values())), 8)

    def test_non_concurrent_people_keep_globally_unique_colors_within_capacity(self):
        tracker = PersonTracker(fps=10)
        for index in range(9):
            frames = list(range(0, 20)) if index < 8 else list(range(30, 40))
            tracker.all_tracks[index + 1] = Track(
                index + 1,
                [index * 10.0, 0.0, index * 10.0 + 8.0, 100.0],
                hits=len(frames),
                first_frame=frames[0],
                last_frame=frames[-1],
                first_bbox=[index * 10.0, 0.0, index * 10.0 + 8.0, 100.0],
                trajectory=[],
                observed_frames=frames,
            )
        colors = tracker.finalize_tracklets()
        self.assertEqual(len(colors), 9)
        self.assertEqual(len(set(colors.values())), 9)
        self.assertEqual(tracker.identity_warnings, [])

    def test_low_confidence_detection_cannot_create_a_new_track(self):
        tracker = PersonTracker(fps=10)
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        detection = {
            "score": 0.5,
            "bbox": [20.0, 10.0, 80.0, 110.0],
            "keypoints": [[40.0, 40.0]] * 17,
            "kp_scores": [0.9] * 17,
        }
        self.assertEqual(tracker.update([detection], frame, 0), [])
        self.assertEqual(tracker.all_tracks, {})

    def test_orb_camera_motion_detects_simple_translation(self):
        random = np.random.default_rng(7)
        first = random.integers(0, 255, (240, 320, 3), dtype=np.uint8)
        transform = np.asarray([[1.0, 0.0, 9.0], [0.0, 1.0, 5.0]], dtype=np.float32)
        second = cv2.warpAffine(first, transform, (320, 240))
        compensator = CameraMotionCompensator(max_edge=640)
        compensator.update(first)
        estimated, cut, method = compensator.update(second)
        self.assertFalse(cut)
        self.assertIn(method, {"orb", "ecc"})
        self.assertAlmostEqual(float(estimated[0, 2]), 9.0, delta=2.0)
        self.assertAlmostEqual(float(estimated[1, 2]), 5.0, delta=2.0)


if __name__ == "__main__":
    unittest.main()
