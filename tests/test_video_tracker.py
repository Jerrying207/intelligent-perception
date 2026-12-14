import unittest

from detection.video_tracker import SampledFrameTracker


def frame(index, objects):
    return {
        "frame_index": index * 10,
        "timestamp_seconds": float(index),
        "detections": [
            {"detection_id": i, "class_id": category, "class_name": str(category),
             "bbox": [x, 0, x + 16, 20]}
            for i, (category, x) in enumerate(objects, 1)
        ],
    }


class VideoTrackerTest(unittest.TestCase):
    def test_motion_keeps_ids_when_same_class_paths_cross(self):
        tracker = SampledFrameTracker()
        first = frame(0, [(0, 5), (0, 45)])
        second = frame(1, [(0, 33), (0, 17)])
        third = frame(2, [(0, 21), (0, 29)])
        for current in (first, second, third):
            tracker.update(current)
        self.assertEqual([d["track_id"] for d in second["detections"]], [2, 1])
        self.assertEqual([d["track_id"] for d in third["detections"]], [2, 1])
        self.assertEqual(len(tracker.tracks), 2)
        self.assertEqual([len(t["observations"]) for t in tracker.tracks], [3, 3])

    def test_recovers_one_missing_sample_and_expires_after_longer_gap(self):
        tracker = SampledFrameTracker()
        frames = [frame(i, objects) for i, objects in enumerate([
            [(0, 5)], [(0, 9)], [], [(0, 17)], [], [], [(0, 29)],
        ])]
        for current in frames:
            tracker.update(current)
        self.assertEqual(frames[3]["detections"][0]["track_id"], 1)
        self.assertEqual(frames[6]["detections"][0]["track_id"], 2)

    def test_prevents_cross_class_and_distant_matches(self):
        tracker = SampledFrameTracker()
        tracker.update(frame(0, [(0, 5), (0, 100)]))
        next_frame = frame(1, [(1, 5), (0, 300)])
        tracker.update(next_frame)
        self.assertEqual([d["track_id"] for d in next_frame["detections"]], [3, 4])


if __name__ == "__main__":
    unittest.main()
