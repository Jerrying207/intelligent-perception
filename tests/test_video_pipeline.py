import base64
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import httpx
import numpy as np
from openai import OpenAI

from video_pipeline import analyze_video, review_positions
from vlm.deepseek_client import DeepSeekClient


class EmptyDetector:
    """A deterministic detector for tests of video I/O and review failures."""

    def predict(self, *, source, device, save, verbose):
        self.image = source
        return [self]

    boxes = ()

    def plot(self):
        return self.image


class VideoPipelineTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.video = self.root / "sample.avi"
        writer = cv2.VideoWriter(
            str(self.video), cv2.VideoWriter_fourcc(*"MJPG"), 4.0, (64, 48)
        )
        self.assertTrue(writer.isOpened())
        try:
            for index in range(12):
                writer.write(np.full((48, 64, 3), index * 12, dtype=np.uint8))
        finally:
            writer.release()

    def test_review_positions_cover_timeline_and_respect_budget(self):
        self.assertEqual(review_positions(10, 3), [0, 4, 9])
        self.assertEqual(review_positions(10, 1), [5])
        self.assertEqual(review_positions(2, 10), [0, 1])
        self.assertEqual(review_positions(0, 2), [])
        self.assertEqual(review_positions(3, 0), [])

    def test_decodes_samples_and_keeps_evidence_after_review_failure(self):
        requests = []

        def respond(request):
            body = json.loads(request.content)
            requests.append(body)
            if len(requests) == 1:
                return httpx.Response(503, json={"error": {"message": "test outage"}})
            return httpx.Response(200, json={
                "id": "local-test",
                "object": "chat.completion",
                "created": 0,
                "model": "deepseek-flash",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": json.dumps({
                        "summary": "发现可能遗漏的行人",
                        "findings": [{
                            "type": "疑似漏检",
                            "detection_id": None,
                            "reason": "画面右侧有人",
                        }],
                    }, ensure_ascii=False)},
                    "finish_reason": "stop",
                }],
            })

        with OpenAI(
            api_key="local-test-key",
            base_url="https://mock.invalid",
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(respond)),
        ) as sdk, patch("video_pipeline.YOLO", return_value=EmptyDetector()), patch(
            "vlm.deepseek_client.OpenAI", return_value=sdk
        ), patch.dict(os.environ, {"DEEPSEEK_API_KEY": "local-test-key"}):
            reviewer = DeepSeekClient()
            report_path = analyze_video(
                self.video, self.root / "reports", sample_seconds=1,
                review_limit=2, review_image=reviewer.review_image,
            )

        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["video"]["decoded_frames"], 12)
        self.assertEqual(report["summary"]["review_attempts"], 2)
        self.assertEqual(report["summary"]["reviews_failed"], 1)
        self.assertEqual(report["summary"]["reviews_succeeded"], 1)
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0]["model"], "deepseek-flash")
        self.assertIn("YOLO 结果：[]", requests[0]["messages"][0]["content"][0]["text"])
        image_url = requests[0]["messages"][0]["content"][1]["image_url"]["url"]
        self.assertTrue(image_url.startswith("data:image/jpeg;base64,"))
        frames = report["frames"]
        self.assertEqual(
            base64.b64decode(image_url.split(",", 1)[1]),
            (report_path.parent / frames[0]["image_path"]).read_bytes(),
        )
        self.assertEqual([frame["frame_index"] for frame in frames], [0, 4, 8])
        self.assertEqual([frame["timestamp_seconds"] for frame in frames], [0, 1, 2])
        self.assertEqual(
            [frame["review"]["status"] for frame in frames],
            ["error", "not_selected", "success"],
        )
        self.assertEqual(frames[0]["review"]["http_status"], 503)
        self.assertEqual(report["task_id"], report_path.parent.name)
        self.assertTrue(report["manual_review_required"])
        self.assertEqual(
            [(alert["type"], alert["evidence_id"], alert["frame_index"]) for alert in report["alerts"]],
            [("调用失败", "FRAME_000000", 0), ("疑似漏检", "FRAME_000008", 8)],
        )
        self.assertEqual(frames[2]["review"]["summary"], "发现可能遗漏的行人")
        self.assertTrue(all((report_path.parent / frame["annotated_path"]).is_file()
                            for frame in frames))

    def test_offline_mode_runs_without_a_reviewer(self):
        with patch("video_pipeline.YOLO", return_value=EmptyDetector()):
            path = analyze_video(self.video, self.root / "reports")
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["summary"]["keyframes"], 3)
        self.assertEqual(report["summary"]["review_attempts"], 0)
        self.assertEqual(report["alerts"], [])

    def test_missing_or_corrupt_video_is_rejected_before_model_load(self):
        broken = self.root / "broken.mp4"
        broken.write_bytes(b"invalid video")
        with patch("video_pipeline.YOLO") as model:
            with self.assertRaises(FileNotFoundError):
                analyze_video(self.root / "absent.mp4", self.root)
            with self.assertRaisesRegex(ValueError, "无法打开视频"):
                analyze_video(broken, self.root)
        model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
