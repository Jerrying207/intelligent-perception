from datetime import datetime
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest

from streamlit.testing.v1 import AppTest

from evidence.video_evidence import attach_video_evidence, load_video_report, resolve_video_image
from detection.video_tracker import SampledFrameTracker


PROJECT = Path(__file__).resolve().parents[1]


def save_report(task_dir, *, review, modern):
    task_dir.mkdir(parents=True)
    copyfile(PROJECT / "bus.jpg", task_dir / "frame.jpg")
    report = {
        "source": "traffic.mp4",
        "frames": [
            {"frame_index": index, "timestamp_seconds": float(index), "image_path": "frame.jpg",
             "annotated_path": "frame.jpg", "review": frame_review, "detections": []}
            for index, frame_review in enumerate((review, {"status": "not_selected"}))
        ],
        "summary": {"reviews_succeeded": 1},
    }
    if modern:
        attach_video_evidence(report, task_id=task_dir.name, created_at=datetime.now().isoformat())
    path = task_dir / "video_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    return path


class VideoDashboardTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        original_cwd = Path.cwd()
        self.addCleanup(os.chdir, original_cwd)
        os.chdir(temp.name)
        self.video_root = Path("data/results/video")

    def test_switches_tasks_and_keyframes_with_legacy_report_support(self):
        old = save_report(
            self.video_root / "a-legacy",
            review={"status": "success", "response": "未发现疑似漏检。"},
            modern=False,
        )
        save_report(
            self.video_root / "b-current",
            review={"status": "success", "response": '{"summary":"可辨认","findings":[]}'},
            modern=True,
        )
        app = AppTest.from_file(str(PROJECT / "app.py")).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.sidebar.radio[0].value, "图像检测")
        app.sidebar.radio[0].set_value("视频任务记录").run()
        self.assertFalse(app.exception)
        self.assertIn("未发现疑似漏检。", [line.value for line in app.text])
        alert = load_video_report(old)["alerts"][0]
        self.assertEqual(alert["type"], "复核需人工确认")
        self.assertNotIn("task_id", json.loads(old.read_text(encoding="utf-8")))
        self.assertEqual(app.metric[3].value, "1")

        app.selectbox(key="video_task").select(self.video_root / "b-current/video_report.json").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[3].value, "0")
        self.assertIn("可辨认", [line.value for line in app.text])
        app.selectbox(key="video_frame_b-current").select(1).run()
        self.assertFalse(app.exception)
        self.assertIn("此帧未送交复核。", [line.value for line in app.caption])

    def test_image_view_and_reports_with_missing_evidence(self):
        image_report = Path("evidence/bus_evidence_report.json")
        image_report.parent.mkdir()
        image_report.write_text('{"report_id":"IMAGE_TEST","total_detections":3}', encoding="utf-8")
        video_report = save_report(
            self.video_root / "test-task", review={"status": "not_selected"}, modern=True,
        )
        self.assertIsNone(resolve_video_image(video_report.parent, "../../../../evidence/bus_evidence_report.json"))
        (video_report.parent / "frame.jpg").unlink()

        app = AppTest.from_file(str(PROJECT / "app.py")).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.sidebar.radio[0].value, "图像检测")
        self.assertEqual(app.metric[0].value, "3")
        app.sidebar.radio[0].set_value("视频任务记录").run()
        self.assertFalse(app.exception)
        self.assertTrue(any("原始关键帧缺失" in warning.value for warning in app.warning))
        video_report.write_text("{", encoding="utf-8")
        app.run()
        self.assertFalse(app.exception)
        self.assertIn("无法读取该视频报告", app.error[0].value)

    def test_track_evidence_links_detections_and_alerts(self):
        path = save_report(
            self.video_root / "tracked",
            review={"status":"success", "response":
                    '{"summary":"需核对","findings":[{"type":"疑似误检","detection_id":1,"reason":"样例"}]}'},
            modern=False,
        )
        report = json.loads(path.read_text())
        tracker = SampledFrameTracker()
        for index, frame in enumerate(report["frames"]):
            frame["detections"] = [{
                "detection_id": 1, "class_id": 0, "class_name": "person",
                "bbox": [10 + index, 10, 40 + index, 40], "confidence": 0.8,
                "crop_path": "frame.jpg",
            }]
            tracker.update(frame)
        report["tracks"] = tracker.tracks
        report["summary"]["multi_frame_tracks"] = 1
        attach_video_evidence(report, task_id="tracked", created_at=datetime.now().isoformat())
        self.assertEqual(report["alerts"][0]["track_id"], 1)
        path.write_text(json.dumps(report), encoding="utf-8")
        app = AppTest.from_file(str(PROJECT / "app.py")).run()
        app.sidebar.radio[0].set_value("视频任务记录").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[4].value, "1")
        app.selectbox(key="video_track_frame_tracked_1").select(0).run()
        self.assertFalse(app.exception)
        self.assertIn("需核对", [item.value for item in app.text])
        self.assertTrue(any("该轨迹的目标级告警" == item.value for item in app.subheader))


if __name__ == "__main__":
    unittest.main()
