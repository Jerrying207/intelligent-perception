"""Attach task and frame evidence to video reports and derive review alerts."""

from datetime import datetime
import json
from pathlib import Path


VIDEO_REPORT_ROOT = Path("data/results/video")
FINDING_TYPES = {"疑似误检", "疑似漏检", "无法判断"}


def attach_video_evidence(report, *, task_id, created_at):
    """Add evidence identifiers and alerts to a newly generated or legacy report."""
    alerts = []
    for frame in report["frames"]:
        frame["evidence_id"] = f"FRAME_{frame['frame_index']:06d}"
        detection_tracks = {
            item["detection_id"]: item.get("track_id") for item in frame.get("detections", [])
        }
        for finding in frame_findings(frame):
            alerts.append({
                "alert_id": f"ALERT_{len(alerts) + 1:04d}",
                "task_id": task_id,
                "evidence_id": frame["evidence_id"],
                "frame_index": frame["frame_index"],
                "timestamp_seconds": frame["timestamp_seconds"],
                "track_id": detection_tracks.get(finding.get("detection_id")),
                **finding,
            })
    report.update(
        task_id=task_id,
        created_at=created_at,
        alerts=alerts,
        alert_count=len(alerts),
        manual_review_required=bool(alerts),
    )


def frame_findings(frame):
    review = frame.get("review", {})
    status = review.get("status")
    if status == "error":
        details = [review.get("error_type", "接口异常")]
        if review.get("http_status") is not None:
            details.append(f"HTTP {review['http_status']}")
        return [{"type": "调用失败", "message": " · ".join(details)}]
    if status != "success":
        return []

    known_ids = {item["detection_id"] for item in frame.get("detections", [])}
    parsed = parse_review(review.get("response", ""), known_ids)
    review["structured_valid"] = parsed is not None
    if parsed is None:
        return [{
            "type": "复核需人工确认",
            "message": "复核回复缺少可识别的结构化结论，请查看原始意见。",
        }]
    summary, findings = parsed
    if summary:
        review["summary"] = summary
    return findings


def parse_review(response, known_ids):
    """Accept exact JSON or one fenced JSON block; keep free text for the reader."""
    if not isinstance(response, str):
        return None
    lines = response.strip().splitlines()
    if len(lines) >= 3 and lines[0].lower() in ("```json", "```") and lines[-1] == "```":
        lines = lines[1:-1]
    try:
        parsed = json.loads("\n".join(lines))
    except ValueError:
        return None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("findings"), list):
        return None
    findings = []
    for item in parsed["findings"]:
        if not isinstance(item, dict):
            return None
        kind, detection_id, reason = item.get("type"), item.get("detection_id"), item.get("reason")
        if not isinstance(kind, str) or kind not in FINDING_TYPES:
            return None
        if not isinstance(reason, str) or not reason.strip():
            return None
        if detection_id is None:
            if kind == "疑似误检":
                return None
        elif type(detection_id) is not int or detection_id not in known_ids or kind == "疑似漏检":
            return None
        findings.append({"type": kind, "detection_id": detection_id, "message": reason.strip()})
    summary = parsed.get("summary")
    return summary.strip() if isinstance(summary, str) else "", findings


def load_video_report(path):
    """Read one report, adding evidence in memory for reports from before this feature."""
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or not isinstance(report.get("frames"), list):
        raise ValueError("视频报告缺少关键帧列表。")
    for frame in report["frames"]:
        if (not isinstance(frame, dict) or type(frame.get("frame_index")) is not int
                or not isinstance(frame.get("timestamp_seconds"), (int, float))):
            raise ValueError("关键帧缺少有效的帧号或时间。")
    if "task_id" not in report:
        saved_at = datetime.fromtimestamp(path.stat().st_mtime).astimezone()
        attach_video_evidence(report, task_id=path.parent.name, created_at=saved_at.isoformat())
    return report


def resolve_video_image(task_dir, relative_path):
    if not isinstance(relative_path, str) or not relative_path:
        return None
    task_dir = task_dir.resolve()
    image = (task_dir / relative_path).resolve()
    if image.is_relative_to(task_dir) and image.is_file():
        return image
    return None
