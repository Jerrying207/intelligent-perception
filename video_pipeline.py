
"""Sample a video, detect objects, and review frames with full-scene and object images."""

import argparse
from collections.abc import Callable
from datetime import datetime
import json
import math
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import cv2
from ultralytics import YOLO

from detection.video_tracker import SampledFrameTracker
from evidence.video_evidence import VIDEO_REPORT_ROOT, attach_video_evidence


def analyze_video(
    video_path: Path,
    output_dir: Path,
    *,
    model_path: str = "yolo11n.pt",
    device: str = "cpu",
    sample_seconds: float = 1.0,
    review_limit: int = 0,
    review_crop_limit: int = 6,
    review_image: Callable[[Path | list[Path], str], str] | None = None,
) -> Path:
    if not math.isfinite(sample_seconds) or sample_seconds <= 0:
        raise ValueError("抽帧间隔必须是有限的正数。")
    if review_limit < 0 or (review_limit > 0 and review_image is None):
        raise ValueError("复核数量必须非负，启用复核时必须配置图像复核接口。")
    if type(review_crop_limit) is not int or not 0 <= review_crop_limit <= 10:
        raise ValueError("每帧复核裁剪图数量必须在 0 到 10 之间。")
    if not video_path.is_file():
        raise FileNotFoundError(f"视频文件不存在：{video_path}")

    start = perf_counter()
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise ValueError(f"无法打开视频：{video_path}")
        ok, image = capture.read()
        if not ok:
            raise ValueError(f"视频没有可解码的画面：{video_path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("视频未提供有效帧率，无法按时间间隔抽帧。")
        reported_frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        interval_frames = fps * sample_seconds
        if not math.isfinite(interval_frames):
            raise ValueError("抽帧间隔超出可处理范围。")
        stride = max(1, round(interval_frames))
        load_start = perf_counter()
        model = YOLO(model_path)
        model_load_seconds = perf_counter() - load_start
        output_dir.mkdir(parents=True, exist_ok=True)
        run_dir = Path(mkdtemp(prefix=f"{video_path.stem}_", dir=output_dir))
        (run_dir / "frames").mkdir()
        (run_dir / "crops").mkdir()

        frames = []
        tracker = SampledFrameTracker()
        decoded_frames = 0
        while ok:
            if decoded_frames % stride == 0:
                timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if not math.isfinite(timestamp) or timestamp < 0:
                    timestamp = decoded_frames / fps
                if frames and timestamp <= frames[-1]["timestamp_seconds"]:
                    previous_timestamp = frames[-1]["timestamp_seconds"]
                    timestamp = max(decoded_frames / fps, previous_timestamp + stride / fps)
                frame = detect_frame(
                    model, device, run_dir, image, decoded_frames, timestamp
                )
                tracker.update(frame)
                frames.append(frame)
            decoded_frames += 1
            ok, image = capture.read()
    finally:
        capture.release()

    if review_image is not None:
        for position in review_positions(len(frames), review_limit):
            frame = frames[position]
            frame["review"] = review_frame(run_dir, frame, review_image, review_crop_limit)

    processing_seconds = perf_counter() - start
    reviews = [
        frame["review"] for frame in frames
        if frame["review"]["status"] != "not_selected"
    ]
    expected_frames = (
        int(reported_frame_count)
        if math.isfinite(reported_frame_count) and reported_frame_count > 0
        else None
    )
    warnings = []
    if expected_frames is not None and decoded_frames < expected_frames:
        warnings.append("解码帧数少于容器报告值，请检查视频是否截断或元数据是否准确。")

    report = {
        "schema_version": 3,
        "source": str(video_path.resolve()),
        "settings": {
            "yolo_model": model_path,
            "device": device,
            "requested_sample_seconds": sample_seconds,
            "sample_stride_frames": stride,
            "review_limit": review_limit,
            "review_crop_limit": review_crop_limit,
            "tracking": "sampled_class_motion_hungarian",
            "tracking_max_missed": tracker.max_missed,
        },
        "video": {
            "fps": fps,
            "container_frame_count": expected_frames,
            "decoded_frames": decoded_frames,
        },
        "summary": {
            "keyframes": len(frames),
            "detections": sum(len(frame["detections"]) for frame in frames),
            "review_attempts": len(reviews),
            "reviews_succeeded": sum(review["status"] == "success" for review in reviews),
            "reviews_failed": sum(review["status"] == "error" for review in reviews),
            "review_images": sum(len(review["inputs"]["images"]) for review in reviews),
            "tracks": len(tracker.tracks),
            "multi_frame_tracks": sum(len(track["observations"]) > 1 for track in tracker.tracks),
        },
        "timing": {
            "model_load_seconds": model_load_seconds,
            "yolo_total_seconds": sum(frame["yolo_seconds"] for frame in frames),
            "review_total_seconds": sum(review["seconds"] for review in reviews),
            "processing_seconds": processing_seconds,
            "source_frames_per_second": decoded_frames / processing_seconds,
        },
        "warnings": warnings,
        "frames": frames,
        "tracks": tracker.tracks,
    }
    attach_video_evidence(
        report,
        task_id=run_dir.name,
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
    )
    report_path = run_dir / "video_report.json"
    temp_report = report_path.with_suffix(".tmp")
    temp_report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temp_report.replace(report_path)
    return report_path


def detect_frame(model, device, run_dir, image, frame_index, timestamp):
    start = perf_counter()
    result = model.predict(source=image, device=device, save=False, verbose=False)[0]
    yolo_seconds = perf_counter() - start

    height, width = image.shape[:2]
    detections = []

    for number, box in enumerate(result.boxes, start=1):
        class_id = int(box.cls.item())
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        detection = {
            "detection_id": number,
            "class_id": class_id,
            "class_name": result.names[class_id],
            "confidence": round(box.conf.item(), 6),
            "bbox": [round(value, 2) for value in [x1, y1, x2, y2]],
        }

        # 在目标框周围保留约 15% 的边缘，提供局部环境信息。
        box_width = x2 - x1
        box_height = y2 - y1
        pad_x = box_width * 0.15
        pad_y = box_height * 0.15

        crop_x1 = max(0, int(math.floor(x1 - pad_x)))
        crop_y1 = max(0, int(math.floor(y1 - pad_y)))
        crop_x2 = min(width, int(math.ceil(x2 + pad_x)))
        crop_y2 = min(height, int(math.ceil(y2 + pad_y)))

        if crop_x2 > crop_x1 and crop_y2 > crop_y1:
            crop = image[crop_y1:crop_y2, crop_x1:crop_x2]
            crop_path = (
                f"crops/frame_{frame_index:06d}_det_{number:03d}.jpg"
            )
            if not cv2.imwrite(str(run_dir / crop_path), crop):
                raise OSError(f"目标裁剪图保存失败：{run_dir / crop_path}")
            detection["crop_path"] = crop_path

        detections.append(detection)

    image_path = f"frames/frame_{frame_index:06d}.jpg"
    annotated_path = f"frames/frame_{frame_index:06d}_yolo.jpg"

    for path, pixels in [(image_path, image), (annotated_path, result.plot())]:
        if not cv2.imwrite(str(run_dir / path), pixels):
            raise OSError(f"关键帧保存失败：{run_dir / path}")

    return {
        "frame_index": frame_index,
        "timestamp_seconds": round(timestamp, 6),
        "image_width": width,
        "image_height": height,
        "image_path": image_path,
        "annotated_path": annotated_path,
        "detections": detections,
        "yolo_seconds": yolo_seconds,
        "review": {"status": "not_selected"},
    }


def review_positions(frame_count, review_limit):
    count = min(frame_count, review_limit)
    if count <= 1:
        return [frame_count // 2] if count else []
    return [round(index * (frame_count - 1) / (count - 1)) for index in range(count)]


def review_frame(run_dir, frame, review_image, crop_limit=6):
    records = json.dumps(frame["detections"], ensure_ascii=False, separators=(",", ":"))

    inputs = [{"image_index": 1, "kind": "frame", "path": frame["image_path"]}]
    image_paths = [run_dir / frame["image_path"]]
    crop_descriptions = []

    crop_candidates = sorted(
        (detection for detection in frame["detections"]
         if detection.get("crop_path") and (run_dir / detection["crop_path"]).is_file()),
        key=lambda detection: (detection["confidence"], detection["detection_id"]),
    )
    for detection in crop_candidates[:crop_limit]:
        crop_path = detection["crop_path"]
        image_paths.append(run_dir / crop_path)
        inputs.append({
            "image_index": len(image_paths), "kind": "crop", "path": crop_path,
            "detection_id": detection["detection_id"], "track_id": detection.get("track_id"),
        })
        crop_descriptions.append(
            f"第{len(image_paths)}张图对应 detection_id={detection['detection_id']}，"
            f"类别={detection['class_name']}。"
        )

    crop_info = " ".join(crop_descriptions) if crop_descriptions else "本次请求仅包含完整原始帧。"

    prompt = (
        "你正在辅助分析无人化搜救场景的视频画面。"
        "第一张图片是完整原始视频帧，用于理解整体环境、地形和目标之间的关系；"
        "后续图片是带有少量边缘上下文的目标局部裁剪图，顺序与下方说明一致。"
        "仅说明中列出的目标附有局部图，其他目标只根据完整原图和检测信息判断。"
        "请结合完整场景和局部细节，不要只根据局部图孤立判断。"
        "分析 YOLO 检测目标是否与原始画面一致，指出疑似误检或无法判断的目标，"
        "并引用 detection_id。"
        "同时观察完整画面中是否存在明显未被 YOLO 覆盖的人员或车辆，"
        "如有则列出疑似漏检及其在画面中的大致位置。"
        "可以描述可见的环境线索，但不要仅凭单张图片推断人员身份、伤情或真实危险程度。"
        "证据不足时明确说明无法判断，不要猜测。"
        "保留不确定性并简述画面依据。只输出 JSON，格式如下："
        '{"summary":"简短复核意见","findings":[{"type":"疑似误检",'
        '"detection_id":1,"reason":"画面依据"}]}。'
        "findings 只记录需要人工检查的问题，type 仅可为疑似误检、疑似漏检、无法判断。"
        "疑似误检必填检测编号，疑似漏检和整帧无法判断的检测编号填 null。"
        "如果没有问题，findings 填空数组。"
        f"画面尺寸：{frame['image_width']} × {frame['image_height']}；"
        f"方框坐标为 [x1, y1, x2, y2]，单位是像素。"
        f"YOLO 结果：{records}。局部图顺序说明：{crop_info}"
    )

    start = perf_counter()
    try:
        response = review_image(image_paths, prompt)
        if not isinstance(response, str) or not response.strip():
            raise ValueError("复核接口返回空内容")
        review = {"status": "success", "response": response}
    except Exception as error:
        review = {"status": "error", "error_type": type(error).__name__}
        status_code = getattr(error, "status_code", None)
        if status_code is not None:
            review["http_status"] = status_code

    review["seconds"] = perf_counter() - start
    review["inputs"] = {
        "mode": "joint" if crop_descriptions else "frame_only",
        "images": inputs,
        "omitted_crops": len(crop_candidates) - len(crop_descriptions),
    }
    return review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="本地视频文件")
    parser.add_argument("--output-dir", type=Path, default=VIDEO_REPORT_ROOT)
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sample-seconds", type=float, default=1.0, help="关键帧间隔（秒）")
    parser.add_argument("--review-limit", type=int, default=0, help="最多复核帧数，0 表示只检测")
    parser.add_argument("--review-crop-limit", type=int, choices=range(11), default=6,
                        help="每帧附带的目标裁剪图上限，0 表示原图与检测信息")
    args = parser.parse_args()

    reviewer = None
    try:
        if args.review_limit > 0:
            from vlm.deepseek_client import DeepSeekClient

            client = DeepSeekClient()
            # 复核上限按关键帧数计，每次请求最多额外重试一次。
            client.client = client.client.with_options(timeout=120.0, max_retries=1)
            reviewer = client.review_image

        report_path = analyze_video(
            args.video,
            args.output_dir,
            model_path=args.model,
            device=args.device,
            sample_seconds=args.sample_seconds,
            review_limit=args.review_limit,
            review_crop_limit=args.review_crop_limit,
            review_image=reviewer,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"视频处理失败：{error}\n")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    summary = report["summary"]
    timing = report["timing"]
    print(
        f"读取 {report['video']['decoded_frames']} 帧，抽取 {summary['keyframes']} 帧，"
        f"检测框 {summary['detections']} 个"
    )
    print(
        f"复核请求 {summary['review_attempts']} 次，成功 {summary['reviews_succeeded']} 次，"
        f"失败 {summary['reviews_failed']} 次"
    )
    print(f"任务 {report['task_id']}，告警 {report['alert_count']} 条")
    print(
        f"处理 {timing['processing_seconds']:.3f} 秒，"
        f"YOLO {timing['yolo_total_seconds']:.3f} 秒，"
        f"复核 {timing['review_total_seconds']:.3f} 秒"
    )
    print(f"报告：{report_path}")


if __name__ == "__main__":
    main()
