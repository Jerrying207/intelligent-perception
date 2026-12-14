"""Browse saved video tasks from the existing Streamlit app."""

import cv2
import streamlit as st

from evidence.video_evidence import VIDEO_REPORT_ROOT, load_video_report, resolve_video_image


def show_video_tasks(root=VIDEO_REPORT_ROOT):
    st.header("视频任务")
    reports = sorted(root.glob("*/video_report.json"))
    if not reports:
        st.info("暂无视频任务。运行 video_pipeline.py 生成报告后，刷新页面。")
        return

    report_path = st.selectbox(
        "选择视频任务", reports, format_func=lambda path: path.parent.name, key="video_task",
    )
    try:
        report = load_video_report(report_path)
    except (OSError, ValueError, KeyError, TypeError) as error:
        st.error(f"无法读取该视频报告 · {error}")
        return

    source = (report.get("source") or "").replace("\\", "/").split("/")[-1]
    st.caption(f"{source} · 任务 {report['task_id']} · {report['created_at']}")
    frames = report["frames"]
    tracks = report.get("tracks", [])
    alerts = report.get("alerts", [])
    summary = report.get("summary", {})
    columns = st.columns(5 if "tracks" in report else 4)
    columns[0].metric("关键帧", len(frames))
    columns[1].metric("YOLO 检测框", summary.get("detections", 0))
    columns[2].metric("复核成功", summary.get("reviews_succeeded", 0))
    columns[3].metric("任务告警", len(alerts))
    if "tracks" in report:
        columns[4].metric("跨帧轨迹", summary.get("multi_frame_tracks", 0))
    for warning in report.get("warnings", []):
        st.warning(warning)

    frames_tab, alerts_tab, tracks_tab = st.tabs(["关键帧与复核", "任务告警", "目标轨迹"])
    with frames_tab:
        if frames:
            show_video_frames(report_path.parent, frames, alerts)
        else:
            st.info("此任务没有可查看的关键帧。")
    with alerts_tab:
        if alerts:
            st.dataframe([
                {
                    "告警编号": alert["alert_id"],
                    "类型": alert["type"],
                    "帧号": alert["frame_index"],
                    "轨迹 ID": alert.get("track_id"),
                    "时间（秒）": alert["timestamp_seconds"],
                    "说明": alert["message"],
                }
                for alert in alerts
            ], hide_index=True)
        else:
            st.info("该任务没有记录告警。")
    with tracks_tab:
        if tracks:
            show_video_tracks(report_path.parent, frames, tracks, alerts)
        else:
            st.info("该任务暂无轨迹记录。旧报告可重新运行视频检测以生成轨迹。")


def show_video_frames(task_dir, frames, alerts):
    alerts_by_frame = {}
    for alert in alerts:
        alerts_by_frame.setdefault(alert["frame_index"], []).append(alert)
    frame_index = st.selectbox(
        "选择关键帧",
        range(len(frames)),
        format_func=lambda i: (
            f"第 {frames[i]['frame_index']} 帧 · "
            f"{frames[i]['timestamp_seconds']:.2f} 秒 · "
            f"{len(alerts_by_frame.get(frames[i]['frame_index'], []))} 条告警"
        ),
        key=f"video_frame_{task_dir.name}",
    )
    frame = frames[frame_index]
    st.caption(f"证据编号 {frame['evidence_id']}")
    original, annotated = st.columns(2)
    with original:
        show_evidence_image(task_dir, frame.get("image_path"), "原始关键帧")
    with annotated:
        show_evidence_image(task_dir, frame.get("annotated_path"), "YOLO 检测画面")

    st.subheader("DeepSeek 复核意见")
    review = frame.get("review", {})
    review_inputs = review.get("inputs")
    if review_inputs:
        mode = "原图＋检测信息＋裁剪图" if review_inputs["mode"] == "joint" else "原图＋检测信息"
        st.caption(
            f"复核输入：{mode} · {len(review_inputs['images'])} 张图片 · "
            f"{review.get('seconds', 0):.2f} 秒"
        )
        if review.get("status") == "success" and review.get("structured_valid") is False:
            st.caption("复核回复格式需人工确认，请查看原文。")
        with st.expander("查看送审图片顺序"):
            st.dataframe([
                {"图片序号": item["image_index"], "目标编号": item.get("detection_id"),
                 "轨迹 ID": item.get("track_id"), "证据路径": item["path"]}
                for item in review_inputs["images"]
            ], hide_index=True)
            st.caption(f"未附送的有效目标裁剪图：{review_inputs['omitted_crops']} 张")
    if review.get("status") == "success":
        if review.get("summary"):
            st.text(review["summary"])
            with st.expander("查看原始模型回复"):
                st.text(review.get("response", ""))
        else:
            st.text(review.get("response", ""))
    elif review.get("status") == "error":
        st.caption("此帧的复核请求失败。")
    else:
        st.caption("此帧未送交复核。")

    for alert in alerts_by_frame.get(frame["frame_index"], []):
        detection_id = alert.get("detection_id")
        target = f" · 目标 {detection_id}" if detection_id is not None else ""
        if alert.get("track_id") is not None:
            target += f" · 轨迹 {alert['track_id']}"
        st.warning(f"{alert['alert_id']} · {alert['type']}{target} · {alert['message']}")
    if frame.get("detections"):
        detections = frame["detections"]
        st.subheader("目标检测与证据")
        st.dataframe(detections, hide_index=True)
        chosen = st.selectbox(
            "选择目标裁剪图", range(len(detections)),
            format_func=lambda i: (
                f"目标 {detections[i]['detection_id']} · {detections[i]['class_name']} · "
                f"轨迹 {detections[i].get('track_id', '—')}"
            ),
            key=f"video_detection_{task_dir.name}_{frame['frame_index']}",
        )
        detection = detections[chosen]
        if detection.get("crop_path"):
            show_evidence_image(task_dir, detection["crop_path"], "目标裁剪证据")
        else:
            st.caption("此目标没有保存裁剪图。")


def show_video_tracks(task_dir, frames, tracks, alerts):
    track_index = st.selectbox(
        "选择目标轨迹", range(len(tracks)),
        index=max(range(len(tracks)), key=lambda i: len(tracks[i]["observations"])),
        format_func=lambda i: (
            f"ID {tracks[i]['track_id']} · {tracks[i]['class_name']} · "
            f"{len(tracks[i]['observations'])} 个采样点"
        ),
        key=f"video_track_{task_dir.name}",
    )
    track = tracks[track_index]
    observations = track["observations"]
    frame_order = {frame["frame_index"]: index for index, frame in enumerate(frames)}
    index = st.selectbox(
        "定位轨迹关键帧", range(len(observations)), index=len(observations) - 1,
        format_func=lambda i: (
            f"第 {observations[i]['frame_index']} 帧 · {observations[i]['timestamp_seconds']:.2f} 秒"
        ),
        key=f"video_track_frame_{task_dir.name}_{track['track_id']}",
    )
    observation = observations[index]
    frame = frames[frame_order[observation["frame_index"]]]
    image = resolve_video_image(task_dir, frame.get("image_path"))
    pixels = cv2.imread(str(image)) if image else None
    st.caption("轨迹为画面像素坐标中的采样点，漏检间隔处不绘制连线。")
    if pixels is not None:
        draw_track(pixels, observations[:index + 1], frame_order, track["track_id"])
        st.image(pixels, channels="BGR", caption=f"轨迹 ID {track['track_id']}")
    else:
        st.warning("原始关键帧缺失。")
    detection = next((d for d in frame["detections"]
                      if d["detection_id"] == observation["detection_id"]), None)
    st.caption(f"证据编号 {frame['evidence_id']} · 目标 {observation['detection_id']}")
    if detection and detection.get("crop_path"):
        show_evidence_image(task_dir, detection["crop_path"], "对应目标裁剪图")
    review = frame.get("review", {})
    st.subheader("所选帧复核意见")
    st.text(review.get("summary") or review.get("response") or {
        "error": "此帧的复核请求失败。", "not_selected": "此帧未送交复核。",
    }.get(review.get("status"), "暂无复核意见。"))
    st.dataframe([
        {"帧号": item["frame_index"], "时间（秒）": item["timestamp_seconds"],
         "中心点": item["center"], "目标编号": item["detection_id"]}
        for item in observations
    ], hide_index=True)
    st.subheader("该轨迹的目标级告警")
    track_alerts = [item for item in alerts if item.get("track_id") == track["track_id"]]
    if track_alerts:
        st.dataframe(track_alerts, hide_index=True)
    else:
        st.info("该轨迹暂无目标级告警。")


def draw_track(pixels, observations, frame_order, track_id):
    previous = None
    for observation in observations:
        point = tuple(round(value) for value in observation["center"])
        sample = frame_order[observation["frame_index"]]
        if previous is not None and sample == previous[1] + 1:
            cv2.line(pixels, previous[0], point, (40, 210, 255), 3)
        cv2.circle(pixels, point, 4, (40, 210, 255), -1)
        previous = (point, sample)
    x1, y1, x2, y2 = map(round, observations[-1]["bbox"])
    cv2.rectangle(pixels, (x1, y1), (x2, y2), (40, 210, 255), 2)
    cv2.putText(pixels, f"ID {track_id}", (max(0, x1), max(18, y1)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 210, 255), 2)


def show_evidence_image(task_dir, relative_path, caption):
    image = resolve_video_image(task_dir, relative_path)
    if image is not None:
        st.image(str(image), caption=caption)
    else:
        st.warning(f"{caption}缺失。请把报告和 frames 文件夹放在同一个任务目录。")
