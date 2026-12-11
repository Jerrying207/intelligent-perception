"""Browse saved video tasks from the existing Streamlit app."""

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
    alerts = report.get("alerts", [])
    summary = report.get("summary", {})
    columns = st.columns(4)
    columns[0].metric("关键帧", len(frames))
    columns[1].metric("YOLO 检测框", summary.get("detections", 0))
    columns[2].metric("复核成功", summary.get("reviews_succeeded", 0))
    columns[3].metric("任务告警", len(alerts))
    for warning in report.get("warnings", []):
        st.warning(warning)

    frames_tab, alerts_tab = st.tabs(["关键帧与复核", "任务告警"])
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
                    "时间（秒）": alert["timestamp_seconds"],
                    "说明": alert["message"],
                }
                for alert in alerts
            ], hide_index=True)
        else:
            st.info("该任务没有记录告警。")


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
        st.warning(f"{alert['alert_id']} · {alert['type']}{target} · {alert['message']}")
    if frame.get("detections"):
        with st.expander("查看 YOLO 检测记录"):
            st.dataframe(frame["detections"], hide_index=True)


def show_evidence_image(task_dir, relative_path, caption):
    image = resolve_video_image(task_dir, relative_path)
    if image is not None:
        st.image(str(image), caption=caption)
    else:
        st.warning(f"{caption}缺失。请把报告和 frames 文件夹放在同一个任务目录。")
