
import json
import os
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st

from detection.yolo_detector import YOLODetector
from analysis.vlm_reviewer import VLMReviewer
from analysis.miss_analyzer import analyze_possible_misses
from evidence.evidence_manager import EvidenceManager

from video_pipeline import analyze_video
from video_dashboard import show_video_tasks
from evidence.video_evidence import VIDEO_REPORT_ROOT


st.set_page_config(
    page_title="智能感知系统",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 基于目标检测与多模态大模型复核的智能感知系统")
st.caption(
    "YOLO 目标检测 · DeepSeek 多模态复核 · "
    "疑似漏检分析 · 证据追踪"
)


# ==============================
# 通用配置
# ==============================

IMAGE_TASK_ROOT = Path("data/results/tasks")
VIDEO_UPLOAD_ROOT = Path("data/input/videos/web_uploads")
LEGACY_REPORT = Path("evidence/bus_evidence_report.json")


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def show_image(path, caption):
    if not path:
        st.warning(f"{caption}路径为空。")
        return

    image_path = Path(path)

    if image_path.exists():
        st.image(
            str(image_path),
            caption=caption,
            use_container_width=True
        )
    else:
        st.warning(f"图片不存在：{path}")


def create_task_dir(root):
    task_id = (
        datetime.now().strftime("%Y%m%d_%H%M%S")
        + "_"
        + uuid.uuid4().hex[:8]
    )

    task_dir = root / task_id
    task_dir.mkdir(parents=True, exist_ok=False)

    return task_dir


# ==============================
# 图像证据报告展示
# ==============================

def show_image_report(report_path):
    if not report_path or not Path(report_path).exists():
        st.info("请先上传图片并运行检测，或选择已有报告。")
        return

    report = load_json(report_path)

    st.subheader("一、检测任务概况")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "检测目标数量",
        report.get("total_detections", 0)
    )

    col2.metric(
        "证据数量",
        report.get("total_evidence", 0)
    )

    col3.metric(
        "告警数量",
        report.get("alert_count", 0)
    )

    col4.metric(
        "人工复核要求",
        "需要"
        if report.get("manual_review_required", False)
        else "暂不需要"
    )

    st.divider()

    st.subheader("二、原始图片")
    show_image(report.get("source"), "原始检测图片")

    st.divider()

    st.subheader("三、目标检测与 VLM 复核结果")

    evidence_list = report.get("evidence", [])

    if not evidence_list:
        st.info("当前没有检测目标。")
    else:
        selected_index = st.selectbox(
            "选择要查看的检测目标",
            range(len(evidence_list)),
            format_func=lambda i: (
                f"{evidence_list[i].get('evidence_id')} - "
                f"{evidence_list[i].get('class_name')}"
            ),
            key="image_evidence_selection"
        )

        item = evidence_list[selected_index]

        left, right = st.columns(2)

        with left:
            st.markdown("#### YOLO 目标裁剪图")
            show_image(
                item.get("crop_path"),
                "目标裁剪图片"
            )

        with right:
            st.markdown("#### 检测信息")
            st.write("证据编号：", item.get("evidence_id"))
            st.write("检测类别：", item.get("class_name"))
            st.write("置信度：", item.get("confidence"))
            st.write("目标框：", item.get("bbox"))
            st.write("复核状态：", item.get("review_status"))

        st.markdown("#### DeepSeek VLM 复核意见")
        st.write(item.get("vlm_review", "暂无复核结果"))

    st.divider()

    st.subheader("四、疑似漏检分析")
    st.write(report.get("miss_analysis", "暂无漏检分析结果"))

    st.divider()

    st.subheader("五、告警信息")

    alerts = report.get("alerts", [])

    if alerts:
        for alert in alerts:
            st.warning(
                f"{alert.get('alert_id')} | "
                f"{alert.get('type')} | "
                f"{alert.get('message')}"
            )
    else:
        st.success("当前没有发现需要特别提示的告警。")

    st.divider()

    st.subheader("六、证据报告信息")

    st.write("报告编号：", report.get("report_id"))
    st.write("生成时间：", report.get("created_at"))
    st.write("原始图片：", report.get("source"))

    with st.expander("查看完整证据报告 JSON"):
        st.json(report)

    st.caption(
        "提示：VLM 复核和疑似漏检分析仅供辅助参考，"
        "最终判断应由人工完成。"
    )


# ==============================
# 图像上传与自动处理
# ==============================

def image_detection_page():
    st.header("图像上传与智能检测")

    uploaded_image = st.file_uploader(
        "上传待检测图片",
        type=["jpg", "jpeg", "png", "webp"],
        key="image_upload"
    )

    device_choice = st.selectbox(
        "检测设备",
        ["GPU", "CPU"],
        key="image_device"
    )

    device = 0 if device_choice == "GPU" else "cpu"

    if uploaded_image is not None:
        st.image(
            uploaded_image,
            caption="待检测图片预览",
            use_container_width=True
        )

        if st.button(
            "开始完整检测",
            type="primary",
            key="start_image_detection"
        ):
            task_dir = create_task_dir(IMAGE_TASK_ROOT)

            input_path = task_dir / Path(uploaded_image.name).name

            with open(input_path, "wb") as file:
                file.write(uploaded_image.getvalue())

            input_path = input_path.resolve()
            task_dir = task_dir.resolve()

            try:
                with st.spinner("正在执行 YOLO 目标检测……"):
                    detector = YOLODetector(
                        model_path="yolo11n.pt",
                        device=device,
                        output_dir=str(task_dir)
                    )

                    yolo_json = detector.detect_and_export(
                        str(input_path)
                    )

                st.success("YOLO 检测完成。")

                with st.spinner("正在调用 DeepSeek 复核目标……"):
                    reviewer = VLMReviewer(
                        output_dir=str(task_dir)
                    )

                    review_json = reviewer.review_json(
                        yolo_json,
                        output_filename="vlm_review.json"
                    )

                st.success("目标复核完成。")

                with st.spinner("正在分析疑似漏检……"):
                    miss_json = analyze_possible_misses(
                        yolo_json,
                        output_dir=str(task_dir),
                        output_filename="miss_analysis.json"
                    )

                st.success("疑似漏检分析完成。")

                with st.spinner("正在生成最终证据报告……"):
                    manager = EvidenceManager(
                        output_dir=str(task_dir)
                    )

                    report_path = manager.create_report(
                        yolo_json,
                        review_json,
                        miss_json,
                        output_filename="evidence_report.json"
                    )

                st.session_state["latest_image_report"] = str(
                    Path(report_path).resolve()
                )

                st.success("完整图像检测任务已经完成！")

                st.write("任务保存目录：", str(task_dir))
                st.write("证据报告：", str(report_path))

            except Exception as error:
                st.error(f"图像处理失败：{error}")
                st.exception(error)

    st.divider()

    st.header("图像检测报告")

    report_options = []

    if LEGACY_REPORT.exists():
        report_options.append(str(LEGACY_REPORT))

    if IMAGE_TASK_ROOT.exists():
        report_options.extend(
            str(path)
            for path in sorted(
                IMAGE_TASK_ROOT.glob("*/evidence_report.json"),
                reverse=True
            )
        )

    latest_report = st.session_state.get("latest_image_report")

    if latest_report and Path(latest_report).exists():
        if latest_report not in report_options:
            report_options.insert(0, latest_report)

    if report_options:
        selected_report = st.selectbox(
            "选择图像检测报告",
            report_options,
            index=(
                report_options.index(latest_report)
                if latest_report in report_options
                else 0
            ),
            key="image_report_selection"
        )

        show_image_report(selected_report)
    else:
        st.info("目前还没有图像检测报告。")


# ==============================
# 视频上传与自动处理
# ==============================

def video_detection_page():
    st.header("视频上传与智能检测")

    uploaded_video = st.file_uploader(
        "上传待检测视频",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_upload"
    )

    sample_seconds = st.number_input(
        "关键帧抽样间隔（秒）",
        min_value=0.1,
        max_value=30.0,
        value=1.0,
        step=0.5
    )

    review_limit = st.slider(
        "最多调用 DeepSeek 复核的关键帧数量",
        min_value=0,
        max_value=10,
        value=0,
        help="设置为 0 表示只运行 YOLO 检测，不调用 VLM。"
    )
    review_crop_limit = st.number_input(
        "每帧复核附带的目标裁剪图上限",
        min_value=0, max_value=10, value=6, step=1,
        help="0 为原图与检测信息；其他数值优先附带低置信度目标的裁剪图。",
    )

    device_choice = st.selectbox(
        "视频检测设备",
        ["GPU", "CPU"],
        key="video_device"
    )

    device = "0" if device_choice == "GPU" else "cpu"

    if uploaded_video is not None:
        st.info(f"已选择视频：{uploaded_video.name}")

        if st.button(
            "开始视频检测",
            type="primary",
            key="start_video_detection"
        ):
            VIDEO_UPLOAD_ROOT.mkdir(
                parents=True,
                exist_ok=True
            )

            video_name = Path(uploaded_video.name).name
            video_path = (
                VIDEO_UPLOAD_ROOT
                / f"{uuid.uuid4().hex[:8]}_{video_name}"
            )

            with open(video_path, "wb") as file:
                file.write(uploaded_video.getvalue())

            try:
                reviewer = None

                if review_limit > 0:
                    from vlm.deepseek_client import DeepSeekClient

                    client = DeepSeekClient()
                    client.client = client.client.with_options(
                        timeout=120.0,
                        max_retries=1
                    )
                    reviewer = client.review_image

                with st.spinner(
                    "正在抽取视频关键帧并执行目标检测，请稍候……"
                ):
                    report_path = analyze_video(
                        video_path.resolve(),
                        Path(VIDEO_REPORT_ROOT),
                        model_path="yolo11n.pt",
                        device=device,
                        sample_seconds=sample_seconds,
                        review_limit=review_limit,
                        review_crop_limit=review_crop_limit,
                        review_image=reviewer
                    )

                st.session_state["latest_video_report"] = str(
                    report_path.resolve()
                )

                st.success("视频检测任务完成！")
                st.write("视频报告：", str(report_path))

            except Exception as error:
                st.error(f"视频处理失败：{error}")
                st.exception(error)

    st.divider()

    st.header("已有视频任务")

    show_video_tasks()


# ==============================
# 页面导航
# ==============================

page = st.sidebar.radio(
    "功能导航",
    [
        "图像检测",
        "视频检测",
        "视频任务记录"
    ]
)

if page == "图像检测":
    image_detection_page()

elif page == "视频检测":
    video_detection_page()

elif page == "视频任务记录":
    show_video_tasks()
