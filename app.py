
import json
import os
import streamlit as st

from video_dashboard import show_video_tasks


st.set_page_config(
    page_title="智能感知系统",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 基于目标检测与多模态大模型复核的智能感知系统")
st.caption("YOLO 目标检测 · DeepSeek 多模态复核 · 疑似漏检分析 · 证据追踪")

REPORT_PATH = "evidence/bus_evidence_report.json"


@st.cache_data
def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def show_image(path, caption):
    if path and os.path.exists(path):
        st.image(path, caption=caption, use_container_width=True)
    else:
        st.warning(f"图片不存在：{path}")


report_type = st.sidebar.radio(
    "报告类型", ["图像证据", "视频任务"], index=0 if os.path.exists(REPORT_PATH) else 1,
)
if report_type == "视频任务":
    show_video_tasks()
    st.stop()


if not os.path.exists(REPORT_PATH):
    st.error("没有找到证据报告，请先运行 evidence/evidence_manager.py")
    st.stop()


report = load_json(REPORT_PATH)

st.subheader("一、检测任务概况")

col1, col2, col3, col4 = st.columns(4)

col1.metric("检测目标数量", report.get("total_detections", 0))
col2.metric("证据数量", report.get("total_evidence", 0))
col3.metric("告警数量", report.get("alert_count", 0))

manual_review = report.get("manual_review_required", False)
col4.metric(
    "人工复核要求",
    "需要" if manual_review else "暂不需要"
)

st.divider()

st.subheader("二、原始图片")

source_path = report.get("source")
show_image(source_path, "原始检测图片")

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
        )
    )

    item = evidence_list[selected_index]

    left, right = st.columns(2)

    with left:
        st.markdown("#### YOLO 目标裁剪图")
        show_image(item.get("crop_path"), "目标裁剪图片")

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
st.write("原始图片：", source_path)

with st.expander("查看完整证据报告 JSON"):
    st.json(report)

st.caption("提示：VLM 复核和疑似漏检分析仅供辅助参考，最终判断应由人工完成。")
