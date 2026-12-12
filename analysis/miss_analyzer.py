
import json
import os
from collections import Counter

from vlm.deepseek_client import deepseek_vlm_infer


def analyze_possible_misses(
    json_path,
    output_dir="data/results",
    output_filename="miss_analysis.json"
):
    """结合原始图片和 YOLO 检测记录，分析疑似漏检目标"""

    if not os.path.exists(json_path):
        raise FileNotFoundError(f"检测结果不存在：{json_path}")

    with open(json_path, "r", encoding="utf-8") as file:
        yolo_data = json.load(file)

    image_path = yolo_data.get("source")

    if not image_path or not os.path.exists(image_path):
        raise FileNotFoundError(f"原始图片不存在：{image_path}")

    detections = yolo_data.get("detections", [])

    class_counter = Counter(
        item["class_name"] for item in detections
    )

    detected_summary = "\n".join(
        f"- {class_name}: {count} 个"
        for class_name, count in class_counter.items()
    )

    if not detected_summary:
        detected_summary = "YOLO 没有检测到目标。"

    prompt = f"""
你是一个图像目标检测结果复核助手。

现在提供一张原始完整图片，以及 YOLO 模型在这张图片中的检测记录。

YOLO 检测记录：
{detected_summary}

请检查原始完整图片，重点关注以下问题：

1. 图片中是否还有明显可辨认的行人或车辆，
   但没有出现在 YOLO 的检测记录中？
2. 如果存在，请描述这些可能遗漏的目标及其大致位置。
3. 如果无法确定是否存在遗漏，请明确说明。
4. 不要把已经被 YOLO 检测到的目标重复报告为漏检。

请按照以下格式回答：

检查结论：发现疑似漏检 / 未发现明显漏检 / 无法判断
疑似遗漏目标：
大致位置：
判断依据：

注意：
- 这是辅助检查，不是真实标注结果。
- 不确定的目标不要猜测。
- 不要将图片中无法辨认的区域当作确定的漏检。
"""

    print("正在将原始图片交给 DeepSeek 检查疑似漏检……")
    print(f"原始图片：{image_path}")

    response = deepseek_vlm_infer(
        image_path=image_path,
        prompt=prompt
    )

    output_data = {
        "source": image_path,
        "yolo_total_detections": len(detections),
        "yolo_detected_classes": dict(class_counter),
        "analysis_type": "VLM 辅助疑似漏检分析",
        "warning": "VLM 分析结果仅供参考，需人工核验，不能作为真实漏检标签。",
        "vlm_analysis": response
    }

    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(
        output_dir,
        output_filename
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            output_data,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\n========== 疑似漏检分析结果 ==========")
    print(response)
    print(f"\n分析结果已保存：{output_path}")

    return output_path


if __name__ == "__main__":
    analyze_possible_misses(
        "data/results/bus_detections.json"
    )
