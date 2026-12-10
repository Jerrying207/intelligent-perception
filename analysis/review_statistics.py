
import json
import os
import re
from collections import Counter


def extract_status(review_text):
    """从 VLM 返回的文字中提取复核状态"""

    if not review_text:
        return "未识别"

    match = re.search(
        r"复核状态\s*[:：]\s*(一致|疑似误检|无法判断)",
        review_text
    )

    if match:
        return match.group(1)

    return "未识别"


def generate_statistics(json_path):
    """统计 VLM 复核结果"""

    if not os.path.exists(json_path):
        raise FileNotFoundError(
            f"复核结果文件不存在：{json_path}"
        )

    with open(json_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    results = data.get("results", [])

    counter = Counter()

    for item in results:
        if not item.get("review_success"):
            counter["调用失败"] += 1
            continue

        status = extract_status(item.get("vlm_review"))
        item["review_status"] = status
        counter[status] += 1

    statistics = {
        "source": data.get("source"),
        "total_detections": data.get("total_detections", 0),
        "total_reviews": len(results),
        "statistics": {
            "一致": counter["一致"],
            "疑似误检": counter["疑似误检"],
            "无法判断": counter["无法判断"],
            "未识别": counter["未识别"],
            "调用失败": counter["调用失败"]
        },
        "results": results
    }

    output_path = os.path.join(
        "data",
        "results",
        "bus_review_statistics.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            statistics,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\n========== VLM 复核统计 ==========")
    print(f"检测目标总数：{statistics['total_detections']}")

    for status, count in statistics["statistics"].items():
        print(f"{status}：{count}")

    print(f"\n统计结果已保存：{output_path}")

    return statistics


if __name__ == "__main__":
    generate_statistics(
        "data/results/bus_vlm_review.json"
    )
