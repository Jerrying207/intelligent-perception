
import json
import os
from datetime import datetime


class EvidenceManager:
    """检测证据与告警管理器"""

    def __init__(self, output_dir="evidence"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def create_report(
        self,
        yolo_json,
        review_json,
        miss_json,
        output_filename="evidence_report.json"
    ):
        """整合 YOLO、VLM 复核和疑似漏检结果"""

        for path in [yolo_json, review_json, miss_json]:
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"证据文件不存在：{path}"
                )

        with open(yolo_json, "r", encoding="utf-8") as file:
            yolo_data = json.load(file)

        with open(review_json, "r", encoding="utf-8") as file:
            review_data = json.load(file)

        with open(miss_json, "r", encoding="utf-8") as file:
            miss_data = json.load(file)

        review_results = review_data.get("results", [])

        evidence_items = []
        alerts = []

        for index, item in enumerate(review_results, start=1):
            review_text = item.get("vlm_review") or ""

            if "复核状态：疑似误检" in review_text or \
               "复核状态: 疑似误检" in review_text:
                status = "疑似误检"
            elif "复核状态：一致" in review_text or \
                 "复核状态: 一致" in review_text:
                status = "一致"
            elif "复核状态：无法判断" in review_text or \
                 "复核状态: 无法判断" in review_text:
                status = "无法判断"
            else:
                status = "未识别"

            if not item.get("review_success"):
                status = "调用失败"

            evidence = {
                "evidence_id": f"OBJ_{index:04d}",
                "class_name": item.get("class_name"),
                "confidence": item.get("confidence"),
                "bbox": item.get("bbox"),
                "crop_path": item.get("crop_path"),
                "review_status": status,
                "vlm_review": review_text
            }

            evidence_items.append(evidence)

            if status in ["疑似误检", "无法判断", "调用失败", "未识别"]:
                alerts.append({
                    "alert_id": f"ALERT_{len(alerts) + 1:04d}",
                    "type": status,
                    "evidence_id": evidence["evidence_id"],
                    "message": f"目标 {evidence['class_name']} 需要人工检查"
                })

        miss_text = miss_data.get("vlm_analysis", "")

        if "发现疑似漏检" in miss_text:
            alerts.append({
                "alert_id": f"ALERT_{len(alerts) + 1:04d}",
                "type": "疑似漏检",
                "evidence_id": "FULL_IMAGE",
                "message": "原始图片中可能存在 YOLO 未检测到的目标，需要人工检查"
            })

        report = {
            "report_id": datetime.now().strftime(
                "REPORT_%Y%m%d_%H%M%S"
            ),
            "created_at": datetime.now().isoformat(
                timespec="seconds"
            ),
            "source": yolo_data.get("source"),
            "total_detections": yolo_data.get("total_detections", 0),
            "total_evidence": len(evidence_items),
            "alert_count": len(alerts),
            "evidence": evidence_items,
            "miss_analysis": miss_text,
            "alerts": alerts,
            "manual_review_required": len(alerts) > 0
        }

        output_path = os.path.join(
            self.output_dir,
            output_filename
        )

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(
                report,
                file,
                ensure_ascii=False,
                indent=4
            )

        print("\n========== 证据报告 ==========")
        print(f"检测目标：{report['total_detections']}")
        print(f"证据数量：{report['total_evidence']}")
        print(f"告警数量：{report['alert_count']}")
        print(
            "是否需要人工检查：",
            "是" if report["manual_review_required"] else "否"
        )
        print(f"报告保存位置：{output_path}")

        return output_path


if __name__ == "__main__":
    manager = EvidenceManager()

    manager.create_report(
        "data/results/bus_detections.json",
        "data/results/bus_vlm_review.json",
        "data/results/bus_miss_analysis.json"
    )
