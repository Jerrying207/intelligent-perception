
import json
import os

from vlm.deepseek_client import deepseek_vlm_infer


class VLMReviewer:
    """使用 DeepSeek 多模态模型复核 YOLO 检测结果"""

    def __init__(self, output_dir="data/results"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def build_prompt(self, detection):
        """根据 YOLO 检测类别生成复核提示词"""

        class_name = detection["class_name"]
        confidence = detection["confidence"]

        prompt = f"""
你是一个目标检测结果复核助手。

YOLO 模型检测到的目标类别是：{class_name}
YOLO 模型给出的置信度是：{confidence:.4f}

请仔细观察我提供的目标裁剪图片，判断：

1. 图片中实际能否辨认出 YOLO 所说的目标？
2. 图片中的目标是否与 YOLO 给出的类别一致？
3. 图片是否太模糊、目标不完整或无法判断？
4. 简要说明你的判断依据。

请严格按照下面的格式回答：

复核状态：一致 / 疑似误检 / 无法判断
实际目标：
判断依据：

注意：
- 不要仅仅因为 YOLO 给出了某个类别就认定它正确。
- 如果图片信息不足，请明确回答无法判断。
- 不要猜测图片中看不清楚的内容。
"""
        return prompt

    def review_one(self, detection):
        """复核单个 YOLO 检测目标"""

        crop_path = detection["crop_path"]

        if not os.path.exists(crop_path):
            raise FileNotFoundError(f"裁剪图片不存在：{crop_path}")

        prompt = self.build_prompt(detection)

        print(f"正在复核：{detection['class_name']}")
        print(f"图片路径：{crop_path}")

        response = deepseek_vlm_infer(
            image_path=crop_path,
            prompt=prompt
        )

        return {
            "class_name": detection["class_name"],
            "confidence": detection["confidence"],
            "bbox": detection["bbox"],
            "crop_path": crop_path,
            "vlm_review": response
        }

    def review_json(self, json_path, output_filename="vlm_review.json"):
        """读取 YOLO JSON，并逐个复核检测目标"""

        if not os.path.exists(json_path):
            raise FileNotFoundError(f"检测结果文件不存在：{json_path}")

        with open(json_path, "r", encoding="utf-8") as file:
            yolo_data = json.load(file)

        detections = yolo_data.get("detections", [])

        review_results = []

        print(f"YOLO 一共检测到 {len(detections)} 个目标。")
        print("开始调用 DeepSeek VLM 进行复核……")

        for index, detection in enumerate(detections, start=1):
            print(f"\n========== 目标 {index}/{len(detections)} ==========")

            try:
                result = self.review_one(detection)
                result["review_success"] = True
                review_results.append(result)

                print("VLM 复核完成：")
                print(result["vlm_review"])

            except Exception as error:
                print(f"复核失败：{error}")

                review_results.append({
                    "class_name": detection.get("class_name"),
                    "confidence": detection.get("confidence"),
                    "bbox": detection.get("bbox"),
                    "crop_path": detection.get("crop_path"),
                    "vlm_review": None,
                    "review_success": False,
                    "error": str(error)
                })

        output_data = {
            "source": yolo_data.get("source"),
            "total_detections": len(detections),
            "total_reviews": len(review_results),
            "successful_reviews": sum(
                1 for item in review_results
                if item["review_success"]
            ),
            "failed_reviews": sum(
                1 for item in review_results
                if not item["review_success"]
            ),
            "results": review_results
        }

        output_path = os.path.join(
            self.output_dir,
            output_filename
        )

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(
                output_data,
                file,
                ensure_ascii=False,
                indent=4
            )

        print("\n========== 复核汇总 ==========")
        print(f"检测目标数量：{output_data['total_detections']}")
        print(f"复核成功数量：{output_data['successful_reviews']}")
        print(f"复核失败数量：{output_data['failed_reviews']}")
        print(f"复核结果保存位置：{output_path}")

        return output_path
