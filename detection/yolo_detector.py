
from ultralytics import YOLO
import json
import os

from image_processing.cropper import ImageCropper


class YOLODetector:
    """YOLO 目标检测器"""

    def __init__(self, model_path="yolo11n.pt", device=0, output_dir=None):
        self.model = YOLO(model_path)
        self.device = device
        self.output_dir = output_dir

        # 初始化目标裁剪器
        if output_dir:
            crop_dir = os.path.join(output_dir, "crops")
        else:
            crop_dir = "data/crops"

        self.cropper = ImageCropper(output_dir=crop_dir)

    def detect(self, image_path):
        """执行普通图片检测"""
        results = self.model.predict(
            source=image_path,
            device=self.device,
            save=True,
            verbose=False
        )
        return results

    def detect_video(self, video_path):
        """执行普通视频检测"""
        results = self.model.predict(
            source=video_path,
            device=self.device,
            stream=True,
            save=True,
            project="runs/detect",
            name="video",
            exist_ok=True,
            verbose=False
        )

        frame_count = 0

        for result in results:
            frame_count += 1

        print(f"视频检测完成，共处理 {frame_count} 帧。")

    def detect_and_export(self, image_path):
        """
        对图片进行目标检测，
        保存目标裁剪图片和 JSON 检测结果。
        """

        # 1. 执行 YOLO 图片检测
        results = self.model.predict(
            source=image_path,
            device=self.device,
            save=True,
            verbose=False
        )

        image_name = os.path.basename(image_path)
        image_stem = os.path.splitext(image_name)[0]

        # 2. 创建结果目录
        result_dir = self.output_dir or "data/results"
        os.makedirs(result_dir, exist_ok=True)

        image = results[0].orig_img
        height, width = image.shape[:2]

        detections = []

        # 3. 遍历检测到的目标
        for index, box in enumerate(results[0].boxes):

            class_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            coordinates = box.xyxy[0].tolist()
            class_name = results[0].names[class_id]

            # 4. 裁剪目标
            crop_name = f"{image_stem}_obj_{index}.jpg"

            crop_path = self.cropper.crop_and_save(
                image=image,
                bbox=coordinates,
                filename=crop_name
            )

            # 5. 保存目标信息
            detection = {
                "class_id": class_id,
                "class_name": class_name,
                "confidence": confidence,
                "bbox": [round(value, 2) for value in coordinates],
                "crop_path": crop_path
            }

            detections.append(detection)

        # 6. 整理图片检测结果
        image_data = {
            "source": image_path,
            "image_width": width,
            "image_height": height,
            "total_detections": len(detections),
            "detections": detections
        }

        # 7. 保存 JSON
        json_path = os.path.join(
            result_dir,
            f"{image_stem}_detections.json"
        )

        with open(json_path, "w", encoding="utf-8") as file:
            json.dump(
                image_data,
                file,
                ensure_ascii=False,
                indent=4
            )

        print(f"图片检测完成，共检测到 {len(detections)} 个目标。")
        print(f"JSON 保存位置：{json_path}")

        return json_path

    def detect_video_and_export(self, video_path):
        """
        对视频进行逐帧目标检测，
        保存目标裁剪图片和 JSON 数据。
        """

        # 1. 创建结果目录
        result_dir = self.output_dir or "data/results"
        os.makedirs(result_dir, exist_ok=True)

        video_name = os.path.basename(video_path)
        video_stem = os.path.splitext(video_name)[0]

        # 2. 逐帧执行 YOLO 检测
        results = self.model.predict(
            source=video_path,
            device=self.device,
            stream=True,
            save=True,
            project="runs/detect",
            name="video",
            exist_ok=True,
            verbose=False
        )

        frames = []
        frame_count = 0
        total_detections = 0

        # 3. 遍历视频帧
        for result in results:

            frame_count += 1

            image = result.orig_img
            height, width = image.shape[:2]

            detections = []

            # 4. 遍历当前帧的检测目标
            for index, box in enumerate(result.boxes):

                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                coordinates = box.xyxy[0].tolist()

                class_name = result.names[class_id]

                # 5. 使用 ImageCropper 裁剪目标
                crop_name = (
                    f"{video_stem}_frame_{frame_count:06d}_obj_{index}.jpg"
                )

                crop_path = self.cropper.crop_and_save(
                    image=image,
                    bbox=coordinates,
                    filename=crop_name
                )

                # 6. 保存目标信息
                detection = {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": confidence,
                    "bbox": [round(value, 2) for value in coordinates],
                    "crop_path": crop_path
                }

                detections.append(detection)
                total_detections += 1

            # 7. 保存当前帧信息
            frame_data = {
                "frame_index": frame_count,
                "image_width": width,
                "image_height": height,
                "detections": detections
            }

            frames.append(frame_data)

            if frame_count % 100 == 0:
                print(f"已处理 {frame_count} 帧")

        # 8. 整理整个视频的检测结果
        video_data = {
            "source": video_path,
            "frame_count": frame_count,
            "total_detections": total_detections,
            "frames": frames
        }

        # 9. 保存 JSON
        json_path = os.path.join(
            result_dir,
            f"{video_stem}_detections.json"
        )

        with open(json_path, "w", encoding="utf-8") as file:
            json.dump(
                video_data,
                file,
                ensure_ascii=False,
                indent=4
            )

        print(f"视频检测完成！共处理 {frame_count} 帧。")
        print(f"共检测到 {total_detections} 个目标。")
        print(f"JSON 保存位置：{json_path}")

        return json_path
