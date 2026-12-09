

from ultralytics import YOLO
import json
import os
import cv2

class YOLODetector:
    def __init__(self, model_path="yolo11n.pt", device=0):
        """
        初始化 YOLO 检测器
        """
        self.model = YOLO(model_path)
        self.device = device

    def detect(self, image_path):
        """
        对指定图片进行目标检测
        """
        results = self.model.predict(
            source=image_path,
            device=self.device,
            save=True,
            verbose=False
        )

        return results

    def detect_video(self, video_path):
        """
        对视频进行目标检测，并保存检测结果
        使用 stream=True 逐帧处理，避免大量占用内存
        """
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

    def detect_and_export(self, image_path):
        """
        对图片进行目标检测，并保存裁剪图片和 JSON 检测结果
        """

        # 1. 执行 YOLO 图片检测
        results = self.model.predict(
            source=image_path,
            device=self.device,
            save=True,
            verbose=False
        )


    def detect_video_and_export(self, video_path):
        """
        对视频进行逐帧目标检测，保存目标裁剪图片和 JSON 数据
        """

        # 1. 创建输出目录
        crop_dir = "data/crops"
        result_dir = "data/results"

        os.makedirs(crop_dir, exist_ok=True)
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

        # 3. 遍历视频中的每一帧
        for result in results:

            frame_count += 1

            image = result.orig_img
            height, width = image.shape[:2]

            detections = []

            # 4. 遍历当前帧中的检测目标
            for index, box in enumerate(result.boxes):

                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                coordinates = box.xyxy[0].tolist()

                class_name = result.names[class_id]

                # 5. 限制检测框坐标在图片范围内
                x1 = max(0, min(width, int(coordinates[0])))
                y1 = max(0, min(height, int(coordinates[1])))
                x2 = max(0, min(width, int(coordinates[2])))
                y2 = max(0, min(height, int(coordinates[3])))

                if x2 <= x1 or y2 <= y1:
                    continue

                # 6. 裁剪目标
                crop = image[y1:y2, x1:x2]

                crop_name = (
                    f"{video_stem}_frame_{frame_count:06d}_obj_{index}.jpg"
                )

                crop_path = os.path.join(crop_dir, crop_name)

                success = cv2.imwrite(crop_path, crop)

                if not success:
                    raise RuntimeError(f"图片保存失败：{crop_path}")

                # 7. 整理目标数据
                detection = {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": confidence,
                    "bbox": [round(value, 2) for value in coordinates],
                    "crop_path": crop_path
                }

                detections.append(detection)
                total_detections += 1

            # 8. 保存当前帧的检测结果
            frame_data = {
                "frame_index": frame_count,
                "image_width": width,
                "image_height": height,
                "detections": detections
            }

            frames.append(frame_data)

            if frame_count % 100 == 0:
                print(f"已处理 {frame_count} 帧")

        # 9. 整理整个视频的检测结果
        video_data = {
            "source": video_path,
            "frame_count": frame_count,
            "total_detections": total_detections,
            "frames": frames
        }

        # 10. 保存 JSON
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


    # 2. 创建输出目录
        crop_dir = "data/crops"
        result_dir = "data/results"

        os.makedirs(crop_dir, exist_ok=True)
        os.makedirs(result_dir, exist_ok=True)

        output_files = []

        # 3. 遍历检测结果
        for result in results:

            image = result.orig_img
            height, width = image.shape[:2]

            image_name = os.path.basename(image_path)
            image_stem = os.path.splitext(image_name)[0]

            detections = []

            # 4. 遍历每一个检测目标
            for index, box in enumerate(result.boxes):

                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                coordinates = box.xyxy[0].tolist()

                class_name = result.names[class_id]

                # 5. 获取目标坐标，并限制在图片范围内
                x1 = max(0, min(width, int(coordinates[0])))
                y1 = max(0, min(height, int(coordinates[1])))
                x2 = max(0, min(width, int(coordinates[2])))
                y2 = max(0, min(height, int(coordinates[3])))

                if x2 <= x1 or y2 <= y1:
                    continue

                # 6. 裁剪目标图片
                crop = image[y1:y2, x1:x2]

                crop_name = f"{image_stem}_{index}.jpg"
                crop_path = os.path.join(crop_dir, crop_name)

                success = cv2.imwrite(crop_path, crop)

                if not success:
                    raise RuntimeError(f"图片保存失败：{crop_path}")

                # 7. 整理单个目标的数据
                detection = {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": confidence,
                    "bbox": [round(value, 2) for value in coordinates],
                    "crop_path": crop_path
                }

                detections.append(detection)

            # 8. 整理整张图片的检测数据
            result_data = {
                "source": image_path,
                "image_width": width,
                "image_height": height,
                "detections": detections
            }

            # 9. 保存 JSON 文件
            json_path = os.path.join(
                result_dir,
                f"{image_stem}_detections.json"
            )

            with open(json_path, "w", encoding="utf-8") as file:
                json.dump(
                    result_data,
                    file,
                    ensure_ascii=False,
                    indent=4
                )

            output_files.append(json_path)

            print(f"检测到 {len(detections)} 个目标")
            print(f"JSON 保存位置：{json_path}")

        return output_files

        frame_count = 0

        for result in results:
            frame_count += 1

        print(f"视频检测完成！共处理 {frame_count} 帧。")

        return frame_count
