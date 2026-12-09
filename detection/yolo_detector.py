

from ultralytics import YOLO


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

        frame_count = 0

        for result in results:
            frame_count += 1

        print(f"视频检测完成！共处理 {frame_count} 帧。")

        return frame_count
