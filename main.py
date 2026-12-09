
from detection.yolo_detector import YOLODetector


def main():
    # 1. 创建 YOLO 检测器
    detector = YOLODetector(
        model_path="yolo11n.pt",
        device=0
    )

    # 2. 指定待检测图片
    image_path = "bus.jpg"

    # 3. 执行目标检测
    detector.detect_and_export(image_path)


def test_video():
    detector = YOLODetector(
        model_path="yolo11n.pt",
        device=0
    )

    video_path = "data/input/videos/share_95382b999401540ac014ec0b2a0b0c9b.mp4"
    detector.detect_video_and_export(video_path)


if __name__ == "__main__":
    test_video()