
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
    results = detector.detect(image_path)

    # 4. 输出检测结果
    for result in results:
        print("\n检测结果：")

        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            coordinates = box.xyxy[0].tolist()

            class_name = result.names[class_id]

            print(f"类别：{class_name}")
            print(f"置信度：{confidence:.2f}")
            print(f"位置：{coordinates}")


def test_video():
    detector = YOLODetector(
        model_path="yolo11n.pt",
        device=0
    )

    video_path = "data/input/videos/share_95382b999401540ac014ec0b2a0b0c9b.mp4"
    detector.detect_video(video_path)


if __name__ == "__main__":
    test_video()
