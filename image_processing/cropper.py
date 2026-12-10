
import os
import cv2


class ImageCropper:
    """目标图片裁剪器"""

    def __init__(self, output_dir="data/crops"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def crop_and_save(self, image, bbox, filename):
        """
        根据目标框裁剪图片并保存。

        image: 原始图片（OpenCV格式）
        bbox: [x1, y1, x2, y2]
        filename: 保存的文件名
        """

        height, width = image.shape[:2]

        x1, y1, x2, y2 = map(int, bbox)

        # 限制坐标在图片范围内
        x1 = max(0, min(width, x1))
        y1 = max(0, min(height, y1))
        x2 = max(0, min(width, x2))
        y2 = max(0, min(height, y2))

        if x2 <= x1 or y2 <= y1:
            raise ValueError("无效的目标框坐标")

        # 裁剪目标
        crop = image[y1:y2, x1:x2]

        crop_path = os.path.join(self.output_dir, filename)

        if not cv2.imwrite(crop_path, crop):
            raise RuntimeError(f"图片保存失败：{crop_path}")

        return crop_path
