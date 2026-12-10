import cv2
from image_processing.cropper import ImageCropper

# 读取测试图片
image = cv2.imread("bus.jpg")

if image is None:
    raise FileNotFoundError("无法读取 bus.jpg")

# 创建裁剪器
cropper = ImageCropper()

# 测试裁剪一个区域
height, width = image.shape[:2]

bbox = [
    width // 4,
    height // 4,
    width * 3 // 4,
    height * 3 // 4
]

crop_path = cropper.crop_and_save(
    image=image,
    bbox=bbox,
    filename="test_crop.jpg"
)

print("裁剪成功！")
print("图片保存位置：", crop_path)