from vlm.deepseek_client import DeepSeekClient

client = DeepSeekClient()

result = client.review_image(
    image_path="bus.jpg",
    prompt="请描述图片中的主要目标，并判断是否存在行人和公交车。"
)

print("DeepSeek 复核结果：")
print(result)