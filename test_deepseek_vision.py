
import os
import base64
from openai import OpenAI

# 1. 获取 API Key
api_key = os.getenv("DEEPSEEK_API_KEY")

if not api_key:
    raise SystemExit("错误：没有配置 DEEPSEEK_API_KEY")

# 2. 创建 DeepSeek 客户端
client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com"
)

# 3. 读取本地图片
image_path = "bus.jpg"

with open(image_path, "rb") as f:
    image_data = base64.b64encode(f.read()).decode("utf-8")

# 4. 转换为 Base64 图片数据
image_url = f"data:image/jpeg;base64,{image_data}"

# 5. 发送图片和文字给 DeepSeek
try:
    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "请描述这张图片中的主要物体和场景。"
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_url
                        }
                    }
                ]
            }
        ]
    )

    print("图片理解测试成功！")
    print("DeepSeek 的回答：")
    print(response.choices[0].message.content)

except Exception as e:
    print("图片理解测试失败：")
    print(type(e).__name__, e)
