
import os
from openai import OpenAI

# 读取环境变量中的 API Key
api_key = os.getenv("DEEPSEEK_API_KEY")

if not api_key:
    raise SystemExit("错误：没有配置 DEEPSEEK_API_KEY")

# 创建客户端
client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com"
)

# 发送文字请求
try:
    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {
                "role": "user",
                "content": "请只回复：DeepSeek API 连接成功。"
            }
        ]
    )

    print("API 请求成功！")
    print("模型回复：")
    print("服务器返回的模型：", response.model)
    print("请求 ID：", response.id)
    print(response.choices[0].message.content)

except Exception as e:
    print("API 请求失败：")
    print(type(e).__name__, e)
