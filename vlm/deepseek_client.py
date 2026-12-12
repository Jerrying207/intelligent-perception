

import os
import base64
import mimetypes
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

class DeepSeekClient:
    """DeepSeek 多模态模型客户端"""

    def __init__(self):
        api_key = os.getenv("DEEPSEEK_API_KEY")

        if not api_key:
            raise RuntimeError("未配置 DEEPSEEK_API_KEY")

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com"
        )

        self.model = "deepseek-flash"

    def review_image(self, image_path, prompt):
        """
        发送本地图片和文字提示词给 DeepSeek，
        返回模型的文字回答。
        """

        if not os.path.isfile(image_path):
            raise FileNotFoundError(f"图片不存在：{image_path}")

        # 根据图片扩展名识别图片格式
        mime_type, _ = mimetypes.guess_type(image_path)

        if not mime_type or not mime_type.startswith("image/"):
            mime_type = "image/jpeg"

        # 读取图片并转换为 Base64
        with open(image_path, "rb") as f:
            image_data = base64.b64encode(
                f.read()
            ).decode("utf-8")

        image_url = f"data:{mime_type};base64,{image_data}"

        # 调用 DeepSeek 多模态模型
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt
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

        return response.choices[0].message.content


# 创建默认客户端，供函数接口复用
_default_client = None


def deepseek_vlm_infer(image_path: str, prompt: str) -> str:
    """
    简单调用接口。

    image_path: 本地图片路径
    prompt: 图片分析提示词
    return: DeepSeek 返回的文字
    """

    global _default_client

    if _default_client is None:
        _default_client = DeepSeekClient()

    return _default_client.review_image(image_path, prompt)
