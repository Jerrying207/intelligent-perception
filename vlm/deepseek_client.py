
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
        支持单张或多张图片传入 DeepSeek。

        image_path:
            单张图片路径，或多张图片路径组成的列表。

        prompt:
            图片分析提示词。
        """

        if isinstance(image_path, (str, os.PathLike)):
            image_paths = [image_path]
        else:
            image_paths = list(image_path)

        if not image_paths:
            raise ValueError("至少需要传入一张图片")

        content = [
            {
                "type": "text",
                "text": prompt
            }
        ]

        for path in image_paths:
            path = os.fspath(path)

            if not os.path.isfile(path):
                raise FileNotFoundError(f"图片不存在：{path}")

            mime_type, _ = mimetypes.guess_type(path)

            if not mime_type or not mime_type.startswith("image/"):
                mime_type = "image/jpeg"

            with open(path, "rb") as f:
                image_data = base64.b64encode(
                    f.read()
                ).decode("utf-8")

            image_url = f"data:{mime_type};base64,{image_data}"

            content.append({
                "type": "image_url",
                "image_url": {
                    "url": image_url
                }
            })

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": content
                }
            ]
        )

        return response.choices[0].message.content


# 创建默认客户端，供函数接口复用
_default_client = None


def deepseek_vlm_infer(image_path, prompt: str) -> str:
    """
    简单调用接口。

    image_path: 单张图片路径或多张图片路径列表
    prompt: 图片分析提示词
    return: DeepSeek 返回的文字
    """

    global _default_client

    if _default_client is None:
        _default_client = DeepSeekClient()

    return _default_client.review_image(image_path, prompt)
