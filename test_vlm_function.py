from vlm.deepseek_client import deepseek_vlm_infer

result = deepseek_vlm_infer(
    "bus.jpg",
    "请描述图片中的主要目标，并判断是否存在行人和公交车。"
)

print("函数接口测试成功！")
print(result)