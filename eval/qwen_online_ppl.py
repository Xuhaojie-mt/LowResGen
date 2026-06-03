import os
import json
from openai import OpenAI

# 初始化客户端
client = OpenAI(
    # 若没有配置环境变量，请用百炼API Key将下行替换为：api_key="sk-xxx"
    api_key="sk-1b16c81a8bbd40db9b39292fc7871b5b",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# 调用模型
completion = client.chat.completions.create(
    model="qwen-max",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "你是谁？"},
    ],
    # 开启 logprobs 以获取对数概率
    logprobs=True,
    # 指定返回最大概率的候选 Token 个数（取值范围 0-5，这里设为 1 即可看到当前 token 的概率）
    top_logprobs=1
)

# 将完整的响应转换为字典
response_dict = json.loads(completion.model_dump_json())

# 打印完整的 JSON 响应（格式化输出便于阅读）
print("=== 完整 API 响应 ===")
print(json.dumps(response_dict, indent=2, ensure_ascii=False))

# 提取并单独打印 logprobs 信息
print("\n=== Token 概率信息 (Logprobs) ===")
if "logprobs" in response_dict["choices"][0] and response_dict["choices"][0]["logprobs"] is not None:
    content_logprobs = response_dict["choices"][0]["logprobs"]["content"]
    for item in content_logprobs:
        token = item.get("token", "")
        logprob = item.get("logprob", 0.0)
        print(f"Token: {token!r:15} | Logprob: {logprob}")
else:
    print("未返回 logprobs 信息。")