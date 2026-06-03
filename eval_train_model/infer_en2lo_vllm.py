import json
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI
from tqdm import tqdm


# =========================
# 固定配置：你直接在这里改
# =========================
BASE_URL = "http://localhost:8010/v1"
API_KEY = "EMPTY"

INPUT_FILE = "/home/xuhaojie/jupyterlab/Dataset_1201/flores-200/flores200_dataset/devtest/eng_Latn.devtest"

MAX_TOKENS = 1024
TEMPERATURE = 1.0
TOP_P = 0.95
TOP_K = 20
REQUEST_RETRIES = 3

NUM_WORKERS = 16
TIMEOUT = 120.0

INSTRUCTION = "Please translate this English sentence into Lao."
SYSTEM_PROMPT = (
    "You are a professional translation system. "
    "Translate the given English sentence into Lao. "
    "Return only the Lao translation."
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-name",
        type=str,
        required=True,
        help="模型名称，例如 my_qwen3_lora",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        required=True,
        help="输出前缀，例如 output/qwen14b/en2lo/output_lo",
    )
    return parser.parse_args()


def build_client():
    return OpenAI(
        api_key=API_KEY,
        base_url=BASE_URL,
        timeout=TIMEOUT,
        max_retries=0,
    )


def build_messages(src_text: str):
    user_prompt = (
        '{\n'
        f'  "instruction": "{INSTRUCTION}",\n'
        f'  "input": {json.dumps(src_text, ensure_ascii=False)},\n'
        '  "output": ""\n'
        '}'
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def translate_one(args_tuple) -> str:
    src_text, model_name = args_tuple
    client = build_client()
    last_error = None

    for _ in range(REQUEST_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=build_messages(src_text),
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                extra_body={
                    "top_k": TOP_K,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            content = response.choices[0].message.content
            return "" if content is None else content
        except Exception as e:
            last_error = e

    print(f"[ERROR] request failed: {last_error}")
    return ""


def read_lines(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def save_outputs(outputs, output_prefix: str):
    output_prefix = Path(output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    txt_path = output_prefix.with_suffix(".txt")
    jsonl_path = output_prefix.with_suffix(".jsonl")

    with open(txt_path, "w", encoding="utf-8") as f_txt:
        for output in outputs:
            f_txt.write(output)
            f_txt.write("\n")

    with open(jsonl_path, "w", encoding="utf-8") as f_jsonl:
        for output in outputs:
            f_jsonl.write(json.dumps({"output": output}, ensure_ascii=False) + "\n")

    print(f"TXT saved to:   {txt_path}")
    print(f"JSONL saved to: {jsonl_path}")


def main():
    args = parse_args()

    src_lines = read_lines(INPUT_FILE)
    print(f"Loaded {len(src_lines)} lines from {INPUT_FILE}")

    task_args = [(src_text, args.model_name) for src_text in src_lines]

    # map 会严格按输入顺序返回结果，保证输出顺序与输入文件一致
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        outputs = list(
            tqdm(
                executor.map(translate_one, task_args),
                total=len(task_args),
                desc="Translating"
            )
        )

    save_outputs(outputs, args.output_prefix)
    print("Done.")


if __name__ == "__main__":
    main()