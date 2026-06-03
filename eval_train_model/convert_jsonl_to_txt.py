import json
import argparse
from pathlib import Path


def convert_jsonl_to_txt(prefix: str, field: str = "output"):
    input_path = Path(f"{prefix}.jsonl")
    output_path = Path(f"{prefix}.txt")

    if not input_path.exists():
        raise FileNotFoundError(f"输入文件不存在: {input_path}")

    count = 0
    skipped = 0

    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:

        for idx, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue

            try:
                item = json.loads(line)

                if field not in item:
                    print(f"[Warning] 第 {idx} 行缺少字段 '{field}'，已跳过")
                    skipped += 1
                    continue

                text = item[field]

                if text is None:
                    text = ""
                elif not isinstance(text, str):
                    text = str(text)

                # 删除换行符
                text = text.replace("\\n", "")   # 删除字面量 \n
                text = text.replace("\r\n", "")  # 删除 Windows 换行
                text = text.replace("\n", "")    # 删除真实换行
                text = text.replace("\r", "")    # 删除回车

                fout.write(text + "\n")
                count += 1

            except Exception as e:
                print(f"[Warning] 第 {idx} 行处理失败: {e}")
                skipped += 1

    print(f"Done.")
    print(f"输入文件: {input_path}")
    print(f"输出文件: {output_path}")
    print(f"成功写入 {count} 行，跳过 {skipped} 行")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="将 jsonl 中指定字段提取为 txt")
    parser.add_argument(
        "prefix",
        type=str,
        help='文件前缀路径，例如: "output/qwen8b_sort/checkpoint-1000/output_lo"'
    )
    parser.add_argument(
        "--field",
        type=str,
        default="output",
        help="要提取的字段名，默认是 output"
    )

    args = parser.parse_args()
    convert_jsonl_to_txt(args.prefix, args.field)