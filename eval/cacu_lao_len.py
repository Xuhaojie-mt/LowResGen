import json
import argparse
import statistics
from pathlib import Path


def load_json_file(file_path):
    """
    支持标准 JSON 数组格式：
    [
      {"instruction": "...", "input": "", "output": "..."},
      ...
    ]
    """
    file_path = Path(file_path)

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("输入文件应为 JSON 数组格式，即最外层为 list。")

    return data


def count_lao_length(text, remove_space=True):
    """
    计算 Lao 文本字符长度。
    默认去除所有空白字符，包括空格、换行、制表符等。
    """
    if text is None:
        return 0

    text = str(text).strip()

    if remove_space:
        text = "".join(ch for ch in text if not ch.isspace())

    return len(text)


def main():
    parser = argparse.ArgumentParser(
        description="Calculate mean and standard deviation of Lao target-side character length."
    )
    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="输入 JSON 文件路径"
    )
    parser.add_argument(
        "--field",
        type=str,
        default="output",
        help="需要统计的字段名，默认为 output"
    )
    parser.add_argument(
        "--keep_space",
        action="store_true",
        help="如果指定该参数，则统计字符长度时保留空格"
    )

    args = parser.parse_args()

    data = load_json_file(args.input_file)

    lengths = []
    missing_count = 0

    for item in data:
        if args.field not in item:
            missing_count += 1
            continue

        text = item[args.field]
        length = count_lao_length(
            text,
            remove_space=not args.keep_space
        )
        lengths.append(length)

    if not lengths:
        raise ValueError(f"未找到可统计的字段：{args.field}")

    mean_len = statistics.mean(lengths)

    # 描述整个数据集时，使用总体标准差 pstdev
    std_len = statistics.pstdev(lengths)

    print("===== Lao Target Length Statistics =====")
    print(f"Input file: {args.input_file}")
    print(f"Field: {args.field}")
    print(f"Number of valid samples: {len(lengths)}")
    print(f"Number of missing samples: {missing_count}")
    print(f"Mean length: {mean_len:.4f}")
    print(f"Std length: {std_len:.4f}")
    print(f"Min length: {min(lengths)}")
    print(f"Max length: {max(lengths)}")


if __name__ == "__main__":
    main()