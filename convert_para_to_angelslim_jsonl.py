import json
from pathlib import Path


PROMPT_TEMPLATE = "Please translate this English sentence into Lao. \n English:\n {en_text} \n Lao:\n"


def build_eval_dataset(en_txt_path: str, lao_txt_path: str, output_jsonl_path: str) -> None:
    en_path = Path(en_txt_path)
    lao_path = Path(lao_txt_path)
    out_path = Path(output_jsonl_path)

    if not en_path.exists():
        raise FileNotFoundError(f"英文文件不存在: {en_path}")
    if not lao_path.exists():
        raise FileNotFoundError(f"老挝语文件不存在: {lao_path}")

    with en_path.open("r", encoding="utf-8") as f:
        en_lines = [line.rstrip("\n\r") for line in f]

    with lao_path.open("r", encoding="utf-8") as f:
        lao_lines = [line.rstrip("\n\r") for line in f]

    if len(en_lines) != len(lao_lines):
        raise ValueError(
            f"行数不一致: en 文件 {len(en_lines)} 行, lao 文件 {len(lao_lines)} 行"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0

    with out_path.open("w", encoding="utf-8") as fout:
        for idx, (en_text, lao_text) in enumerate(zip(en_lines, lao_lines)):
            en_text = en_text.strip()
            lao_text = lao_text.strip()

            if not en_text or not lao_text:
                skipped += 1
                continue

            sample = {
                "id": str(written),
                "conversations": [
                    {
                        "role": "user",
                        "content": PROMPT_TEMPLATE.format(en_text=en_text)
                    },
                    {
                        "role": "assistant",
                        "content": lao_text
                    }
                ]
            }

            fout.write(json.dumps(sample, ensure_ascii=False) + "\n")
            written += 1

    print("处理完成")
    print(f"英文总行数: {len(en_lines)}")
    print(f"老挝语总行数: {len(lao_lines)}")
    print(f"成功写出: {written}")
    print(f"跳过空行: {skipped}")
    print(f"输出文件: {out_path}")


def main():
    en_txt_path = "/home/xuhaojie/jupyterlab/Dataset_1201/flores-200/flores200_dataset/dev/eng_Latn.dev"
    lao_txt_path = "/home/xuhaojie/jupyterlab/Dataset_1201/flores-200/flores200_dataset/dev/lao_Laoo.dev"
    output_jsonl_path = "/home/xuhaojie/jupyterlab/AngelSlim/dataset/en2lo_mt/eval_dataset.jsonl"

    build_eval_dataset(en_txt_path, lao_txt_path, output_jsonl_path)


if __name__ == "__main__":
    main()