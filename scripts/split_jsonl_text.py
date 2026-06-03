#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
从 experiment YAML 中读取 success_file，
对 success jsonl 的 text 字段进行分句（保留句号），
并根据 YAML 中声明的 success_sentences_file
生成 sentence-level jsonl（同目录）。
"""

import json
import re
import sys
from pathlib import Path

import yaml


# =========================
# 分句正则（保留句末标点）
# =========================
SENTENCE_SPLIT_RE = re.compile(r"(.*?)([\.。!?！？])")


def split_sentences(text: str) -> list[str]:
    """
    按句末标点分句，保留原始标点
    """
    if not text or not text.strip():
        return []

    sentences = []
    last_end = 0

    for m in SENTENCE_SPLIT_RE.finditer(text):
        content, punct = m.groups()
        sent = (content + punct).strip()
        if sent:
            sentences.append(sent)
        last_end = m.end()

    # 处理末尾无标点残句（推荐保留）
    tail = text[last_end:].strip()
    if tail:
        sentences.append(tail)

    return sentences


# =========================
# YAML 解析
# =========================
def load_yaml(yaml_path: Path) -> dict:
    with yaml_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_success_file_from_yaml(cfg: dict) -> Path:
    """
    从 YAML 配置中解析 paragraph-level success jsonl 路径
    """
    try:
        base_dir = cfg["output"]["base_dir"]
        success_file = cfg["output"]["success_file"]
    except KeyError as e:
        raise KeyError(
            "YAML 缺少必要字段 output.base_dir / output.success_file"
        ) from e

    return Path(base_dir) / success_file


def load_sentence_output_file_from_yaml(cfg: dict) -> Path:
    """
    从 YAML 配置中解析 sentence-level success jsonl 路径
    """
    try:
        base_dir = cfg["output"]["base_dir"]
        sentence_file = cfg["output"]["success_sentences_file"]
    except KeyError as e:
        raise KeyError(
            "YAML 缺少必要字段 output.base_dir / output.success_sentences_file"
        ) from e

    return Path(base_dir) / sentence_file


# =========================
# 主处理逻辑
# =========================
def process_jsonl(input_path: Path, output_path: Path) -> None:
    with input_path.open("r", encoding="utf-8") as fin, \
         output_path.open("w", encoding="utf-8") as fout:

        for line_no, line in enumerate(fin, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise RuntimeError(
                    f"JSON 解析失败：{input_path} 第 {line_no} 行"
                ) from e

            text = obj.get("text", "")
            for sent in split_sentences(text):
                fout.write(
                    json.dumps(
                        {"text": sent},
                        ensure_ascii=False
                    ) + "\n"
                )


# =========================
# CLI 入口
# =========================
def main():
    if len(sys.argv) != 2:
        print(
            "用法:\n"
            "  python split_success_jsonl_to_sentences.py "
            "config/experiments/ablation1_random_en.yaml",
            file=sys.stderr
        )
        sys.exit(1)

    yaml_path = Path(sys.argv[1])
    if not yaml_path.exists():
        raise FileNotFoundError(f"YAML 文件不存在: {yaml_path}")

    cfg = load_yaml(yaml_path)

    input_jsonl = load_success_file_from_yaml(cfg)
    if not input_jsonl.exists():
        raise FileNotFoundError(f"success_file 不存在: {input_jsonl}")

    output_jsonl = load_sentence_output_file_from_yaml(cfg)
    if output_jsonl.exists():
        raise FileExistsError(
            f"sentence-level 文件已存在，拒绝覆盖: {output_jsonl}"
        )

    process_jsonl(input_jsonl, output_jsonl)

    print(f"[OK] Sentence-level 文件已生成：{output_jsonl}")


if __name__ == "__main__":
    main()
