#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# export OPENAI_API_KEY="sk-zrSzYkr7DuNgsXXidnLWI838LFHbodAdmSukKz9U8o63S476"

"""
GPT-based sentence-level evaluation.
Outputs:
1) sentence-level GPT eval jsonl
2) aggregated eval summary json
"""

import json
import random
import sys
import time
from pathlib import Path
import re
import yaml
from openai import OpenAI
from tqdm import tqdm


# =========================
# Prompt
# =========================
PROMPT_TEMPLATE = """You are a linguist specialized in {language_name}.

For the following sentence, rate each aspect from 1 (very bad) to 5 (excellent).

Sentence:
\"\"\"{sentence}\"\"\"

Aspects:
1. Fluency / grammatical correctness;
2. Nativeness (does it look like natural {language_name});
3. Relevance to the topic (if applicable).

Return ONLY a JSON object with keys:
"fluency", "nativeness", "adequacy", "comment".
"""


# =========================
# Utilities
# =========================
def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_sentences(path: Path) -> list[str]:
    sentences = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            text = obj.get("text", "").strip()
            if text:
                sentences.append(text)
    return sentences


def safe_json_parse(text: str) -> dict:
    """
    Robustly parse JSON from LLM output.
    Handles:
    - raw JSON
    - ```json ... ``` fenced blocks
    - extra text before/after JSON
    """
    if not text:
        return {"error": "empty_output"}

    text = text.strip()

    # ---------- 1. 直接尝试 ----------
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # ---------- 2. 去掉 ```json ``` 代码块 ----------
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass

    # ---------- 3. 提取第一个 {...} ----------
    brace = re.search(r"(\{.*\})", text, re.DOTALL)
    if brace:
        try:
            return json.loads(brace.group(1))
        except json.JSONDecodeError:
            pass

    # ---------- 4. 最终失败 ----------
    return {
        "error": "invalid_json",
        "raw_output": text
    }


# =========================
# Main Eval Logic
# =========================
def run_eval(cfg: dict):
    base_dir = Path(cfg["output"]["base_dir"])

    input_path = base_dir / cfg["output"]["success_sentences_file"]
    eval_path = base_dir / cfg["output"]["gpt_eval_file"]
    summary_path = base_dir / cfg["output"]["gpt_eval_summary_file"]

    if eval_path.exists() or summary_path.exists():
        raise FileExistsError(
            "Eval output already exists, refusing to overwrite."
        )

    sentences = load_sentences(input_path)

    n_samples = cfg["eval"]["sampling"]["n_samples"]
    seed = cfg["eval"]["sampling"].get("random_seed", 42)

    rng = random.Random(seed)
    sampled = rng.sample(sentences, min(n_samples, len(sentences)))

    llm_cfg = cfg["eval"]["llm"]

    client = OpenAI(
        api_key=None,  # read from env
        base_url=llm_cfg["api_base"]
    )

    language_name = cfg["language"]["name"]

    # ===== 统计量 =====
    fluency_scores = []
    nativeness_scores = []
    adequacy_scores = []
    invalid_count = 0

    with eval_path.open("w", encoding="utf-8") as fout:
        for sent in tqdm(sampled, desc="GPT Eval"):
            prompt = PROMPT_TEMPLATE.format(
                language_name=language_name,
                sentence=sent
            )

            resp = client.chat.completions.create(
                model=llm_cfg["model"],
                messages=[{"role": "user", "content": prompt}],
                # temperature=llm_cfg.get("temperature", 0.0),
                # max_tokens=llm_cfg.get("max_tokens", 256),
            )

            content = resp.choices[0].message.content.strip()
            score = safe_json_parse(content)

            # ===== 统计 =====
            if "error" in score:
                invalid_count += 1
            else:
                fluency_scores.append(score.get("fluency"))
                nativeness_scores.append(score.get("nativeness"))
                adequacy_scores.append(score.get("adequacy"))

            fout.write(json.dumps({
                "sentence": sent,
                "score": score,
                "model": llm_cfg["model"]
            }, ensure_ascii=False) + "\n")

            time.sleep(0.3)

    # ===== 汇总统计 =====
    def avg(xs):
        xs = [x for x in xs if isinstance(x, (int, float))]
        return round(sum(xs) / len(xs), 4) if xs else None

    summary = {
        "n_samples": len(sampled),
        "n_valid": len(sampled) - invalid_count,
        "invalid_rate": round(invalid_count / len(sampled), 4),
        "fluency_avg": avg(fluency_scores),
        "nativeness_avg": avg(nativeness_scores),
        "adequacy_avg": avg(adequacy_scores),
        "model": llm_cfg["model"]
    }

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


# =========================
# CLI
# =========================
def main():
    if len(sys.argv) != 2:
        print("Usage: python gpt_sentence_eval.py <experiment.yaml>")
        sys.exit(1)

    cfg = load_yaml(Path(sys.argv[1]))
    run_eval(cfg)
    print("[OK] GPT eval + summary finished.")


if __name__ == "__main__":
    main()
