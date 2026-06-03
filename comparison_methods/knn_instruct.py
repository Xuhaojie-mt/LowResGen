#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KNN-Instruct — k-最近邻合成数据生成（支持 Ctrl+C 中断/重启）
论文: https://arxiv.org/abs/2402.05369

固定嵌入模型 : LaBSE  → /home/xuhaojie/jupyterlab/models/LaBSE
生成模型      : 通过 vLLM OpenAI 兼容 API 调用（需提前在外部启动服务）

服务启动示例:
  vllm serve /home/xuhaojie/jupyterlab/models/Qwen3-14B \
      --port 8010 --max-model-len 8192 --gpu-memory-utilization 0.6

脚本运行示例:
  python knn_instruct.py --language Azerbaijani
  python knn_instruct.py --language Chinese --flores_path ./data/zh.txt
"""

import os
import re
import json
import signal
import argparse
import numpy as np
import threading
import queue as queue_module
from tqdm import tqdm
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from sklearn.metrics import pairwise_distances

try:
    from openai import OpenAI
except ImportError:
    raise ImportError("请先安装: pip install openai")

try:
    from datasets import load_dataset
except ImportError:
    print("Warning: 'datasets' 未安装，无法从 HuggingFace 下载数据。")
    load_dataset = None


# ══════════════════════════════════════════════════════════════════════════════
# 固定路径与默认值
# ══════════════════════════════════════════════════════════════════════════════
_LABSE_PATH      = "/home/xuhaojie/jupyterlab/models/LaBSE"
_DEFAULT_LLM     = "/home/xuhaojie/jupyterlab/models/Qwen3-14B"
_DEFAULT_API_URL = "http://127.0.0.1:8010/v1"
_DEFAULT_API_KEY = "EMPTY"

# 默认 system prompt（可通过 --system_prompt 覆盖）
_DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful and precise multilingual assistant. "
    "Follow the user's instructions exactly. "
    "Return only the requested content, nothing else."
)


# ══════════════════════════════════════════════════════════════════════════════
# 工具函数
# ══════════════════════════════════════════════════════════════════════════════
STOP_WORDS: List[str] = [
    "\n\n", "###", "Human:", "Assistant:",
    "<|endoftext|>", "<|im_end|>", "<|im_start|>",
    "</s>", "[INST]", "[/INST]",
]


def _stop_at_stop_token(text: str, stop_tokens: List[str]) -> str:
    for tok in stop_tokens:
        idx = text.find(tok)
        if idx != -1:
            text = text[:idx]
    return text


def _strip_think_tags(text: str) -> str:
    """
    兜底移除 <think>...</think> 块。
    即使 enable_thinking=False 已在 extra_body 中声明，
    某些旧版 vLLM 可能未生效，此函数作为第二道保障。
    """
    # 移除完整的 <think>...</think>（含多行）
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    # 如果只有开标签（输出被截断），截掉它及之后的内容
    idx = text.find('<think>')
    if idx != -1:
        text = text[:idx]
    return text.strip()


MAPPING_LANG_TO_KEY: Dict[str, str] = {
    "Khmer":                 "khm_Khmr",
    "Thai":                  "tha_Thai",
    "Vietnamese":            "vie_Latn",
    "Indonesian":            "ind_Latn",
    "Malay":                 "zsm_Latn",
    "Burmese":               "mya_Mymr",
    "Lao":                   "lao_Laoo",
    "Tagalog":               "tgl_Latn",
    "Chinese":               "zho_Hans",
    "Chinese (Simplified)":  "zho_Hans",
    "Chinese (Traditional)": "zho_Hant",
    "Japanese":              "jpn_Jpan",
    "Korean":                "kor_Hang",
    "Hindi":                 "hin_Deva",
    "Bengali":               "ben_Beng",
    "Urdu":                  "urd_Arab",
    "Tamil":                 "tam_Taml",
    "Telugu":                "tel_Telu",
    "Kannada":               "kan_Knda",
    "Malayalam":             "mal_Mlym",
    "Sinhala":               "sin_Sinh",
    "Nepali":                "npi_Deva",
    "Gujarati":              "guj_Gujr",
    "Marathi":               "mar_Deva",
    "Punjabi":               "pan_Guru",
    "Arabic":                "arb_Arab",
    "Persian":               "pes_Arab",
    "Hebrew":                "heb_Hebr",
    "Turkish":               "tur_Latn",
    "Azerbaijani":           "azj_Latn",
    "Kazakh":                "kaz_Cyrl",
    "Uzbek":                 "uzn_Latn",
    "Mongolian":             "khk_Cyrl",
    "English":               "eng_Latn",
    "French":                "fra_Latn",
    "German":                "deu_Latn",
    "Spanish":               "spa_Latn",
    "Italian":               "ita_Latn",
    "Portuguese":            "por_Latn",
    "Dutch":                 "nld_Latn",
    "Swedish":               "swe_Latn",
    "Norwegian":             "nob_Latn",
    "Danish":                "dan_Latn",
    "Finnish":               "fin_Latn",
    "Catalan":               "cat_Latn",
    "Russian":               "rus_Cyrl",
    "Ukrainian":             "ukr_Cyrl",
    "Polish":                "pol_Latn",
    "Hungarian":             "hun_Latn",
    "Czech":                 "ces_Latn",
    "Slovak":                "slk_Latn",
    "Romanian":              "ron_Latn",
    "Bulgarian":             "bul_Cyrl",
    "Serbian":               "srp_Cyrl",
    "Croatian":              "hrv_Latn",
    "Greek":                 "ell_Grek",
    "Swahili":               "swh_Latn",
    "Amharic":               "amh_Ethi",
    "Hausa":                 "hau_Latn",
    "Yoruba":                "yor_Latn",
    "Igbo":                  "ibo_Latn",
    "Zulu":                  "zul_Latn",
    "Somali":                "som_Latn",
}


# ══════════════════════════════════════════════════════════════════════════════
# 配置
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class KNNInstructConfig:
    # 语言 & 数据
    language:                     str           = "Azerbaijani"
    flores_path:                  Optional[str] = None

    # vLLM API 配置
    model_name_or_path:           str           = _DEFAULT_LLM
    api_base_url:                 str           = _DEFAULT_API_URL
    api_key:                      str           = _DEFAULT_API_KEY
    system_prompt:                str           = _DEFAULT_SYSTEM_PROMPT

    # 生成参数 —— 与参考调用方式对齐
    max_new_tokens:               int           = 512
    temperature:                  float         = 0.4     # 与参考一致
    top_p:                        float         = 0.8     # 与参考一致
    top_k:                        int           = 20      # 与参考一致，通过 extra_body 传递
    presence_penalty:             float         = 1.0     # 与参考一致
    do_sample:                    bool          = True

    # 总生成条数硬上限（不含种子数据）
    max_total_instructions:       Optional[int] = None

    # KNN
    number_of_icl_demonstrations: int           = 5
    number_of_rounds:             int           = 5

    # LaBSE 编码批大小
    embedding_batch_size:         int           = 64

    # 并发线程数
    num_threads:                  int           = 16
    queue_depth:                  int           = 32

    max_samples:                  Optional[int] = None

    # 输出
    output_dir:                   str           = "./knn_instruct_output"
    output_filename:              Optional[str] = None

    verbose:                      bool          = False

    def __post_init__(self):
        if self.output_filename is None:
            self.output_filename = f"{self.language}.jsonl"


# ══════════════════════════════════════════════════════════════════════════════
# LLM 客户端 — 严格对齐参考调用方式
# ══════════════════════════════════════════════════════════════════════════════
class LLMClient:
    """
    vLLM OpenAI 兼容 API 客户端，调用方式与参考代码完全一致：

        client.chat.completions.create(
            model=...,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt},
            ],
            max_tokens=...,
            temperature=0.4,
            top_p=0.8,
            presence_penalty=1.0,
            extra_body={
                "top_k": 20,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )

    enable_thinking 固定为 False（关闭思维链），_strip_think_tags() 作为兜底。
    openai.OpenAI 实例线程安全，多线程 worker 共享同一实例并发请求。
    """

    def __init__(
        self,
        model_name_or_path: str,
        api_base_url:       str,
        api_key:            str,
        system_prompt:      str  = _DEFAULT_SYSTEM_PROMPT,
        top_k:              int  = 20,
        presence_penalty:   float = 1.0,
    ):
        self.model            = model_name_or_path
        self.system_prompt    = system_prompt
        self.top_k            = top_k
        self.presence_penalty = presence_penalty
        self._client          = OpenAI(base_url=api_base_url, api_key=api_key)

        print(f"  [LLMClient] API 地址        : {api_base_url}")
        print(f"  [LLMClient] 模型            : {model_name_or_path}")
        print(f"  [LLMClient] enable_thinking : False  (固定关闭)")
        print(f"  [LLMClient] top_k           : {top_k}")
        print(f"  [LLMClient] presence_penalty: {presence_penalty}")
        self._check_connection()

    def _check_connection(self):
        try:
            ids = [m.id for m in self._client.models.list().data]
            print(f"  [LLMClient] 连接成功 ✓  服务端模型: {ids}")
        except Exception as e:
            print(f"  [LLMClient] ⚠ 连接检查失败: {e}")
            print("              请确认 vLLM 服务已正常启动并监听对应端口")

    def generate(
        self,
        prompt:         str,
        max_new_tokens: int   = 512,
        temperature:    float = 0.4,
        top_p:          float = 0.8,
        do_sample:      bool  = True,
        **kwargs,                       # 吸收多余字段，不报错
    ) -> str:
        """
        发送请求并返回干净的正文字符串。
        出错时静默返回空字符串，由 worker 过滤。
        """
        try:
            response = self._client.chat.completions.create(
                model    = self.model,
                messages = [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user",   "content": prompt},
                ],
                max_tokens       = max_new_tokens,
                temperature      = temperature if do_sample else 0.0,
                top_p            = top_p       if do_sample else 1.0,
                presence_penalty = self.presence_penalty,
                extra_body       = {
                    "top_k": self.top_k,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            raw = response.choices[0].message.content or ""
            # 兜底：剥离残留 <think>...</think>（旧版 vLLM 可能未完全支持）
            return _strip_think_tags(raw)
        except Exception:
            return ""


# ══════════════════════════════════════════════════════════════════════════════
# 数据加载
# ══════════════════════════════════════════════════════════════════════════════
class DataLoader:
    @staticmethod
    def load_flores_data(flores_path: str, language: str) -> List[str]:
        sentences: List[str] = []
        try:
            if os.path.exists(flores_path):
                print(f"Loading from local: {flores_path}")
                with open(flores_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                if not lines:
                    return []
                sample   = [ln.strip() for ln in lines[:5] if ln.strip()]
                is_jsonl = all(
                    ln.startswith('{') and ln.endswith('}') for ln in sample
                )
                if is_jsonl:
                    for line in lines:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            d = json.loads(line)
                            t = d.get('text') or d.get('sentence') or d.get('content')
                            if t:
                                sentences.append(t)
                        except json.JSONDecodeError:
                            continue
                else:
                    sentences = [ln.strip() for ln in lines if ln.strip()]
            else:
                if load_dataset is None:
                    raise ImportError("需要安装 datasets 库: pip install datasets")
                lang_key = MAPPING_LANG_TO_KEY.get(language)
                if not lang_key:
                    raise ValueError(
                        f"Language '{language}' not found in MAPPING_LANG_TO_KEY"
                    )
                ds        = load_dataset("facebook/flores", lang_key, split="dev")
                sentences = [ex["sentence"] for ex in ds]
        except Exception as e:
            print(f"✗ Data loading error: {e}")
            import traceback
            traceback.print_exc()
        print(f"✓ {len(sentences)} sentences loaded")
        return sentences


# ══════════════════════════════════════════════════════════════════════════════
# 提示词生成
# ══════════════════════════════════════════════════════════════════════════════
class PromptGenerator:
    @staticmethod
    def get_knn_prompt(language: str, examples: List[str]) -> str:
        header = (
            f"You are an helpful and precise polyglot assistant which is highly "
            f"proficient in multiple languages including {language}."
        )
        body = (
            "\n\nHere are a few passages you wrote.\n<Examples>\n"
            + "\n##\n".join(f"{i+1}. {ex}" for i, ex in enumerate(examples[::-1]))
            + "\n</Examples>\n"
        )
        footer = (
            f"Position yourself as {language} news reporter, and craft a new, "
            f"high-quality passage.\n"
            "Keep the following in mind:\n"
            "1. Relevance: Incorporate your previous analysis and make full use of this "
            f"informative prior to ensure that the new passage is accurate and adheres "
            f"to the {language} language rules.\n"
            "2. Originality: The new passage should be distinguished to existing ones "
            "instead of naive imitation or transfer, so try your best in CREATIVITY.\n"
            "3. Standalone: The new passage should be self-contained and not depend on "
            "prior passages.\n"
            "4. Format: You should simply return the new passage without line breaks, "
            "nothing else.\n\n"
            "Now, provide the new high-quality passage."
        )
        return header + body + footer


# ══════════════════════════════════════════════════════════════════════════════
# LaBSE 嵌入
# ══════════════════════════════════════════════════════════════════════════════
class EmbeddingHelper:
    def __init__(self, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer
        print(f"Loading LaBSE from {_LABSE_PATH} ...")
        self.model      = SentenceTransformer(_LABSE_PATH)
        self.batch_size = batch_size
        dummy = self.model.encode(
            ["probe"], convert_to_numpy=True, normalize_embeddings=True
        )
        self.embedding_dim: int = int(dummy.shape[1])
        print(f"✓ LaBSE loaded | dim={self.embedding_dim}")

    def encode(self, texts: List[str], show_progress_bar: bool = True) -> np.ndarray:
        return self.model.encode(
            texts,
            batch_size           = self.batch_size,
            show_progress_bar    = show_progress_bar,
            convert_to_numpy     = True,
            normalize_embeddings = True,
        ).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# KNN-Instruct 生成器
# ══════════════════════════════════════════════════════════════════════════════
class KNNInstructGenerator:

    def __init__(self, config: KNNInstructConfig):
        self.config      = config
        self.language    = config.language
        self._stop_event = threading.Event()
        self._file_lock  = threading.Lock()

        print(f"\n[1/3] Initializing LaBSE embedding model...")
        self.embedder = EmbeddingHelper(batch_size=config.embedding_batch_size)
        self.emb_dim  = self.embedder.embedding_dim

        print(f"\n[2/3] Loading seed data ({self.language})...")
        self.seed_sentences = self._load_seed_data()
        if not self.seed_sentences:
            raise ValueError(f"No seed data loaded for '{self.language}'")
        print(f"✓ {len(self.seed_sentences)} seed sentences")

        print(f"\n[3/3] Initializing LLM client (vLLM OpenAI API)...")
        self.llm_client = LLMClient(
            model_name_or_path = config.model_name_or_path,
            api_base_url       = config.api_base_url,
            api_key            = config.api_key,
            system_prompt      = config.system_prompt,
            top_k              = config.top_k,
            presence_penalty   = config.presence_penalty,
        )
        print(f"✓ LLM client ready")

        os.makedirs(config.output_dir, exist_ok=True)

    # ── 信号处理 ─────────────────────────────────────────────────────────────
    def _handle_interrupt(self, signum, frame):
        if not self._stop_event.is_set():
            print("\n\n⚠  Ctrl+C — 等待当前任务结束并保存进度...")
            print("   再次按 Ctrl+C 可强制退出（当前批次数据可能丢失）\n")
            self._stop_event.set()
        else:
            print("\n!! 强制退出")
            os._exit(1)

    # ── 数据加载 ─────────────────────────────────────────────────────────────
    def _load_seed_data(self) -> List[str]:
        if self.config.flores_path:
            sents = DataLoader.load_flores_data(
                self.config.flores_path, self.language
            )
        else:
            if load_dataset is None:
                raise ImportError("需要安装 datasets 库: pip install datasets")
            lang_key = MAPPING_LANG_TO_KEY.get(self.language)
            if not lang_key:
                raise ValueError(
                    f"Language '{self.language}' not found in MAPPING_LANG_TO_KEY"
                )
            ds    = load_dataset("facebook/flores", lang_key, split="dev")
            sents = [ex["sentence"] for ex in ds]
        if self.config.max_samples and self.config.max_samples > 0:
            sents = sents[: self.config.max_samples]
        return sents

    # ── 文件路径 ──────────────────────────────────────────────────────────────
    def _emb_file(self, r: int) -> str:
        return os.path.join(self.config.output_dir, f"{self.language}_{r}.bin")

    def _round_file(self, r: int) -> str:
        return os.path.join(self.config.output_dir, f"{self.language}_{r}.jsonl")

    def _tmp_file(self, r: int) -> str:
        return os.path.join(self.config.output_dir, f"{self.language}_{r}.tmp.jsonl")

    # ── 轮次 I/O ──────────────────────────────────────────────────────────────
    def _load_round_instructions(self, r: int) -> List[str]:
        path, texts = self._round_file(r), []
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        texts.append(json.loads(line)["text"])
                    except Exception:
                        pass
        return texts

    def _load_tmp(self, r: int) -> Dict[int, str]:
        completed: Dict[int, str] = {}
        tmp = self._tmp_file(r)
        if not os.path.exists(tmp):
            return completed
        with open(tmp, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    e = json.loads(line)
                    completed[e["idx"]] = e["text"]
                except Exception:
                    pass
        return completed

    def _get_or_compute_embeddings(self, r: int, instructions: List[str]) -> np.ndarray:
        path = self._emb_file(r)
        if os.path.exists(path):
            Y = np.fromfile(path, dtype=np.float32).reshape(-1, self.emb_dim)
            if Y.shape[0] == len(instructions):
                return Y
            print(
                f"⚠ 嵌入行数不匹配 round {r} "
                f"(文件={Y.shape[0]}, 预期={len(instructions)})，重新计算..."
            )
        print(f"  Computing embeddings for round {r} ({len(instructions)} items)...")
        Y = self.embedder.encode(instructions, show_progress_bar=True)
        Y.tofile(path)
        return Y

    # ── Worker ────────────────────────────────────────────────────────────────
    def _worker(
        self,
        task_queue: queue_module.Queue,
        gen_kwargs: dict,
        write_fn,
        pbar_lock:  threading.Lock,
        pbar:       tqdm,
    ):
        while True:
            try:
                item = task_queue.get(timeout=0.5)
            except queue_module.Empty:
                if self._stop_event.is_set():
                    break
                continue

            if item is None:
                task_queue.task_done()
                break

            if self._stop_event.is_set():
                task_queue.task_done()
                continue

            orig_idx, prompt = item
            text = ""
            try:
                raw = self.llm_client.generate(prompt, **gen_kwargs)
                raw = raw.strip()
                raw = _stop_at_stop_token(
                    raw,
                    [f"{self.config.number_of_icl_demonstrations + 2}. "] + STOP_WORDS,
                )
                lines = [ln.strip() for ln in raw.split("\n") if ln.strip()]
                text  = lines[0] if lines else ""
            except Exception:
                text = ""

            if text:
                write_fn(orig_idx, text)

            task_queue.task_done()
            with pbar_lock:
                pbar.update(1)

    # ── 轮次最终化 ────────────────────────────────────────────────────────────
    def _finalize_round(self, r: int, completed: Dict[int, str]) -> List[str]:
        seen, texts = set(), []
        for idx in sorted(completed):
            t = completed[idx].strip()
            if t and t not in seen:
                texts.append(t)
                seen.add(t)
        with open(self._round_file(r), 'w', encoding='utf-8') as f:
            for t in texts:
                f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
        print(f"✓ Round {r}: {len(texts)} instructions → {self._round_file(r)}")
        return texts

    # ── 主入口 ────────────────────────────────────────────────────────────────
    def generate(self):
        self._stop_event.clear()
        orig_handler = signal.signal(signal.SIGINT, self._handle_interrupt)
        try:
            self._run_generation()
        finally:
            signal.signal(signal.SIGINT, orig_handler)
        if self._stop_event.is_set():
            print("\n✔ 进度已保存。重新运行相同命令即可从断点继续生成。\n")

    def _run_generation(self):
        print(f"\n{'='*60}")
        print(
            f"KNN-Instruct | language={self.language} | "
            f"rounds={self.config.number_of_rounds} | "
            f"threads={self.config.num_threads} | emb_dim={self.emb_dim}"
        )
        print(f"{'='*60}")

        all_instructions: List[str] = list(self.seed_sentences)
        X = self._get_or_compute_embeddings(0, self.seed_sentences)
        print(f"  Seed embeddings: {X.shape}")

        # 恢复已完成的轮次
        start_round = 1
        for r in range(1, self.config.number_of_rounds + 1):
            round_instrs = self._load_round_instructions(r)
            tmp_path     = self._tmp_file(r)
            if round_instrs and os.path.exists(tmp_path):
                os.remove(tmp_path)
                print(f"  清理残留 tmp 文件: {tmp_path}")
            if not round_instrs:
                start_round = r
                break
            round_emb = self._get_or_compute_embeddings(r, round_instrs)
            all_instructions.extend(round_instrs)
            X = np.concatenate((X, round_emb), axis=0)
            print(f"  ✓ Restored round {r}: {len(round_instrs)} instructions")
        else:
            start_round = self.config.number_of_rounds + 1

        if start_round > self.config.number_of_rounds:
            print("\n所有轮次已完成，直接生成最终合并文件。")
            self._merge_output()
            return

        print(
            f"\n从第 {start_round} 轮开始 | "
            f"all_instructions={len(all_instructions)} | X={X.shape}\n"
        )

        # gen_kwargs 与 LLMClient.generate() 签名对齐
        gen_kwargs = dict(
            max_new_tokens = self.config.max_new_tokens,
            temperature    = self.config.temperature,
            top_p          = self.config.top_p,
            do_sample      = self.config.do_sample,
        )

        for round_num in range(start_round, self.config.number_of_rounds + 1):
            if self._stop_event.is_set():
                break

            print(f"\n{'─'*60}")
            print(f"Round {round_num}/{self.config.number_of_rounds}")
            print(f"{'─'*60}")

            tmp_file  = self._tmp_file(round_num)
            completed: Dict[int, str] = self._load_tmp(round_num)
            if completed:
                print(f"  断点续跑：tmp 文件中已有 {len(completed)} 条结果")

            # Phase 1: 构建 KNN 提示词
            n_total = len(all_instructions)
            if self.config.max_total_instructions is not None:
                already_generated = len(all_instructions) - len(self.seed_sentences)
                remaining = self.config.max_total_instructions - already_generated
                if remaining <= 0:
                    print(f"  已达到总生成上限 {self.config.max_total_instructions}，停止")
                    break
                n_total = min(n_total, len(self.seed_sentences) + remaining)
                print(f"  本轮最多生成 {remaining} 条")

            k       = self.config.number_of_icl_demonstrations + 1
            pending: List[tuple] = []

            print(
                f"Phase 1: Building KNN prompts "
                f"(total={n_total}, already_done={len(completed)})..."
            )

            for i in range(0, n_total, self.config.embedding_batch_size):
                bsz       = min(self.config.embedding_batch_size, n_total - i)
                batch_emb = X[i: i + bsz]
                D         = 1 - pairwise_distances(batch_emb, X, metric="cosine")
                nn_idx    = np.argsort(D, axis=-1)[:, -k:]

                for j in range(bsz):
                    idx = i + j
                    if idx in completed:
                        continue
                    nbr = nn_idx[j, :-1].tolist()
                    exs = [all_instructions[n] for n in nbr]
                    exs.append(all_instructions[idx])
                    pending.append(
                        (idx, PromptGenerator.get_knn_prompt(self.language, exs))
                    )

            print(f"  ✓ {len(pending)} prompts to generate")

            if not pending:
                print("  所有索引已完成，直接 finalize...")
                new_instrs = self._finalize_round(round_num, completed)
                if new_instrs:
                    emb = self._get_or_compute_embeddings(round_num, new_instrs)
                    all_instructions.extend(new_instrs)
                    X = np.concatenate((X, emb), axis=0)
                if os.path.exists(tmp_file):
                    os.remove(tmp_file)
                continue

            if self.config.verbose:
                print(f"\n  [Sample Prompt idx={pending[0][0]}]\n"
                      f"  {pending[0][1][:400]}...\n")

            # Phase 2: 多线程并发请求
            print(
                f"Phase 2: Generating "
                f"({self.config.num_threads} threads → vLLM API)..."
            )

            def write_to_tmp(idx: int, text: str):
                with self._file_lock:
                    with open(tmp_file, 'a', encoding='utf-8') as fh:
                        fh.write(
                            json.dumps(
                                {"idx": idx, "text": text}, ensure_ascii=False
                            ) + "\n"
                        )
                    completed[idx] = text

            task_q    = queue_module.Queue(maxsize=self.config.queue_depth)
            pbar_lock = threading.Lock()
            pbar      = tqdm(total=len(pending), desc=f"Round {round_num}")

            workers = [
                threading.Thread(
                    target=self._worker,
                    args=(task_q, gen_kwargs, write_to_tmp, pbar_lock, pbar),
                    daemon=True,
                )
                for _ in range(self.config.num_threads)
            ]
            for t in workers:
                t.start()

            submitted_all = True
            for item in pending:
                if self._stop_event.is_set():
                    submitted_all = False
                    break
                while not self._stop_event.is_set():
                    try:
                        task_q.put(item, timeout=0.5)
                        break
                    except queue_module.Full:
                        pass
                else:
                    submitted_all = False
                    break

            for _ in range(self.config.num_threads):
                task_q.put(None)

            task_q.join()
            pbar.close()
            for t in workers:
                t.join()

            if not submitted_all or self._stop_event.is_set():
                print(
                    f"\n  [中断] Round {round_num} 中止，"
                    f"已保存 {len(completed)} 条到:\n  {tmp_file}"
                )
                break

            # Phase 3: finalize
            print("Phase 3: Finalizing round...")
            new_instrs = self._finalize_round(round_num, completed)

            # Phase 4: 嵌入
            if new_instrs:
                print(f"Phase 4: Computing embeddings for {len(new_instrs)} items...")
                Y = self.embedder.encode(new_instrs, show_progress_bar=True)
                Y.tofile(self._emb_file(round_num))
                print(f"  ✓ Saved embeddings → {self._emb_file(round_num)}")
                all_instructions.extend(new_instrs)
                X = np.concatenate((X, Y), axis=0)

            if os.path.exists(tmp_file):
                os.remove(tmp_file)

            print(
                f"\n  Round {round_num} 完成: "
                f"new={len(new_instrs)}, total={len(all_instructions)}, X={X.shape}"
            )

        if self._stop_event.is_set():
            return
        self._merge_output()

    def _merge_output(self):
        print(f"\n{'='*60}")
        print("Merging all rounds → final output file...")
        final     = os.path.join(self.config.output_dir, self.config.output_filename)
        all_texts: List[str] = []
        for r in range(1, self.config.number_of_rounds + 1):
            all_texts.extend(self._load_round_instructions(r))
        with open(final, 'w', encoding='utf-8') as f:
            for t in all_texts:
                f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
        print(f"✓ {len(all_texts)} instructions → {final}")
        print(f"{'='*60}\n")


# ══════════════════════════════════════════════════════════════════════════════
# 命令行
# ══════════════════════════════════════════════════════════════════════════════
def parse_args():
    parser = argparse.ArgumentParser(
        description="KNN-Instruct (vLLM OpenAI API 版)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--language",        type=str, required=True)
    parser.add_argument("--flores_path",     type=str, default=None)

    # API
    parser.add_argument("--model_name_or_path", type=str, default=_DEFAULT_LLM)
    parser.add_argument("--api_base_url",       type=str, default=_DEFAULT_API_URL)
    parser.add_argument("--api_key",            type=str, default=_DEFAULT_API_KEY)
    parser.add_argument(
        "--system_prompt", type=str, default=_DEFAULT_SYSTEM_PROMPT,
        help="System prompt 文本（默认已适配多语言生成任务）",
    )

    # 生成参数
    parser.add_argument("--max_new_tokens",   type=int,   default=512)
    parser.add_argument("--temperature",      type=float, default=0.4)
    parser.add_argument("--top_p",            type=float, default=0.8)
    parser.add_argument("--top_k",            type=int,   default=20)
    parser.add_argument("--presence_penalty", type=float, default=1.0)
    parser.add_argument(
        "--max_total_instructions", type=int, default=None,
        help="总生成条数硬上限（不含种子数据）",
    )

    # KNN
    parser.add_argument("--number_of_icl_demonstrations", type=int, default=5)
    parser.add_argument("--number_of_rounds",             type=int, default=5)

    # 嵌入 & 并发
    parser.add_argument("--embedding_batch_size", type=int, default=64)
    parser.add_argument("--num_threads",          type=int, default=16)
    parser.add_argument("--queue_depth",          type=int, default=32)

    # 其他
    parser.add_argument("--max_samples",     type=int,  default=None)
    parser.add_argument("--output_dir",      type=str,  default="./knn_instruct_output")
    parser.add_argument("--output_filename", type=str,  default=None)
    parser.add_argument("--verbose",         action="store_true", default=False)

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg  = KNNInstructConfig(
        language                     = args.language,
        flores_path                  = args.flores_path,
        model_name_or_path           = args.model_name_or_path,
        api_base_url                 = args.api_base_url,
        api_key                      = args.api_key,
        system_prompt                = args.system_prompt,
        max_new_tokens               = args.max_new_tokens,
        temperature                  = args.temperature,
        top_p                        = args.top_p,
        top_k                        = args.top_k,
        presence_penalty             = args.presence_penalty,
        max_total_instructions       = args.max_total_instructions,
        number_of_icl_demonstrations = args.number_of_icl_demonstrations,
        number_of_rounds             = args.number_of_rounds,
        embedding_batch_size         = args.embedding_batch_size,
        num_threads                  = args.num_threads,
        queue_depth                  = args.queue_depth,
        max_samples                  = args.max_samples,
        output_dir                   = args.output_dir,
        output_filename              = args.output_filename,
        verbose                      = args.verbose,
    )

    print(f"\n{'='*60}")
    print("KNN-Instruct Configuration")
    print(f"{'='*60}")
    print(f"  Language          : {cfg.language}")
    print(f"  FLORES path       : {cfg.flores_path or 'HuggingFace (online)'}")
    print(f"  LLM 模型          : {cfg.model_name_or_path}")
    print(f"  API 地址          : {cfg.api_base_url}")
    print(f"  enable_thinking   : False  (固定关闭)")
    print(f"  temperature       : {cfg.temperature}")
    print(f"  top_p             : {cfg.top_p}")
    print(f"  top_k             : {cfg.top_k}")
    print(f"  presence_penalty  : {cfg.presence_penalty}")
    print(f"  Embedding 模型    : LaBSE @ {_LABSE_PATH}")
    print(f"  KNN k             : {cfg.number_of_icl_demonstrations}")
    print(f"  Rounds            : {cfg.number_of_rounds}")
    print(f"  Threads           : {cfg.num_threads}  (queue={cfg.queue_depth})")
    print(f"  Output dir        : {cfg.output_dir}")
    if cfg.max_total_instructions:
        print(f"  Max instructions  : {cfg.max_total_instructions}")
    print(f"{'='*60}\n")

    try:
        generator = KNNInstructGenerator(cfg)
        generator.generate()
    except Exception as e:
        print(f"\n✗ 错误: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit(main())