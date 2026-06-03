import os
import re
import json
import sys
import argparse
import numpy as np
from tqdm import tqdm
from typing import List, Dict, Set
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from rouge_score import rouge_scorer
from datasets import load_dataset
from openai import OpenAI
from threading import Lock
import hashlib


@dataclass
class SelfInstructConfig:
    """配置类：存储 Self-Instruction 生成的所有参数"""
    # 语言和数据集配置
    language: str
    flores_path: str

    # 生成参数
    num_total_instructions: int = 10000
    num_icl_demonstrations: int = 5
    num_icl_synthetic: int = 2
    num_generations_per_step: int = 20

    # 质量控制
    rouge_threshold: float = 0.7
    max_no_progress_rounds: int = 50

    # 模型参数
    max_tokens: int = 1024
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    presence_penalty: float = 1.0

    # 并发配置（核心优化）
    # num_threads: 线程池大小，建议设为 VLLM 能高效并发处理的请求数（如 16~32）
    # queue_depth: 同时在飞的任务数，建议 >= num_threads，保证线程始终有任务可执行
    num_threads: int = 16
    queue_depth: int = 32

    # 输出配置
    output_dir: str = "./output"
    seed: int = 42
    verbose: bool = True


class VLLMClient:
    """VLLM 客户端封装（线程安全）"""

    def __init__(self, config: SelfInstructConfig):
        self.config = config
        # OpenAI 客户端内部使用 httpx，本身是线程安全的
        self.client = OpenAI(
            api_key="EMPTY",
            base_url="http://localhost:8010/v1",
        )
        self.model_path = "/home/xuhaojie/jupyterlab/models/Qwen3-14B"

    def generate(self, prompt: str) -> str:
        """单次生成（线程安全，多线程直接调用此方法）"""
        try:
            chat_response = self.client.chat.completions.create(
                model=self.model_path,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                presence_penalty=self.config.presence_penalty,
                extra_body={
                    "top_k": self.config.top_k,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            return chat_response.choices[0].message.content.strip()
        except Exception as e:
            if self.config.verbose:
                tqdm.write(f"⚠ Generation error: {e}")
            return ""


class FastQualityFilter:
    """
    快速质量过滤器（多线程安全版）

    核心修复：将原来分离的 is_duplicate() + add_to_cache() 合并为
    原子操作 check_and_add()，彻底消除 TOCTOU 竞态条件：
      旧逻辑：线程A检查(未重复) → 线程B检查(未重复) → A添加 → B添加（重复数据入库！）
      新逻辑：check 和 add 在同一把锁内完成，不可分割
    """

    def __init__(self, threshold: float = 0.7, sample_size: int = 1000):
        self.threshold = threshold
        self.sample_size = sample_size
        self.scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)

        self.tokenized_cache: List = []
        self.text_hashes: Set[str] = set()

        self.lock = Lock()

    def _compute_hash(self, text: str) -> str:
        normalized = re.sub(r'[^\w\s]', '', text.lower())
        return hashlib.md5(normalized.encode()).hexdigest()

    def add_to_cache(self, text: str):
        """仅在单线程初始化阶段使用（加载已有数据时）"""
        with self.lock:
            tokens = self.scorer._tokenizer.tokenize(text)
            self.tokenized_cache.append(tokens)
            self.text_hashes.add(self._compute_hash(text))

    def check_and_add(self, text: str) -> bool:
        """
        原子性检查 + 添加（多线程核心方法）

        在单一锁内完成"检查是否重复"和"添加到缓存"两步操作，
        避免多线程下的竞态条件。

        返回：True = 文本通过过滤（非重复）并已添加到缓存
              False = 文本重复，已丢弃
        """
        with self.lock:
            # 第一层：Hash 快速去重（O(1)）
            text_hash = self._compute_hash(text)
            if text_hash in self.text_hashes:
                return False

            # 缓存为空时直接添加
            if not self.tokenized_cache:
                tokens = self.scorer._tokenizer.tokenize(text)
                self.tokenized_cache.append(tokens)
                self.text_hashes.add(text_hash)
                return True

            candidate_tokens = self.scorer._tokenizer.tokenize(text)

            # 第二层：采样 ROUGE 比较
            if len(self.tokenized_cache) > self.sample_size:
                recent_size = self.sample_size // 2
                old_sample_size = self.sample_size - recent_size

                recent_cache = self.tokenized_cache[-recent_size:]
                old_cache_size = len(self.tokenized_cache) - recent_size

                if old_cache_size > 0:
                    sample_indices = np.random.choice(
                        old_cache_size,
                        size=min(old_sample_size, old_cache_size),
                        replace=False
                    )
                    sampled_cache = [self.tokenized_cache[i] for i in sample_indices]
                else:
                    sampled_cache = []

                compare_cache = recent_cache + sampled_cache
            else:
                compare_cache = self.tokenized_cache

            max_score = max(
                (rouge_scorer._score_lcs(candidate_tokens, cached).fmeasure
                 for cached in compare_cache),
                default=0.0
            )

            if max_score > self.threshold:
                return False

            # 通过所有过滤，原子性写入缓存
            self.tokenized_cache.append(candidate_tokens)
            self.text_hashes.add(text_hash)
            return True


class PromptBuilder:
    """提示词构建器"""

    @staticmethod
    def build_si_prompt(language: str, examples: List[str], num_to_generate: int = 20) -> str:
        header = f"""You are a helpful and precise polyglot assistant which is highly proficient in multiple languages including {language}.

You are asked to come up with {num_to_generate} passages.

Here are the requirements:
1. The passages should be in {language}.
2. The instructions should be from 1 to 3 sentences long. Imperative sentences and questions are permitted.
3. The passages should be grammatically correct with respect to the rules of the {language} language.
4. Generate diverse passages that cover a wide range of topics, not necessarily related to {language}-speaking countries.
5. DO NOT INCLUDE THEIR ENGLISH TRANSLATION IN ANY FORM, WHETHER IN PARENTHESES OR OTHERWISE.

Complete the following list of passages while adhering to the above requirements and maintaining the format of the initial instances. Write only the passages, without any additional content.

List of {num_to_generate} passages:
"""
        examples_text = "\n\n##\n\n".join([f"{i+1}. {example}" for i, example in enumerate(examples)])
        examples_text += "\n\n##"
        return header + "\n\n" + examples_text


class DataLoader:
    """数据加载器"""

    @staticmethod
    def load_flores_data(flores_path: str, language: str) -> List[str]:
        sentences = []

        try:
            if os.path.exists(flores_path):
                try:
                    with open(flores_path, 'r', encoding='utf-8') as f:
                        for line in f:
                            try:
                                data = json.loads(line)
                                if 'text' in data:
                                    sentences.append(data['text'])
                                elif 'sentence' in data:
                                    sentences.append(data['sentence'])
                            except json.JSONDecodeError:
                                break

                    if sentences:
                        print(f"✓ Loaded {len(sentences)} sentences from JSONL file")
                        return sentences
                except Exception:
                    pass

                with open(flores_path, 'r', encoding='utf-8') as f:
                    sentences = [line.strip() for line in f if line.strip()]

                print(f"✓ Loaded {len(sentences)} sentences from text file")
                return sentences
            else:
                print(f"Loading from HuggingFace dataset: {flores_path}")
                dataset = load_dataset(flores_path, split="dev")
                sentences = [example["sentence"] for example in dataset]
                print(f"✓ Loaded {len(sentences)} sentences from HuggingFace")
                return sentences

        except Exception as e:
            print(f"✗ Error loading data for {language}: {e}")
            return []


class SelfInstructGenerator:
    """Self-Instruction 生成器（持续流水线并行版）"""

    def __init__(self, config: SelfInstructConfig):
        self.config = config
        self.client = VLLMClient(config)

        # numpy RNG 非线程安全，必须加锁保护
        self._rng = np.random.default_rng(config.seed)
        self._rng_lock = Lock()

        # generated_instructions 多线程读写，需加锁
        self.generated_instructions: List[str] = []
        self._data_lock = Lock()

        self.quality_filter = FastQualityFilter(config.rouge_threshold)
        self._file_lock = Lock()

        print(f"\n{'='*60}")
        print(f"Loading seed data for {config.language}...")
        print(f"{'='*60}")
        self.seed_data = DataLoader.load_flores_data(config.flores_path, config.language)

        if not self.seed_data:
            raise ValueError(f"Failed to load seed data for {config.language}")

        os.makedirs(config.output_dir, exist_ok=True)
        self._load_existing_data()

    def _load_existing_data(self):
        output_file = os.path.join(self.config.output_dir, f"{self.config.language}.jsonl")

        if os.path.exists(output_file):
            print(f"\nLoading existing data from {output_file}...")
            with open(output_file, "r", encoding="utf-8") as f:
                for line in f:
                    data = json.loads(line)
                    instruction = data["text"]
                    self.generated_instructions.append(instruction)
                    self.quality_filter.add_to_cache(instruction)
            print(f"✓ Loaded {len(self.generated_instructions)} existing instructions")
        else:
            print(f"\nNo existing data found. Starting fresh.")

    def _sample_examples(self) -> List[str]:
        """
        线程安全的示例采样。

        关键设计：分两步持锁，避免同时持有 _data_lock 和 _rng_lock 造成死锁。
        Step1：快照 generated_instructions（短暂持 _data_lock，仅复制引用列表）
        Step2：基于快照做随机采样（持 _rng_lock）
        """
        num_seed = self.config.num_icl_demonstrations - self.config.num_icl_synthetic
        num_synthetic = self.config.num_icl_synthetic

        # Step1: 快照（持锁时间极短，仅复制引用，不涉及 RNG）
        with self._data_lock:
            gen_snapshot = list(self.generated_instructions)

        # Step2: 随机采样（持 rng_lock，不再持 data_lock）
        with self._rng_lock:
            seed_indices = self._rng.choice(len(self.seed_data), size=num_seed, replace=False)
            seed_examples = [self.seed_data[i] for i in seed_indices]

            if len(gen_snapshot) >= num_synthetic:
                synthetic_indices = self._rng.choice(
                    len(gen_snapshot), size=num_synthetic, replace=False
                )
                synthetic_examples = [gen_snapshot[i] for i in synthetic_indices]
            else:
                extra_indices = self._rng.choice(
                    len(self.seed_data), size=num_synthetic, replace=False
                )
                synthetic_examples = [self.seed_data[i] for i in extra_indices]

            examples = seed_examples + synthetic_examples
            self._rng.shuffle(examples)

        return examples

    def _parse_generation(self, text: str) -> List[str]:
        """解析生成的文本（无状态，天然线程安全）"""
        stop_words = ["##", "List of", "Complete the following"]

        for stop_word in stop_words:
            if stop_word in text:
                text = text.split(stop_word)[0]

        if f"{self.config.num_icl_demonstrations + 1}. " in text:
            pattern = r"(\d+\. ?(?:\n)?)"
        else:
            pattern = r"(\d+\.\n)"

        splitted = re.split(pattern, text)

        candidates = []
        for i, element in enumerate(splitted):
            if i == 0 or i % 2 == 1:
                continue
            candidate = element.replace("#", "").strip().split("\n\n")[0].strip()
            if len(candidate) <= 10:
                continue
            candidates.append(candidate)

        return candidates

    def _generate_single_task(self, task_id: int) -> int:
        """
        完整的单任务流水线（线程安全）

        每个线程独立执行全流程：采样 → 构建Prompt → LLM调用 → 解析 → 过滤 → 保存
        这是实现真正流水线并行的关键：不同任务的各阶段可以完全重叠执行。

        返回：本次任务保留的候选数量
        """
        try:
            # 1. 采样示例（线程安全）
            examples = self._sample_examples()

            # 2. 构建 Prompt（无状态，天然线程安全）
            prompt = PromptBuilder.build_si_prompt(
                self.config.language,
                examples,
                self.config.num_generations_per_step
            )

            # 3. LLM 调用（OpenAI httpx 客户端本身线程安全）
            response = self.client.generate(prompt)

            if not response:
                return 0

            # 4. 解析候选（无状态，天然线程安全）
            candidates = self._parse_generation(response)

            if not candidates:
                return 0

            # 5. 原子性过滤：check_and_add 在单次加锁内完成检查和写入
            kept = [c for c in candidates if self.quality_filter.check_and_add(c)]

            if not kept:
                return 0

            # 6. 更新内存列表（线程安全）
            with self._data_lock:
                self.generated_instructions.extend(kept)

            # 7. 批量写文件（线程安全）
            output_file = os.path.join(self.config.output_dir, f"{self.config.language}.jsonl")
            with self._file_lock:
                with open(output_file, "a", encoding="utf-8") as f:
                    for item in kept:
                        f.write(json.dumps({"text": item}, ensure_ascii=False) + "\n")

            return len(kept)

        except Exception as e:
            if self.config.verbose:
                tqdm.write(f"⚠ Task {task_id} error: {e}")
            return 0

    def generate(self):
        """
        主生成流程（持续流水线并行）

        架构原理：
          旧方案（有同步屏障）：
            [准备batch] → [并行LLM×16] → 等所有完成 → [串行处理] → 重复
                                          ↑ 同步屏障，GPU空转等最慢请求

          新方案（无同步屏障）：
            持续维持 queue_depth 个完整任务在飞，任务完成立即补充新任务
            Task1: [采样→Prompt→LLM→过滤→保存] ━━━━━━━━━━━━━━━━━┓
            Task2:      [采样→Prompt→LLM→过滤→保存] ━━━━━━━━━━━━━┫ 完成→立即提交新任务
            Task3:           [采样→Prompt→LLM→过滤→保存] ━━━━━━━━┛
            ...（queue_depth 个任务持续滚动）
        """
        print(f"\n{'='*60}")
        print(f"Starting Self-Instruction Generation (Pipeline Parallel)")
        print(f"{'='*60}")
        print(f"Language:    {self.config.language}")
        print(f"Target:      {self.config.num_total_instructions} instructions")
        print(f"Current:     {len(self.generated_instructions)} instructions")
        print(f"Threads:     {self.config.num_threads}")
        print(f"Queue Depth: {self.config.queue_depth}")
        print(f"{'='*60}\n")

        total_generated = len(self.generated_instructions)
        target = self.config.num_total_instructions
        no_progress_count = 0
        task_id = 0
        completed_tasks = 0

        progress_bar = tqdm(
            total=target,
            initial=total_generated,
            desc=f"[{self.config.language}] Progress",
            unit="inst",
            file=sys.stdout,
            ncols=100,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}'
        )

        with ThreadPoolExecutor(max_workers=self.config.num_threads) as executor:
            # future -> task_id 映射表
            future_to_id: Dict = {}

            # 预热：一次性填满任务队列，让所有线程立即开始工作
            for _ in range(self.config.queue_depth):
                f = executor.submit(self._generate_single_task, task_id)
                future_to_id[f] = task_id
                task_id += 1

            stop = False
            while future_to_id and not stop:
                # wait(FIRST_COMPLETED)：等待任意一个或多个任务完成，
                # 不像 as_completed 那样需要迭代器，可以安全地在循环中修改 future 集合
                done, _ = wait(list(future_to_id.keys()), return_when=FIRST_COMPLETED)

                for future in done:
                    tid = future_to_id.pop(future)
                    completed_tasks += 1

                    try:
                        kept_count = future.result()
                    except Exception as e:
                        if self.config.verbose:
                            tqdm.write(f"⚠ Task {tid} exception: {e}")
                        kept_count = 0

                    # 更新统计
                    if kept_count > 0:
                        no_progress_count = 0
                        total_generated += kept_count
                        progress_bar.update(kept_count)
                    else:
                        no_progress_count += 1

                    progress_bar.set_postfix({
                        'InFlight': len(future_to_id),
                        'NoProgress': f'{no_progress_count}/{self.config.max_no_progress_rounds}',
                        'Tasks': completed_tasks,
                    })

                    # 检查停止条件
                    if total_generated >= target:
                        tqdm.write(f"\n✓ Reached target: {total_generated}/{target}")
                        stop = True
                        break

                    if no_progress_count >= self.config.max_no_progress_rounds:
                        tqdm.write(
                            f"\n⚠ Stopping: No progress for "
                            f"{self.config.max_no_progress_rounds} consecutive tasks"
                        )
                        stop = True
                        break

                    # 关键：任务完成后立即补充新任务，保持队列深度
                    while len(future_to_id) < self.config.queue_depth:
                        new_f = executor.submit(self._generate_single_task, task_id)
                        future_to_id[new_f] = task_id
                        task_id += 1

            # 退出时取消所有未完成的任务
            for f in list(future_to_id.keys()):
                f.cancel()

        progress_bar.close()

        print(f"\n{'='*60}")
        print(f"✓ Generation Complete!")
        print(f"{'='*60}")
        print(f"Language:         {self.config.language}")
        print(f"Total Generated:  {len(self.generated_instructions)}")
        print(f"Total Tasks Done: {completed_tasks}")
        print(f"Output: {os.path.join(self.config.output_dir, f'{self.config.language}.jsonl')}")
        print(f"{'='*60}\n")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Self-Instruction Data Generation (Pipeline Parallel)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument("--language", type=str, required=True)
    parser.add_argument("--flores_path", type=str, required=True)
    parser.add_argument("--num_total_instructions", type=int, default=10000)
    parser.add_argument("--num_icl_demonstrations", type=int, default=5)
    parser.add_argument("--num_icl_synthetic", type=int, default=2)
    parser.add_argument("--num_generations_per_step", type=int, default=20)
    parser.add_argument("--rouge_threshold", type=float, default=0.7)
    parser.add_argument("--max_no_progress_rounds", type=int, default=50)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--presence_penalty", type=float, default=1.0)
    parser.add_argument("--num_threads", type=int, default=16,
                        help="线程池大小，建议 16~32")
    parser.add_argument("--queue_depth", type=int, default=32,
                        help="同时在飞的任务数，建议 >= num_threads")
    parser.add_argument("--output_dir", type=str, default="./self_instruct_output")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true", default=True)

    return parser.parse_args()


def main():
    args = parse_args()

    config = SelfInstructConfig(
        language=args.language,
        flores_path=args.flores_path,
        num_total_instructions=args.num_total_instructions,
        num_icl_demonstrations=args.num_icl_demonstrations,
        num_icl_synthetic=args.num_icl_synthetic,
        num_generations_per_step=args.num_generations_per_step,
        rouge_threshold=args.rouge_threshold,
        max_no_progress_rounds=args.max_no_progress_rounds,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        presence_penalty=args.presence_penalty,
        num_threads=args.num_threads,
        queue_depth=args.queue_depth,
        output_dir=args.output_dir,
        seed=args.seed,
        verbose=args.verbose,
    )

    try:
        generator = SelfInstructGenerator(config)
        generator.generate()
    except KeyboardInterrupt:
        print("\n\n⚠ Interrupted by user")
    except Exception as e:
        print(f"\n\n✗ Error: {e}")
        raise


if __name__ == "__main__":
    main()