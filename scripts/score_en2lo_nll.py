import os
import json
import math
import argparse
import threading
import traceback
from typing import List, Dict, Iterator, Optional

import torch
import torch.nn.functional as F
import torch.multiprocessing as mp
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(
        description="Multi-GPU scoring for en->lo target-only conditional NLL."
    )
    parser.add_argument("--model_name_or_path", type=str, required=True,
                        help="Path or HuggingFace name of the causal LM, e.g. /path/to/Qwen3-8B")
    parser.add_argument("--input_jsonl", type=str, required=True,
                        help="Input jsonl file. Assumes source=lao, target=english by default.")
    parser.add_argument("--output_jsonl", type=str, required=True,
                        help="Output jsonl file with fields: en, lao, nll_score")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Batch size per worker")
    parser.add_argument("--max_length", type=int, default=2048,
                        help="Maximum sequence length")
    parser.add_argument("--source_key", type=str, default="source",
                        help="Input key for Lao text (default: source)")
    parser.add_argument("--target_key", type=str, default="target",
                        help="Input key for English text (default: target)")
    parser.add_argument("--append_eos", action="store_true",
                        help="Append eos token to the end of full sequence before scoring")
    parser.add_argument("--trust_remote_code", action="store_true",
                        help="Whether to trust remote code when loading tokenizer/model")
    parser.add_argument("--fp16", action="store_true",
                        help="Force float16 on GPU")
    parser.add_argument("--bf16", action="store_true",
                        help="Force bfloat16 on GPU")
    parser.add_argument("--num_workers", type=int, default=None,
                        help="Number of worker processes. Default: number of visible GPUs; CPU mode uses 1.")
    parser.add_argument("--task_queue_size", type=int, default=64,
                        help="Max size of the task queue")
    parser.add_argument("--result_queue_size", type=int, default=64,
                        help="Max size of the result queue")
    parser.add_argument("--count_total_first", action="store_true",
                        help="Count total non-empty lines first so tqdm can show total")
    return parser.parse_args()


def choose_dtype(args):
    if torch.cuda.is_available():
        if args.bf16:
            return torch.bfloat16
        if args.fp16:
            return torch.float16
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def build_prompt(en_text: str) -> str:
    return (
        "Please translate this English sentence into Lao.\n"
        "English:\n"
        f"{en_text}\n"
        "Lao:\n"
    )


def read_jsonl(path: str) -> Iterator[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"JSON decode error at line {line_no}: {e}")


def batch_iter(iterable: Iterator[Dict], batch_size: int) -> Iterator[List[Dict]]:
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def count_non_empty_lines(path: str) -> int:
    count = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def prepare_batch(
    batch: List[Dict],
    tokenizer,
    args,
    eos_token_id: Optional[int] = None
):
    """
    构造：
    - input_ids
    - attention_mask
    - labels（只有 Lao 目标端有效，其余部分为 -100）
    并保留 en / lao 原文用于输出
    """
    en_texts = []
    lao_texts = []
    prefix_texts = []
    full_texts = []

    for item in batch:
        # 输入里：source=lao, target=en
        lao = str(item[args.source_key]).strip()
        en = str(item[args.target_key]).strip()

        prefix = build_prompt(en)
        full_text = prefix + lao

        en_texts.append(en)
        lao_texts.append(lao)
        prefix_texts.append(prefix)
        full_texts.append(full_text)

    enc_prefix = tokenizer(
        prefix_texts,
        add_special_tokens=True,
        truncation=True,
        max_length=args.max_length,
        return_attention_mask=False,
    )

    enc_full = tokenizer(
        full_texts,
        add_special_tokens=True,
        truncation=True,
        max_length=args.max_length,
        return_attention_mask=False,
    )

    features = []
    truncated_count = 0

    for en, lao, prefix_ids, full_ids in zip(
        en_texts, lao_texts, enc_prefix["input_ids"], enc_full["input_ids"]
    ):
        prefix_len = min(len(prefix_ids), len(full_ids))

        # labels: prefix 部分全部 mask，只保留 Lao 目标端 token
        labels = [-100] * prefix_len + full_ids[prefix_len:]

        # 可选：在末尾追加 eos，并将 eos 也纳入目标端 loss
        if args.append_eos and eos_token_id is not None:
            if len(full_ids) < args.max_length:
                if len(full_ids) == 0 or full_ids[-1] != eos_token_id:
                    full_ids = full_ids + [eos_token_id]
                    labels = labels + [eos_token_id]

        target_token_count = sum(1 for x in labels if x != -100)
        if target_token_count == 0:
            truncated_count += 1

        features.append({
            "en": en,
            "lao": lao,
            "input_ids": full_ids,
            "labels": labels,
        })

    pad_id = tokenizer.pad_token_id
    max_len_in_batch = max(len(x["input_ids"]) for x in features)

    input_ids_batch = []
    attention_mask_batch = []
    labels_batch = []

    for feat in features:
        cur_len = len(feat["input_ids"])
        pad_len = max_len_in_batch - cur_len

        input_ids = feat["input_ids"] + [pad_id] * pad_len
        attention_mask = [1] * cur_len + [0] * pad_len
        labels = feat["labels"] + [-100] * pad_len

        input_ids_batch.append(input_ids)
        attention_mask_batch.append(attention_mask)
        labels_batch.append(labels)

    batch_tensors = {
        "en_texts": [x["en"] for x in features],
        "lao_texts": [x["lao"] for x in features],
        "input_ids": torch.tensor(input_ids_batch, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask_batch, dtype=torch.long),
        "labels": torch.tensor(labels_batch, dtype=torch.long),
        "truncated_count": truncated_count,
    }
    return batch_tensors


@torch.no_grad()
@torch.no_grad()
def score_batch(model, batch_tensors, device):
    """
    只计算目标端（Lao）token 的长度归一化条件 NLL
    更省显存的版本：
    1. use_cache=False
    2. 不做 shift_logits.contiguous()
    3. 不对整个 [B*T, V] 做 float copy
    4. 只对有效 target token 位置计算 loss
    """
    input_ids = batch_tensors["input_ids"].to(device, non_blocking=True)
    attention_mask = batch_tensors["attention_mask"].to(device, non_blocking=True)
    labels = batch_tensors["labels"].to(device, non_blocking=True)

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    )
    logits = outputs.logits  # [B, T, V]

    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]

    batch_size = shift_logits.size(0)

    avg_nll_list = []
    token_count_list = []

    for b in range(batch_size):
        valid_mask = (shift_labels[b] != -100)
        token_count = int(valid_mask.sum().item())

        if token_count == 0:
            avg_nll_list.append(float("nan"))
            token_count_list.append(0)
            continue

        # 只取目标端有效位置，避免对整段 prefix/pad 做 CE
        valid_logits = shift_logits[b][valid_mask]   # [N_valid, V]
        valid_labels = shift_labels[b][valid_mask]   # [N_valid]

        # 这里只对当前样本的有效 token 做 sum loss，再自己除长度
        nll_sum = F.cross_entropy(
            valid_logits.float(),
            valid_labels,
            reduction="sum"
        )

        avg_nll = (nll_sum / token_count).item()

        avg_nll_list.append(avg_nll)
        token_count_list.append(token_count)

        del valid_logits, valid_labels, nll_sum

    del outputs, logits, shift_logits, shift_labels, input_ids, attention_mask, labels

    return avg_nll_list, token_count_list


def worker_main(
    worker_id: int,
    args,
    task_queue,
    result_queue,
):
    """
    每个 worker 绑定一张可见 GPU，独立加载模型并处理 batch。
    """
    try:
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{worker_id}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = True
        else:
            device = torch.device("cpu")

        dtype = choose_dtype(args)

        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name_or_path,
            trust_remote_code=args.trust_remote_code,
        )

        if tokenizer.pad_token is None:
            if tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
            elif tokenizer.unk_token is not None:
                tokenizer.pad_token = tokenizer.unk_token
            else:
                tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

        tokenizer.padding_side = "right"

        model = AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=args.trust_remote_code,
        )

        if len(tokenizer) > model.get_input_embeddings().weight.size(0):
            model.resize_token_embeddings(len(tokenizer))

        model.to(device)
        model.eval()

        eos_token_id = tokenizer.eos_token_id

        while True:
            item = task_queue.get()
            if item is None:
                break

            batch = item["batch"]

            batch_tensors = prepare_batch(
                batch=batch,
                tokenizer=tokenizer,
                args=args,
                eos_token_id=eos_token_id,
            )

            nll_scores, token_counts = score_batch(model, batch_tensors, device)

            records = []
            for en, lao, nll_score, tok_cnt in zip(
                batch_tensors["en_texts"],
                batch_tensors["lao_texts"],
                nll_scores,
                token_counts,
            ):
                if tok_cnt == 0:
                    record = {
                        "en": en,
                        "lao": lao,
                        "nll_score": None
                    }
                else:
                    record = {
                        "en": en,
                        "lao": lao,
                        "nll_score": float(nll_score)
                    }
                records.append(record)

            result_queue.put({
                "type": "result",
                "records": records,
                "truncated_count": batch_tensors["truncated_count"],
            })

        result_queue.put({
            "type": "done",
            "worker_id": worker_id
        })

    except Exception as e:
        result_queue.put({
            "type": "error",
            "worker_id": worker_id,
            "error": repr(e),
            "traceback": traceback.format_exc(),
        })


def producer_thread_fn(args, task_queue, num_workers):
    """
    主进程中的生产线程：
    读取 jsonl -> 切 batch -> 放入任务队列
    最后给每个 worker 一个停止信号
    """
    try:
        data_iter = read_jsonl(args.input_jsonl)
        for batch in batch_iter(data_iter, args.batch_size):
            task_queue.put({"batch": batch})
    finally:
        for _ in range(num_workers):
            task_queue.put(None)


def main():
    args = parse_args()

    os.makedirs(os.path.dirname(args.output_jsonl) or ".", exist_ok=True)

    if torch.cuda.is_available():
        visible_gpu_count = torch.cuda.device_count()
        if visible_gpu_count == 0:
            num_workers = 1
        else:
            num_workers = visible_gpu_count if args.num_workers is None else min(args.num_workers, visible_gpu_count)
    else:
        num_workers = 1 if args.num_workers is None else 1

    total_samples = None
    if args.count_total_first:
        print("Counting total non-empty lines for tqdm...")
        total_samples = count_non_empty_lines(args.input_jsonl)

    print(f"Visible GPUs: {torch.cuda.device_count() if torch.cuda.is_available() else 0}")
    print(f"Using worker processes: {num_workers}")

    ctx = mp.get_context("spawn")
    task_queue = ctx.Queue(maxsize=args.task_queue_size)
    result_queue = ctx.Queue(maxsize=args.result_queue_size)

    workers = []
    for worker_id in range(num_workers):
        p = ctx.Process(
            target=worker_main,
            args=(worker_id, args, task_queue, result_queue),
        )
        p.start()
        workers.append(p)

    producer = threading.Thread(
        target=producer_thread_fn,
        args=(args, task_queue, num_workers),
        daemon=True,
    )
    producer.start()

    total_count = 0
    total_truncated = 0
    done_workers = 0

    with open(args.output_jsonl, "w", encoding="utf-8") as fout:
        with tqdm(total=total_samples, desc="Saved", unit="sample") as pbar:
            while done_workers < num_workers:
                msg = result_queue.get()

                msg_type = msg["type"]

                if msg_type == "result":
                    records = msg["records"]
                    total_truncated += msg["truncated_count"]

                    for record in records:
                        fout.write(json.dumps(record, ensure_ascii=False) + "\n")

                    fout.flush()

                    saved_now = len(records)
                    total_count += saved_now
                    pbar.update(saved_now)

                elif msg_type == "done":
                    done_workers += 1

                elif msg_type == "error":
                    worker_id = msg.get("worker_id", "unknown")
                    err = msg.get("error", "")
                    tb = msg.get("traceback", "")
                    print(f"\n[Worker {worker_id} Error] {err}")
                    print(tb)

                    for p in workers:
                        if p.is_alive():
                            p.terminate()
                    raise RuntimeError(f"Worker {worker_id} failed: {err}")

    producer.join()

    for p in workers:
        p.join()

    print(f"\nDone. Total saved samples: {total_count}")
    print(f"Output saved to: {args.output_jsonl}")
    if total_truncated > 0:
        print(f"Warning: {total_truncated} samples had zero target tokens after truncation and were written with nll_score=null.")


if __name__ == "__main__":
    main()