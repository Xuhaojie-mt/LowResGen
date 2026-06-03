import json
import time
import argparse
import statistics
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from openai import OpenAI
from tqdm import tqdm


# =========================
# 固定配置：按你的环境修改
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
WARMUP_REQUESTS = 10

# INSTRUCTION = "Please translate this English sentence into Lao."
# SYSTEM_PROMPT = (
#     "You are a professional translation system. "
#     "Translate the given English sentence into Lao. "
#     "Return only the Lao translation."
# )


# INSTRUCTION = "Please translate this English sentence into North Azerbaijani."
# SYSTEM_PROMPT = (
#     "You are a professional translation system. "
#     "Translate the given English sentence into North Azerbaijani. "
#     "Return only the North Azerbaijani translation."
# )


INSTRUCTION = "Please translate this English sentence into Khmer."
SYSTEM_PROMPT = (
    "You are a professional translation system. "
    "Translate the given English sentence into Khmer. "
    "Return only the Khmer translation."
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
        "--input-file",
        type=str,
        default=INPUT_FILE,
        help="英文输入文件，每行一句",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=BASE_URL,
        help="vLLM OpenAI-compatible server base_url，例如 http://localhost:8010/v1",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=API_KEY,
        help="API key",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=NUM_WORKERS,
        help="并发线程数",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=MAX_TOKENS,
        help="max_tokens",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=TEMPERATURE,
        help="temperature",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=TOP_P,
        help="top_p",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=TOP_K,
        help="top_k",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=TIMEOUT,
        help="单请求超时时间（秒）",
    )
    parser.add_argument(
        "--request-retries",
        type=int,
        default=REQUEST_RETRIES,
        help="失败重试次数",
    )
    parser.add_argument(
        "--warmup-requests",
        type=int,
        default=WARMUP_REQUESTS,
        help="正式统计前的预热请求数",
    )
    parser.add_argument(
        "--detail-jsonl",
        type=str,
        default="",
        help="可选，保存每条请求详细结果到 jsonl",
    )
    parser.add_argument(
        "--save-translations",
        type=str,
        default="",
        help="可选，保存翻译输出到 txt",
    )
    return parser.parse_args()


def build_client(base_url: str, api_key: str, timeout: float):
    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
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


def read_lines(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def percentile(values, p):
    if not values:
        return 0.0
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    rank = (len(values) - 1) * (p / 100.0)
    low = int(rank)
    high = min(low + 1, len(values) - 1)
    frac = rank - low
    return values[low] * (1 - frac) + values[high] * frac


def get_metrics_url(base_url: str) -> str:
    base_url = base_url.rstrip("/")
    if base_url.endswith("/v1"):
        return base_url[:-3] + "/metrics"
    return base_url + "/metrics"


def fetch_metrics(metrics_url: str):
    try:
        resp = requests.get(metrics_url, timeout=10)
        resp.raise_for_status()
        return resp.text
    except Exception as e:
        print(f"[WARN] failed to fetch /metrics: {e}")
        return None


def parse_counter_sum(metrics_text: str, metric_name: str):
    """
    累加形如：
    vllm:prompt_tokens{model_name="xxx"} 1234
    vllm:request_success{finished_reason="stop",model_name="xxx"} 56
    的所有样本值
    """
    if not metrics_text:
        return None

    total = 0.0
    found = False

    for line in metrics_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if not (line.startswith(metric_name + "{") or line.startswith(metric_name + " ")):
            continue

        try:
            value = float(line.split()[-1])
            total += value
            found = True
        except Exception:
            pass

    return total if found else None


def snapshot_server_counters(base_url: str):
    metrics_url = get_metrics_url(base_url)
    metrics_text = fetch_metrics(metrics_url)
    if metrics_text is None:
        return None

    return {
        "prompt_tokens": parse_counter_sum(metrics_text, "vllm:prompt_tokens"),
        "generation_tokens": parse_counter_sum(metrics_text, "vllm:generation_tokens"),
        "request_success": parse_counter_sum(metrics_text, "vllm:request_success"),
    }


def request_one(src_text: str, cfg):
    client = build_client(cfg.base_url, cfg.api_key, cfg.timeout)
    last_error = None

    for _ in range(cfg.request_retries + 1):
        t0 = time.perf_counter()
        try:
            response = client.chat.completions.create(
                model=cfg.model_name,
                messages=build_messages(src_text),
                max_tokens=cfg.max_tokens,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                extra_body={
                    "top_k": cfg.top_k,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            latency = time.perf_counter() - t0

            content = response.choices[0].message.content
            content = "" if content is None else content

            usage = getattr(response, "usage", None)
            prompt_tokens = getattr(usage, "prompt_tokens", None) if usage is not None else None
            completion_tokens = getattr(usage, "completion_tokens", None) if usage is not None else None
            total_tokens = getattr(usage, "total_tokens", None) if usage is not None else None

            return {
                "ok": True,
                "src": src_text,
                "output": content,
                "latency_s": latency,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "error": None,
            }

        except Exception as e:
            last_error = str(e)

    return {
        "ok": False,
        "src": src_text,
        "output": "",
        "latency_s": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "error": last_error,
    }


def warmup(lines, cfg):
    if cfg.warmup_requests <= 0:
        return
    n = min(cfg.warmup_requests, len(lines))
    print(f"Warmup with {n} requests ...")
    for i in tqdm(range(n), desc="Warmup"):
        _ = request_one(lines[i], cfg)


def save_detail_jsonl(results, path: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Detail JSONL saved to: {path}")


def save_translations(results, path: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in results:
            if item["ok"]:
                f.write(item["output"] + "\n")
            else:
                f.write("\n")
    print(f"Translations saved to: {path}")


def main():
    args = parse_args()
    src_lines = read_lines(args.input_file)
    print(f"Loaded {len(src_lines)} lines from {args.input_file}")

    if len(src_lines) == 0:
        print("Input file is empty.")
        return

    # 预热，不计入正式 benchmark
    warmup(src_lines, args)

    # 正式 benchmark 前抓一份 server 计数器
    server_before = snapshot_server_counters(args.base_url)

    results = []
    t_start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
        futures = [executor.submit(request_one, src, args) for src in src_lines]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Benchmarking"):
            results.append(fut.result())

    t_end = time.perf_counter()
    benchmark_duration = t_end - t_start

    # benchmark 后抓一份 server 计数器
    server_after = snapshot_server_counters(args.base_url)

    ok_results = [x for x in results if x["ok"]]
    fail_results = [x for x in results if not x["ok"]]

    latencies = [x["latency_s"] for x in ok_results if x["latency_s"] is not None]

    # 先尝试从 response.usage 聚合 token
    usage_prompt_tokens = sum(x["prompt_tokens"] for x in ok_results if x["prompt_tokens"] is not None)
    usage_completion_tokens = sum(x["completion_tokens"] for x in ok_results if x["completion_tokens"] is not None)
    usage_total_tokens = sum(x["total_tokens"] for x in ok_results if x["total_tokens"] is not None)

    has_full_usage = (
        len(ok_results) > 0 and
        all(x["prompt_tokens"] is not None for x in ok_results) and
        all(x["completion_tokens"] is not None for x in ok_results) and
        all(x["total_tokens"] is not None for x in ok_results)
    )

    # 如果 /metrics 可用，用 /metrics 做交叉校验；若 usage 不全，则回退到 /metrics
    metrics_prompt_delta = None
    metrics_generation_delta = None
    metrics_request_success_delta = None

    if server_before is not None and server_after is not None:
        if server_before["prompt_tokens"] is not None and server_after["prompt_tokens"] is not None:
            metrics_prompt_delta = server_after["prompt_tokens"] - server_before["prompt_tokens"]
        if server_before["generation_tokens"] is not None and server_after["generation_tokens"] is not None:
            metrics_generation_delta = server_after["generation_tokens"] - server_before["generation_tokens"]
        if server_before["request_success"] is not None and server_after["request_success"] is not None:
            metrics_request_success_delta = server_after["request_success"] - server_before["request_success"]

    if has_full_usage:
        total_input_tokens = usage_prompt_tokens
        total_generated_tokens = usage_completion_tokens
        total_tokens = usage_total_tokens
        token_source = "response.usage"
    elif metrics_prompt_delta is not None and metrics_generation_delta is not None:
        total_input_tokens = metrics_prompt_delta
        total_generated_tokens = metrics_generation_delta
        total_tokens = total_input_tokens + total_generated_tokens
        token_source = "/metrics"
    else:
        total_input_tokens = 0
        total_generated_tokens = 0
        total_tokens = 0
        token_source = "unavailable"

    successful_requests = len(ok_results)
    request_throughput = successful_requests / benchmark_duration if benchmark_duration > 0 else 0.0
    output_token_throughput = total_generated_tokens / benchmark_duration if benchmark_duration > 0 else 0.0
    total_token_throughput = total_tokens / benchmark_duration if benchmark_duration > 0 else 0.0

    print("\n============ en2lo Throughput Benchmark Result ============")
    print(f"Model:                                  {args.model_name}")
    print(f"Base URL:                               {args.base_url}")
    print(f"Input file:                             {args.input_file}")
    print(f"Total requests:                         {len(src_lines)}")
    print(f"Successful requests:                    {successful_requests}")
    print(f"Failed requests:                        {len(fail_results)}")
    print(f"Benchmark duration (s):                 {benchmark_duration:.4f}")
    print(f"Workers:                                {args.num_workers}")
    print(f"Token source:                           {token_source}")
    print(f"Total input tokens:                     {int(total_input_tokens)}")
    print(f"Total generated tokens:                 {int(total_generated_tokens)}")
    print(f"Total tokens:                           {int(total_tokens)}")
    print(f"Request throughput (req/s):             {request_throughput:.4f}")
    print(f"Output token throughput (tok/s):        {output_token_throughput:.4f}")
    print(f"Total token throughput (tok/s):         {total_token_throughput:.4f}")

    if latencies:
        print("--------------- Request Latency ----------------")
        print(f"Mean latency (ms):                      {statistics.mean(latencies) * 1000:.2f}")
        print(f"Median latency (ms):                    {statistics.median(latencies) * 1000:.2f}")
        print(f"P95 latency (ms):                       {percentile(latencies, 95) * 1000:.2f}")
        print(f"P99 latency (ms):                       {percentile(latencies, 99) * 1000:.2f}")

    if metrics_request_success_delta is not None:
        print("--------------- Server Counter Delta ------------")
        print(f"/metrics request_success delta:         {metrics_request_success_delta:.0f}")

    if has_full_usage and metrics_prompt_delta is not None and metrics_generation_delta is not None:
        print("--------------- Usage vs /metrics ---------------")
        print(f"usage prompt_tokens:                    {int(usage_prompt_tokens)}")
        print(f"metrics prompt_tokens delta:            {int(metrics_prompt_delta)}")
        print(f"usage completion_tokens:                {int(usage_completion_tokens)}")
        print(f"metrics generation_tokens delta:        {int(metrics_generation_delta)}")

    print("=================================================\n")

    if fail_results:
        print("Some requests failed. First 5 errors:")
        for item in fail_results[:5]:
            print(f"  - {item['error']}")

    if args.detail_jsonl:
        save_detail_jsonl(results, args.detail_jsonl)

    if args.save_translations:
        save_translations(results, args.save_translations)


if __name__ == "__main__":
    main()