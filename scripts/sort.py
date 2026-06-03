import os
import json
import heapq
import argparse
import tempfile
from typing import Iterator, List, Tuple, Optional


def parse_args():
    parser = argparse.ArgumentParser(
        description="Externally sort multiple scored JSONL files by nll_score in ascending order."
    )
    parser.add_argument(
        "--input_jsonls",
        type=str,
        nargs="+",
        required=True,
        help="One or more input JSONL files, e.g. file1.jsonl file2.jsonl"
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        required=True,
        help="Path to the merged and sorted output JSONL file"
    )
    parser.add_argument(
        "--sort_key",
        type=str,
        default="nll_score",
        help="JSON field used for sorting (default: nll_score)"
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=50000,
        help="Number of lines per chunk before sorting and spilling to disk"
    )
    parser.add_argument(
        "--temp_dir",
        type=str,
        default=None,
        help="Directory for temporary chunk files (default: system temp dir)"
    )
    parser.add_argument(
        "--null_last",
        action="store_true",
        help="Put records with null/missing score at the end"
    )
    return parser.parse_args()


def safe_score(record: dict, sort_key: str, null_last: bool) -> float:
    value = record.get(sort_key, None)

    if value is None:
        return float("inf") if null_last else float("-inf")

    try:
        return float(value)
    except (TypeError, ValueError):
        return float("inf") if null_last else float("-inf")


def read_jsonl(path: str) -> Iterator[dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"JSON decode error in {path}, line {line_no}: {e}")


def write_chunk(records: List[dict], chunk_path: str):
    with open(chunk_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def split_and_sort_chunks_for_one_file(
    input_jsonl: str,
    sort_key: str,
    chunk_size: int,
    temp_dir: Optional[str],
    null_last: bool,
    file_tag: str,
) -> List[str]:
    chunk_files = []
    chunk = []
    chunk_idx = 0

    for record in read_jsonl(input_jsonl):
        chunk.append(record)

        if len(chunk) >= chunk_size:
            chunk.sort(key=lambda x: safe_score(x, sort_key, null_last))
            chunk_file = os.path.join(
                temp_dir if temp_dir else tempfile.gettempdir(),
                f"jsonl_sort_chunk_{os.getpid()}_{file_tag}_{chunk_idx}.jsonl"
            )
            write_chunk(chunk, chunk_file)
            chunk_files.append(chunk_file)
            chunk.clear()
            chunk_idx += 1

    if chunk:
        chunk.sort(key=lambda x: safe_score(x, sort_key, null_last))
        chunk_file = os.path.join(
            temp_dir if temp_dir else tempfile.gettempdir(),
            f"jsonl_sort_chunk_{os.getpid()}_{file_tag}_{chunk_idx}.jsonl"
        )
        write_chunk(chunk, chunk_file)
        chunk_files.append(chunk_file)

    return chunk_files


class ChunkIterator:
    """
    Yield (score, tie_breaker, record) from a sorted chunk file.
    """
    def __init__(self, path: str, sort_key: str, null_last: bool, chunk_id: int):
        self.path = path
        self.sort_key = sort_key
        self.null_last = null_last
        self.chunk_id = chunk_id
        self.file = open(path, "r", encoding="utf-8")
        self.counter = 0

    def __iter__(self):
        return self

    def __next__(self) -> Tuple[float, int, dict]:
        while True:
            line = self.file.readline()
            if not line:
                self.file.close()
                raise StopIteration
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            score = safe_score(record, self.sort_key, self.null_last)
            tie_breaker = self.chunk_id * 10**12 + self.counter
            self.counter += 1
            return (score, tie_breaker, record)


def merge_sorted_chunks(
    chunk_files: List[str],
    output_jsonl: str,
    sort_key: str,
    null_last: bool,
):
    iterators = [
        ChunkIterator(path, sort_key, null_last, idx)
        for idx, path in enumerate(chunk_files)
    ]

    with open(output_jsonl, "w", encoding="utf-8") as fout:
        for _, _, record in heapq.merge(*iterators):
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")


def cleanup_files(paths: List[str]):
    for path in paths:
        try:
            if os.path.exists(path):
                os.remove(path)
        except Exception as e:
            print(f"Warning: failed to remove temp file {path}: {e}")


def main():
    args = parse_args()

    os.makedirs(os.path.dirname(args.output_jsonl) or ".", exist_ok=True)
    if args.temp_dir:
        os.makedirs(args.temp_dir, exist_ok=True)

    all_chunk_files = []

    print("Step 1/2: splitting and sorting chunks from all input files...")
    for input_idx, input_path in enumerate(args.input_jsonls):
        print(f"  Processing input file {input_idx + 1}/{len(args.input_jsonls)}: {input_path}")
        chunk_files = split_and_sort_chunks_for_one_file(
            input_jsonl=input_path,
            sort_key=args.sort_key,
            chunk_size=args.chunk_size,
            temp_dir=args.temp_dir,
            null_last=args.null_last,
            file_tag=f"f{input_idx}",
        )
        print(f"    Created {len(chunk_files)} sorted chunk files from {input_path}")
        all_chunk_files.extend(chunk_files)

    print(f"Total chunk files: {len(all_chunk_files)}")

    print("Step 2/2: merging all sorted chunks...")
    try:
        merge_sorted_chunks(
            chunk_files=all_chunk_files,
            output_jsonl=args.output_jsonl,
            sort_key=args.sort_key,
            null_last=args.null_last,
        )
    finally:
        cleanup_files(all_chunk_files)

    print(f"Done. Sorted merged file saved to: {args.output_jsonl}")


if __name__ == "__main__":
    main()