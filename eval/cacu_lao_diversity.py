#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Semantic Diversity Calculator for JSON array files

Input format:
[
  {
    "instruction": "...",
    "input": "",
    "output": "Lao target sentence"
  },
  ...
]

Usage:
    python lao_diversity_json.py real_20k.json --field output
    python lao_diversity_json.py synthetic_20k.json --field output

Main metrics:
    GD: Global Dispersion, higher means broader semantic coverage.
    kNN-Sim: average k-nearest-neighbor similarity, lower means less local redundancy.
"""

import json
import argparse
import warnings
from pathlib import Path
from typing import List, Dict

import numpy as np

warnings.filterwarnings("ignore")


def load_model(model_path: str):
    """Load LaBSE or other sentence-transformers model from local path or HuggingFace name."""
    from sentence_transformers import SentenceTransformer

    print(f"Loading embedding model: {model_path}")
    model = SentenceTransformer(model_path)
    return model


def load_json_texts(
    file_path: str,
    field: str = "output",
    max_samples: int = None
) -> List[str]:
    """
    Load texts from JSON array file.

    Expected format:
    [
      {"instruction": "...", "input": "", "output": "..."},
      ...
    ]
    """
    file_path = Path(file_path)

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("输入文件应为 JSON 数组格式，即最外层应为 list。")

    texts = []
    missing_count = 0
    empty_count = 0

    for item in data:
        if max_samples is not None and len(texts) >= max_samples:
            break

        if not isinstance(item, dict):
            continue

        if field not in item:
            missing_count += 1
            continue

        text = str(item.get(field, "")).strip()

        if not text:
            empty_count += 1
            continue

        texts.append(text)

    print(f"Loaded {len(texts)} valid texts from {file_path}")
    print(f"Missing field count: {missing_count}")
    print(f"Empty text count: {empty_count}")

    return texts


def compute_embeddings(
    texts: List[str],
    model,
    batch_size: int = 32
) -> np.ndarray:
    """Compute L2-normalized sentence embeddings."""
    print(f"Computing embeddings for {len(texts)} texts...")

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings.astype(np.float32)


def compute_global_dispersion(
    embeddings: np.ndarray,
    sample_size: int = 10000,
    seed: int = 42
) -> Dict:
    """
    Compute Global Dispersion, GD.

    GD is the average pairwise cosine distance:
        GD = mean(1 - cosine_similarity)

    Higher GD indicates broader semantic coverage.
    """
    n = len(embeddings)

    if n < 2:
        raise ValueError("至少需要 2 条文本才能计算 GD。")

    rng = np.random.default_rng(seed)

    if n <= sample_size:
        print(f"Computing all pairwise distances for {n} samples...")
        sampled_embs = embeddings
    else:
        print(f"Sampling {sample_size} samples from {n} for GD computation...")
        indices = rng.choice(n, size=sample_size, replace=False)
        sampled_embs = embeddings[indices]

    similarity_matrix = sampled_embs @ sampled_embs.T

    mask = np.triu(
        np.ones_like(similarity_matrix, dtype=bool),
        k=1
    )

    pairwise_similarities = similarity_matrix[mask]
    pairwise_distances = 1.0 - pairwise_similarities

    gd = float(np.mean(pairwise_distances))
    gd_std = float(np.std(pairwise_distances))

    return {
        "global_dispersion": gd,
        "global_dispersion_std": gd_std,
        "n_pairs_computed": int(len(pairwise_distances))
    }


def compute_knn_similarity(
    embeddings: np.ndarray,
    k: int = 20
) -> Dict:
    """
    Compute kNN-Sim.

    kNN-Sim is the average cosine similarity between each sample
    and its k nearest neighbors.

    Lower kNN-Sim indicates lower local redundancy.
    """
    try:
        import faiss
    except ImportError:
        raise ImportError(
            "FAISS is required. Install it with: pip install faiss-cpu"
        )

    n, d = embeddings.shape

    if n < 2:
        raise ValueError("至少需要 2 条文本才能计算 kNN-Sim。")

    k = min(k, n - 1)

    print(f"Computing {k}-NN similarity for {n} samples using FAISS...")

    index = faiss.IndexFlatIP(d)
    index.add(embeddings.astype(np.float32))

    similarities, _ = index.search(
        embeddings.astype(np.float32),
        k + 1
    )

    # The first neighbor is the sentence itself, so remove it.
    knn_similarities = similarities[:, 1:]

    avg_knn_sim_per_sample = np.mean(knn_similarities, axis=1)

    knn_sim = float(np.mean(avg_knn_sim_per_sample))
    knn_sim_std = float(np.std(avg_knn_sim_per_sample))

    return {
        "knn_similarity": knn_sim,
        "knn_similarity_std": knn_sim_std,
        "k": int(k)
    }


def analyze_diversity(
    input_file: str,
    field: str = "output",
    model_path: str = "/home/xuhaojie/jupyterlab/models/LaBSE",
    k: int = 20,
    sample_size: int = 10000,
    max_samples: int = None,
    batch_size: int = 32,
    seed: int = 42
) -> Dict:
    print("=" * 70)
    print("Lao Target-Side Semantic Diversity Analysis")
    print("=" * 70)

    texts = load_json_texts(
        file_path=input_file,
        field=field,
        max_samples=max_samples
    )

    if len(texts) == 0:
        raise ValueError("未读取到有效文本，请检查字段名或输入文件格式。")

    model = load_model(model_path)

    embeddings = compute_embeddings(
        texts=texts,
        model=model,
        batch_size=batch_size
    )

    global_metrics = compute_global_dispersion(
        embeddings=embeddings,
        sample_size=sample_size,
        seed=seed
    )

    local_metrics = compute_knn_similarity(
        embeddings=embeddings,
        k=k
    )

    results = {
        "input_file": str(input_file),
        "field": field,
        "n_samples": len(texts),
        "model_path": model_path,
        **global_metrics,
        **local_metrics
    }

    return results


def print_results(results: Dict):
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)

    print(f"Input file: {results['input_file']}")
    print(f"Field: {results['field']}")
    print(f"Samples: {results['n_samples']}")
    print(f"Model: {results['model_path']}")

    print("\nSemantic Diversity Metrics:")
    print(f"  GD / Global Dispersion: {results['global_dispersion']:.6f}  ↑")
    print(f"  GD Std:                {results['global_dispersion_std']:.6f}")
    print(f"  kNN-Sim:               {results['knn_similarity']:.6f}  ↓")
    print(f"  kNN-Sim Std:           {results['knn_similarity_std']:.6f}")
    print(f"  k:                     {results['k']}")
    print(f"  Pairwise pairs for GD: {results['n_pairs_computed']}")

    print("=" * 70)


def export_results(results: Dict, output_path: str):
    output_path = Path(output_path)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Calculate GD and kNN-Sim for Lao target-side texts in JSON array file."
    )

    parser.add_argument(
        "input_file",
        type=str,
        help="Path to input JSON file"
    )

    parser.add_argument(
        "--field",
        type=str,
        default="output",
        help="Text field to analyze. Default: output"
    )

    parser.add_argument(
        "--model-path",
        type=str,
        default="/home/xuhaojie/jupyterlab/models/LaBSE",
        help="Path or HuggingFace name of sentence-transformers model. Default: local LaBSE path"
    )

    parser.add_argument(
        "--k",
        type=int,
        default=20,
        help="Number of nearest neighbors for kNN-Sim. Default: 20"
    )

    parser.add_argument(
        "--sample-size",
        type=int,
        default=10000,
        help="Sample size for GD pairwise distance computation. Default: 10000"
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples to load. Default: load all"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for embedding computation. Default: 32"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for GD sampling. Default: 42"
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON path. Default: input_file.diversity.json"
    )

    args = parser.parse_args()

    if args.output is None:
        input_path = Path(args.input_file)
        args.output = str(input_path.with_suffix("")) + ".diversity.json"

    results = analyze_diversity(
        input_file=args.input_file,
        field=args.field,
        model_path=args.model_path,
        k=args.k,
        sample_size=args.sample_size,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        seed=args.seed
    )

    print_results(results)
    export_results(results, args.output)


if __name__ == "__main__":
    main()