#!/usr/bin/env python3
"""
Semantic Diversity Calculator for JSONL files

Usage:
    python diversity_calculator.py input.jsonl --model labse --k 20 --sample-size 10000

Output:
    A dictionary containing all metrics for the paper table
"""

import json
import argparse
import numpy as np
from typing import List, Dict
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# === Embedding Model ===
def load_model(model_name: str = 'labse'):
    """Load sentence embedding model"""
    if model_name == 'labse':
        from sentence_transformers import SentenceTransformer
        print(f"Loading LaBSE model...")
        model = SentenceTransformer('/home/xuhaojie/jupyterlab/models/LaBSE')
        return model
    elif model_name == 'multilingual-e5':
        from sentence_transformers import SentenceTransformer
        print(f"Loading multilingual-e5-large model...")
        model = SentenceTransformer('intfloat/multilingual-e5-large')
        return model
    else:
        raise ValueError(f"Unknown model: {model_name}")


def load_jsonl(file_path: str, max_samples: int = None) -> List[str]:
    """Load texts from JSONL file"""
    texts = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            try:
                data = json.loads(line.strip())
                text = data.get('text', '').strip()
                if text:  # Skip empty texts
                    texts.append(text)
            except json.JSONDecodeError:
                print(f"Warning: Skipping invalid JSON at line {i+1}")
                continue
    
    print(f"Loaded {len(texts)} texts from {file_path}")
    return texts


def compute_embeddings(texts: List[str], model, batch_size: int = 32) -> np.ndarray:
    """Compute normalized embeddings"""
    print(f"Computing embeddings for {len(texts)} texts...")
    
    # Encode with progress bar
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True  # L2 normalization
    )
    
    return embeddings


def compute_global_dispersion(embeddings: np.ndarray, sample_size: int = 10000) -> Dict:
    """
    Compute Global Dispersion (average pairwise cosine distance)
    
    For large datasets, we sample pairs to make it tractable
    """
    n = len(embeddings)
    
    if n <= sample_size:
        # Small dataset: compute all pairs
        print(f"Computing all pairwise distances ({n} samples)...")
        indices = np.arange(n)
    else:
        # Large dataset: sample
        print(f"Sampling {sample_size} samples from {n} for pairwise distance...")
        indices = np.random.choice(n, size=sample_size, replace=False)
    
    sampled_embs = embeddings[indices]
    
    # Compute cosine similarity matrix
    # sim[i,j] = emb[i] · emb[j] (already normalized)
    similarity_matrix = sampled_embs @ sampled_embs.T
    
    # Extract upper triangle (excluding diagonal)
    mask = np.triu(np.ones_like(similarity_matrix, dtype=bool), k=1)
    pairwise_similarities = similarity_matrix[mask]
    
    # Convert to distance
    pairwise_distances = 1 - pairwise_similarities
    
    avg_distance = float(np.mean(pairwise_distances))
    std_distance = float(np.std(pairwise_distances))
    
    # 95% confidence interval (bootstrap estimate)
    # For large samples, we can use normal approximation
    n_pairs = len(pairwise_distances)
    se = std_distance / np.sqrt(n_pairs)
    ci_lower = avg_distance - 1.96 * se
    ci_upper = avg_distance + 1.96 * se
    
    return {
        'global_dispersion': avg_distance,
        'global_dispersion_std': std_distance,
        'global_dispersion_ci': (ci_lower, ci_upper),
        'n_pairs_computed': n_pairs
    }


def compute_local_diversity(embeddings: np.ndarray, k: int = 20) -> Dict:
    """
    Compute Local Diversity using k-NN
    
    Uses FAISS for efficient nearest neighbor search
    """
    try:
        import faiss
    except ImportError:
        raise ImportError(
            "FAISS is required for efficient kNN search. "
            "Install with: pip install faiss-cpu  (or faiss-gpu)"
        )
    
    n, d = embeddings.shape
    print(f"Computing {k}-NN similarities for {n} samples using FAISS...")
    
    # Build FAISS index (cosine similarity = inner product for normalized vectors)
    index = faiss.IndexFlatIP(d)  # Inner Product
    index.add(embeddings.astype(np.float32))
    
    # Search for k+1 neighbors (including self)
    similarities, indices = index.search(embeddings.astype(np.float32), k + 1)
    
    # Exclude self (first neighbor is always the point itself)
    knn_similarities = similarities[:, 1:]  # shape: (n, k)
    
    # Average similarity to k nearest neighbors for each point
    avg_knn_sim_per_point = np.mean(knn_similarities, axis=1)
    
    # Overall average
    avg_knn_similarity = float(np.mean(avg_knn_sim_per_point))
    std_knn_similarity = float(np.std(avg_knn_sim_per_point))
    
    # Local diversity = 1 - redundancy
    local_diversity = 1 - avg_knn_similarity
    
    return {
        'knn_similarity': avg_knn_similarity,
        'knn_similarity_std': std_knn_similarity,
        'local_diversity': local_diversity,
        'k': k
    }


def compute_diversity_score(global_disp: float, local_div: float, 
                           all_global_disp: List[float] = None,
                           all_local_div: List[float] = None) -> float:
    """
    Compute composite diversity score
    
    If all_* arrays are provided, use percentile-based normalization
    Otherwise, return raw composite (not recommended for single-language analysis)
    """
    if all_global_disp is not None and all_local_div is not None:
        # Percentile-based score
        from scipy.stats import percentileofscore
        
        pct_global = percentileofscore(all_global_disp, global_disp) / 100
        pct_local = percentileofscore(all_local_div, local_div) / 100
        
        score = 0.5 * pct_global + 0.5 * pct_local
        return float(score)
    else:
        # Simple average (for single language, not very meaningful)
        # You should run multiple languages and then compute scores
        return None


def compute_basic_stats(texts: List[str]) -> Dict:
    """Compute basic statistics about the texts"""
    lengths = [len(text.split()) for text in texts]
    
    return {
        'n_samples': len(texts),
        'avg_length': float(np.mean(lengths)),
        'std_length': float(np.std(lengths)),
        'median_length': float(np.median(lengths)),
    }


def analyze_diversity(
    jsonl_path: str,
    model_name: str = 'labse',
    k: int = 20,
    sample_size: int = 10000,
    max_samples: int = None,
    batch_size: int = 32
) -> Dict:
    """
    Main function to analyze semantic diversity
    
    Args:
        jsonl_path: Path to input JSONL file
        model_name: Embedding model ('labse' or 'multilingual-e5')
        k: Number of nearest neighbors for local diversity
        sample_size: Number of samples for pairwise distance computation
        max_samples: Maximum samples to load (None = load all)
        batch_size: Batch size for embedding computation
    
    Returns:
        Dictionary containing all metrics
    """
    print("=" * 60)
    print("Semantic Diversity Analysis")
    print("=" * 60)
    
    # 1. Load data
    texts = load_jsonl(jsonl_path, max_samples=max_samples)
    if len(texts) == 0:
        raise ValueError("No valid texts found in JSONL file")
    
    # 2. Compute basic stats
    basic_stats = compute_basic_stats(texts)
    print(f"\nBasic Statistics:")
    print(f"  Samples: {basic_stats['n_samples']:,}")
    print(f"  Avg length: {basic_stats['avg_length']:.1f} words")
    
    # 3. Load model and compute embeddings
    model = load_model(model_name)
    embeddings = compute_embeddings(texts, model, batch_size=batch_size)
    
    # 4. Compute global dispersion
    global_metrics = compute_global_dispersion(embeddings, sample_size=sample_size)
    print(f"\nGlobal Dispersion: {global_metrics['global_dispersion']:.4f}")
    print(f"  (95% CI: [{global_metrics['global_dispersion_ci'][0]:.4f}, "
          f"{global_metrics['global_dispersion_ci'][1]:.4f}])")
    
    # 5. Compute local diversity
    local_metrics = compute_local_diversity(embeddings, k=k)
    print(f"\nLocal Diversity: {local_metrics['local_diversity']:.4f}")
    print(f"  (kNN similarity: {local_metrics['knn_similarity']:.4f})")
    
    # 6. Combine all metrics
    results = {
        **basic_stats,
        **global_metrics,
        **local_metrics,
        'diversity_score': None,  # Need multiple languages to compute
        'model': model_name,
    }
    
    return results


def print_results_table(results: Dict):
    """Print results in a nice table format"""
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    
    print(f"\n{'Metric':<30} {'Value':<15} {'Note'}")
    print("-" * 60)
    
    # Basic stats
    print(f"{'Samples (N)':<30} {results['n_samples']:>15,}")
    print(f"{'Avg Length (words)':<30} {results['avg_length']:>15.1f}")
    print(f"{'Median Length (words)':<30} {results['median_length']:>15.1f}")
    
    print()
    
    # Global metrics
    print(f"{'Global Dispersion (D)':<30} {results['global_dispersion']:>15.4f} {'↑ Higher = Better'}")
    print(f"{'  Std Dev':<30} {results['global_dispersion_std']:>15.4f}")
    ci_low, ci_high = results['global_dispersion_ci']
    print(f"{'  95% CI':<30} {'[' + f'{ci_low:.4f}, {ci_high:.4f}' + ']':>15}")
    
    print()
    
    # Local metrics
    print(f"{'Local Diversity (1-R)':<30} {results['local_diversity']:>15.4f} {'↑ Higher = Better'}")
    print(f"{'kNN Similarity (R)':<30} {results['knn_similarity']:>15.4f} {'↓ Lower = Better'}")
    print(f"{'  k neighbors':<30} {results['k']:>15}")
    
    print()
    
    # Diversity score
    if results['diversity_score'] is not None:
        print(f"{'Diversity Score':<30} {results['diversity_score']:>15.4f} {'[0-1] ↑ Better'}")
    else:
        print(f"{'Diversity Score':<30} {'N/A':>15} {'Need multi-lang'}")
    
    print("\n" + "=" * 60)


def export_to_json(results: Dict, output_path: str):
    """Export results to JSON file"""
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults exported to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Calculate semantic diversity metrics for JSONL file'
    )
    parser.add_argument(
        'input_file',
        type=str,
        help='Path to input JSONL file (each line: {"text": "..."})'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='labse',
        choices=['labse', 'multilingual-e5'],
        help='Embedding model to use (default: labse)'
    )
    parser.add_argument(
        '--k',
        type=int,
        default=20,
        help='Number of nearest neighbors for local diversity (default: 20)'
    )
    parser.add_argument(
        '--sample-size',
        type=int,
        default=10000,
        help='Sample size for pairwise distance computation (default: 10000)'
    )
    parser.add_argument(
        '--max-samples',
        type=int,
        default=None,
        help='Maximum samples to load from file (default: None, load all)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size for embedding computation (default: 32)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output JSON file path (default: input_file.metrics.json)'
    )
    
    args = parser.parse_args()
    
    # Set output path
    if args.output is None:
        input_path = Path(args.input_file)
        args.output = input_path.with_suffix('').with_suffix('.metrics.json')
    
    # Run analysis
    results = analyze_diversity(
        jsonl_path=args.input_file,
        model_name=args.model,
        k=args.k,
        sample_size=args.sample_size,
        max_samples=args.max_samples,
        batch_size=args.batch_size
    )
    
    # Print results
    print_results_table(results)
    
    # Export to JSON
    export_to_json(results, args.output)


if __name__ == '__main__':
    main()

# python diversity_calcu.py your_data.jsonl
