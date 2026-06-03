# client.py
import requests
import argparse
from typing import List, Tuple
import time
from pathlib import Path

class SimilarityClient:
    def __init__(self, backend_url: str = "http://localhost:5000"):
        self.backend_url = backend_url
        
    def check_health(self) -> bool:
        """检查后端服务是否正常"""
        try:
            response = requests.get(f"{self.backend_url}/health", timeout=5)
            if response.status_code == 200:
                print("✓ 后端服务运行正常")
                return True
            else:
                print("✗ 后端服务异常")
                return False
        except Exception as e:
            print(f"✗ 无法连接到后端服务: {e}")
            return False
    
    def read_parallel_files(self, file1_path: str, file2_path: str) -> Tuple[List[str], List[str]]:
        """读取两个平行语料文件"""
        try:
            with open(file1_path, 'r', encoding='utf-8') as f1:
                texts1 = [line.strip() for line in f1.readlines() if line.strip()]
            
            with open(file2_path, 'r', encoding='utf-8') as f2:
                texts2 = [line.strip() for line in f2.readlines() if line.strip()]
            
            if len(texts1) != len(texts2):
                print(f"警告: 两个文件行数不一致! 文件1: {len(texts1)}行, 文件2: {len(texts2)}行")
                min_len = min(len(texts1), len(texts2))
                texts1 = texts1[:min_len]
                texts2 = texts2[:min_len]
                print(f"将只处理前 {min_len} 行")
            
            print(f"成功读取 {len(texts1)} 对平行语料")
            return texts1, texts2
        
        except FileNotFoundError as e:
            print(f"错误: 文件未找到 - {e}")
            raise
        except Exception as e:
            print(f"错误: 读取文件时出错 - {e}")
            raise
    
    def compute_similarity_single(self, text1: str, text2: str) -> float:
        """计算单对文本的相似度"""
        try:
            response = requests.post(
                f"{self.backend_url}/compute_similarity",
                json={"text1": text1, "text2": text2},
                timeout=30
            )
            
            if response.status_code == 200:
                return response.json()["similarity"]
            else:
                print(f"错误: {response.json().get('error', '未知错误')}")
                return None
        
        except Exception as e:
            print(f"请求出错: {e}")
            return None
    
    def compute_similarity_batch(self, texts1: List[str], texts2: List[str], batch_size: int = 100) -> dict:
        """批量计算相似度（分批处理）"""
        all_similarities = []
        total_pairs = len(texts1)
        
        print(f"\n开始批量计算相似度...")
        print(f"总共 {total_pairs} 对文本，批次大小: {batch_size}")
        
        for i in range(0, total_pairs, batch_size):
            batch_texts1 = texts1[i:i+batch_size]
            batch_texts2 = texts2[i:i+batch_size]
            
            try:
                response = requests.post(
                    f"{self.backend_url}/batch_compute_similarity",
                    json={"texts1": batch_texts1, "texts2": batch_texts2},
                    timeout=120
                )
                
                if response.status_code == 200:
                    result = response.json()
                    all_similarities.extend(result["similarities"])
                    
                    # 显示进度
                    progress = min(i + batch_size, total_pairs)
                    percentage = (progress / total_pairs) * 100
                    print(f"进度: {progress}/{total_pairs} ({percentage:.1f}%) - 当前批次平均相似度: {result['average']:.4f}")
                else:
                    print(f"批次 {i//batch_size + 1} 出错: {response.json().get('error', '未知错误')}")
                    return None
            
            except Exception as e:
                print(f"批次 {i//batch_size + 1} 请求出错: {e}")
                return None
        
        # 计算总体统计
        average_similarity = sum(all_similarities) / len(all_similarities)
        max_similarity = max(all_similarities)
        min_similarity = min(all_similarities)
        
        return {
            "similarities": all_similarities,
            "average": average_similarity,
            "max": max_similarity,
            "min": min_similarity,
            "count": len(all_similarities)
        }
    
    def compute_file_similarity(self, file1_path: str, file2_path: str, 
                               batch_size: int = 100, use_batch_api: bool = True):
        """计算两个文件的相似度"""
        print(f"\n{'='*60}")
        print(f"跨语言相似度计算")
        print(f"{'='*60}")
        
        # 检查服务状态
        if not self.check_health():
            return
        
        # 读取文件
        print(f"\n读取文件:")
        print(f"  文件1: {file1_path}")
        print(f"  文件2: {file2_path}")
        texts1, texts2 = self.read_parallel_files(file1_path, file2_path)
        
        start_time = time.time()
        
        if use_batch_api:
            # 使用批量API（推荐）
            result = self.compute_similarity_batch(texts1, texts2, batch_size)
        else:
            # 逐句调用（不推荐，速度慢）
            print(f"\n使用逐句模式计算相似度...")
            similarities = []
            for idx, (text1, text2) in enumerate(zip(texts1, texts2), 1):
                sim = self.compute_similarity_single(text1, text2)
                if sim is not None:
                    similarities.append(sim)
                    if idx % 10 == 0:
                        print(f"进度: {idx}/{len(texts1)} ({idx/len(texts1)*100:.1f}%)")
                else:
                    print(f"第 {idx} 对文本计算失败")
            
            result = {
                "similarities": similarities,
                "average": sum(similarities) / len(similarities) if similarities else 0,
                "max": max(similarities) if similarities else 0,
                "min": min(similarities) if similarities else 0,
                "count": len(similarities)
            }
        
        elapsed_time = time.time() - start_time
        
        # 输出结果
        if result:
            print(f"\n{'='*60}")
            print(f"计算结果:")
            print(f"{'='*60}")
            print(f"总对数: {result['count']}")
            print(f"平均相似度: {result['average']:.6f}")
            print(f"最高相似度: {result['max']:.6f}")
            print(f"最低相似度: {result['min']:.6f}")
            print(f"耗时: {elapsed_time:.2f} 秒")
            print(f"{'='*60}\n")
            
            # 保存详细结果到文件（可选）
            output_file = f"similarity_results_{Path(file1_path).stem}_{Path(file2_path).stem}.txt"
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(f"文件1: {file1_path}\n")
                f.write(f"文件2: {file2_path}\n")
                f.write(f"总对数: {result['count']}\n")
                f.write(f"平均相似度: {result['average']:.6f}\n")
                f.write(f"最高相似度: {result['max']:.6f}\n")
                f.write(f"最低相似度: {result['min']:.6f}\n")
                f.write(f"耗时: {elapsed_time:.2f} 秒\n")
                f.write(f"\n逐句相似度:\n")
                for idx, sim in enumerate(result['similarities'], 1):
                    f.write(f"第 {idx} 对: {sim:.6f}\n")
            
            print(f"详细结果已保存到: {output_file}")

def main():
    parser = argparse.ArgumentParser(description='计算平行语料的跨语言相似度')
    parser.add_argument('file1', type=str, help='第一个语言的txt文件路径')
    parser.add_argument('file2', type=str, help='第二个语言的txt文件路径')
    parser.add_argument('--backend-url', type=str, default='http://localhost:5000',
                       help='后端服务地址 (默认: http://localhost:5000)')
    parser.add_argument('--batch-size', type=int, default=100,
                       help='批处理大小 (默认: 100)')
    parser.add_argument('--no-batch', action='store_true',
                       help='使用逐句模式而非批量API（不推荐）')
    
    args = parser.parse_args()
    
    client = SimilarityClient(backend_url=args.backend_url)
    client.compute_file_similarity(
        args.file1, 
        args.file2, 
        batch_size=args.batch_size,
        use_batch_api=not args.no_batch
    )

if __name__ == '__main__':
    main()