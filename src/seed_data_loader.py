# src/seed_data_loader.py
"""
种子数据加载模块（适配新的采样策略）
"""

import json
import random
from typing import List, Dict, Any, Optional
from pathlib import Path
from collections import defaultdict

from .sampling_strategies import BaseParagraphSampler


class TopicSampler:
    """主题采样器"""
    
    def __init__(self, categories_file: str):
        """初始化主题采样器"""
        self.categories_file = categories_file
        self._categories: Optional[List[str]] = None
        self._usage_count: Dict[str, int] = defaultdict(int)
    
    def load_categories(self) -> List[str]:
        """加载主题列表"""
        if self._categories is None:
            with open(self.categories_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
                if isinstance(data, list):
                    self._categories = data
                elif isinstance(data, dict) and 'categories' in data:
                    self._categories = data['categories']
                else:
                    raise ValueError(
                        f"不支持的主题文件格式: {self.categories_file}"
                    )
        
        return self._categories
    
    def sample(self, strategy: str = "min_count") -> str:
        """采样一个主题"""
        categories = self.load_categories()
        
        if strategy == "random":
            topic = random.choice(categories)
        elif strategy == "min_count":
            min_count = min(
                self._usage_count.get(cat, 0) 
                for cat in categories
            )
            candidates = [
                cat for cat in categories 
                if self._usage_count.get(cat, 0) == min_count
            ]
            topic = random.choice(candidates)
        else:
            raise ValueError(f"不支持的采样策略: {strategy}")
        
        self._usage_count[topic] += 1
        return topic
    
    def get_usage_stats(self) -> Dict[str, int]:
        """获取使用统计"""
        return dict(self._usage_count)


class SentenceSampler:
    """句子采样器"""
    
    def __init__(self, sentences_file: str):
        """初始化句子采样器"""
        self.sentences_file = sentences_file
        self._sentences: Optional[List[str]] = None
    
    def load_sentences(self) -> List[str]:
        """加载句子列表"""
        if self._sentences is None:
            with open(self.sentences_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                self._sentences = [
                    line.strip() 
                    for line in lines 
                    if line.strip()
                ]
        
        return self._sentences
    
    def sample(self, n_samples: int) -> List[str]:
        """采样句子"""
        sentences = self.load_sentences()
        
        if len(sentences) < n_samples:
            raise ValueError(
                f"句子数量不足 (需要{n_samples}个，仅有{len(sentences)}个)"
            )
        
        return random.sample(sentences, n_samples)


class SeedDataManager:
    """种子数据管理器（使用策略模式）"""
    
    def __init__(
        self,
        categories_file: str,
        sentences_file: str,
        paragraph_sampler: BaseParagraphSampler
    ):
        """
        初始化种子数据管理器
        
        Args:
            categories_file: 主题文件路径
            sentences_file: 句子文件路径
            paragraph_sampler: 段落采样器实例
        """
        self.topic_sampler = TopicSampler(categories_file)
        self.sentence_sampler = SentenceSampler(sentences_file)
        self.paragraph_sampler = paragraph_sampler
    
    def get_all_stats(self) -> Dict[str, Any]:
        """获取所有统计信息"""
        return {
            "topic_usage": self.topic_sampler.get_usage_stats(),
            "paragraph_usage": self.paragraph_sampler.get_usage_stats()
        }