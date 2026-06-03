# src/sampling_strategies.py
"""
段落采样策略模块

实现消融实验1的两种采样策略
"""

import json
import random
from abc import ABC, abstractmethod
from typing import List, Dict, Optional
from pathlib import Path
from collections import defaultdict


class BaseParagraphSampler(ABC):
    """段落采样器抽象基类"""
    
    def __init__(self):
        self._paragraphs_cache: Dict[str, List[str]] = {}
        self._usage_count: Dict[str, int] = defaultdict(int)
    
    def _load_paragraphs(self, file_path: str) -> List[str]:
        """从JSONL文件加载段落"""
        if file_path not in self._paragraphs_cache:
            paragraphs = []
            
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    
                    try:
                        data = json.loads(line)
                        if 'context' in data and data['context'].strip():
                            paragraphs.append(data['context'].strip())
                    except json.JSONDecodeError:
                        continue
            
            self._paragraphs_cache[file_path] = paragraphs
        
        return self._paragraphs_cache[file_path]
    
    @abstractmethod
    def sample(self, n_samples: int) -> List[str]:
        """
        采样段落
        
        Args:
            n_samples: 采样数量
            
        Returns:
            段落文本列表
        """
        pass
    
    @abstractmethod
    def sample_with_metadata(self, n_samples: int) -> List[Dict[str, str]]:
        """
        采样段落（带元数据）
        
        Args:
            n_samples: 采样数量
            
        Returns:
            包含元数据的段落列表
        """
        pass
    
    def get_usage_stats(self) -> Dict[str, int]:
        """获取使用统计"""
        return dict(self._usage_count)


class RandomParagraphSampler(BaseParagraphSampler):
    """
    随机采样策略（消融实验1的基线）
    
    从多个语言文件中随机采样，不考虑语言关系
    """
    
    def __init__(
        self,
        file_paths: List[str],
        file_weights: Optional[Dict[str, float]] = None
    ):
        """
        初始化随机采样器
        
        Args:
            file_paths: 所有语言文件路径列表
            file_weights: 各文件权重（可选）
        """
        super().__init__()
        self.file_paths = file_paths
        
        # 处理权重
        if file_weights:
            self.file_weights = file_weights
        else:
            # 均等权重
            weight = 1.0 / len(file_paths)
            self.file_weights = {path: weight for path in file_paths}
    
    def _select_files_for_sampling(self, n_samples: int) -> Dict[str, int]:
        """
        根据权重分配各文件应采样的数量
        
        Args:
            n_samples: 总采样数
            
        Returns:
            文件路径到采样数的映射
        """
        file_samples = {}
        remaining = n_samples
        
        file_list = list(self.file_paths)
        
        # 前n-1个文件按权重分配
        for file_path in file_list[:-1]:
            weight = self.file_weights.get(file_path, 0)
            count = round(n_samples * weight)
            file_samples[file_path] = count
            remaining -= count
        
        # 最后一个文件使用剩余数量
        file_samples[file_list[-1]] = remaining
        
        return file_samples
    
    def sample(self, n_samples: int) -> List[str]:
        """采样段落（仅返回文本）"""
        file_samples = self._select_files_for_sampling(n_samples)
        
        all_samples = []
        for file_path, count in file_samples.items():
            if count > 0:
                paragraphs = self._load_paragraphs(file_path)
                
                if len(paragraphs) < count:
                    raise ValueError(
                        f"文件 {file_path} 的段落数不足 "
                        f"(需要{count}个，仅有{len(paragraphs)}个)"
                    )
                
                sampled = random.sample(paragraphs, count)
                all_samples.extend(sampled)
                
                # 更新统计（使用文件路径作为key）
                self._usage_count[file_path] += count
        
        # 打乱顺序
        random.shuffle(all_samples)
        
        return all_samples
    
    def sample_with_metadata(self, n_samples: int) -> List[Dict[str, str]]:
        """采样段落（带元数据）"""
        file_samples = self._select_files_for_sampling(n_samples)
        
        all_samples = []
        for file_path, count in file_samples.items():
            if count > 0:
                paragraphs = self._load_paragraphs(file_path)
                
                if len(paragraphs) < count:
                    raise ValueError(
                        f"文件 {file_path} 的段落数不足 "
                        f"(需要{count}个，仅有{len(paragraphs)}个)"
                    )
                
                sampled = random.sample(paragraphs, count)
                all_samples.extend([
                    {
                        'text': p,
                        'source_file': file_path,
                        'strategy': 'random'
                    }
                    for p in sampled
                ])
                
                self._usage_count[file_path] += count
        
        random.shuffle(all_samples)
        
        return all_samples


class LayeredParagraphSampler(BaseParagraphSampler):
    """
    分层采样策略（消融实验1的实验组）
    
    基于语言关系进行分层采样
    """
    
    def __init__(
        self,
        language_paths: Dict[str, str],
        layers: Dict[str, List[str]],
        sampling_ratio: Dict[str, float],
        layer_weights: Optional[Dict[str, Dict[str, float]]] = None
    ):
        """
        初始化分层采样器
        
        Args:
            language_paths: 语言代码到文件路径的映射
            layers: 语言分层配置
            sampling_ratio: 各层采样比例
            layer_weights: 层内语言权重配置
        """
        super().__init__()
        self.language_paths = language_paths
        self.layers = layers
        self.sampling_ratio = sampling_ratio
        self.layer_weights = layer_weights or {}
    
    def _calculate_layer_samples(self, n_samples: int) -> Dict[str, int]:
        """计算各层应采样的数量"""
        layer_samples = {}
        remaining = n_samples
        
        layers_list = list(self.sampling_ratio.keys())
        
        # 前n-1层按比例分配
        for layer in layers_list[:-1]:
            count = round(n_samples * self.sampling_ratio[layer])
            layer_samples[layer] = count
            remaining -= count
        
        # 最后一层使用剩余数量
        layer_samples[layers_list[-1]] = remaining
        
        return layer_samples
    
    def _sample_from_layer(
        self,
        layer: str,
        n_samples: int
    ) -> List[Dict[str, str]]:
        """从指定层采样段落"""
        if layer not in self.layers:
            raise ValueError(f"未知的层: {layer}")
        
        langs = self.layers[layer]
        
        # 单语言层：直接采样
        if len(langs) == 1:
            lang = langs[0]
            file_path = self.language_paths[lang]
            paragraphs = self._load_paragraphs(file_path)
            
            if len(paragraphs) < n_samples:
                raise ValueError(
                    f"语言 {lang} 的段落数不足 "
                    f"(需要{n_samples}个，仅有{len(paragraphs)}个)"
                )
            
            sampled = random.sample(paragraphs, n_samples)
            self._usage_count[lang] += n_samples
            
            return [
                {
                    'text': p,
                    'lang': lang,
                    'layer': layer,
                    'strategy': 'layered'
                }
                for p in sampled
            ]
        
        # 多语言层：按权重分配
        weights_key = f"{layer}_lang_weights"
        weights = self.layer_weights.get(weights_key, {})
        
        # 无权重配置时均分
        if not weights:
            weights = {lang: 1.0 / len(langs) for lang in langs}
        
        # 按权重分配采样数
        lang_samples = {}
        remaining = n_samples
        
        for lang in langs[:-1]:
            count = round(n_samples * weights.get(lang, 0))
            lang_samples[lang] = count
            remaining -= count
        
        lang_samples[langs[-1]] = remaining
        
        # 从各语言采样
        results = []
        for lang, count in lang_samples.items():
            if count > 0:
                file_path = self.language_paths[lang]
                paragraphs = self._load_paragraphs(file_path)
                
                if len(paragraphs) < count:
                    raise ValueError(
                        f"语言 {lang} 的段落数不足 "
                        f"(需要{count}个，仅有{len(paragraphs)}个)"
                    )
                
                sampled = random.sample(paragraphs, count)
                results.extend([
                    {
                        'text': p,
                        'lang': lang,
                        'layer': layer,
                        'strategy': 'layered'
                    }
                    for p in sampled
                ])
                
                self._usage_count[lang] += count
        
        return results
    
    def sample(self, n_samples: int) -> List[str]:
        """采样段落（仅返回文本）"""
        layer_samples = self._calculate_layer_samples(n_samples)
        
        all_samples = []
        for layer, count in layer_samples.items():
            if count > 0:
                layer_results = self._sample_from_layer(layer, count)
                all_samples.extend(layer_results)
        
        random.shuffle(all_samples)
        
        return [s['text'] for s in all_samples]
    
    def sample_with_metadata(self, n_samples: int) -> List[Dict[str, str]]:
        """采样段落（带元数据）"""
        layer_samples = self._calculate_layer_samples(n_samples)
        
        all_samples = []
        for layer, count in layer_samples.items():
            if count > 0:
                layer_results = self._sample_from_layer(layer, count)
                all_samples.extend(layer_results)
        
        random.shuffle(all_samples)
        
        return all_samples


class ParagraphSamplerFactory:
    """段落采样器工厂"""
    
    @staticmethod
    def create_sampler(
        strategy: str,
        **kwargs
    ) -> BaseParagraphSampler:
        """
        创建段落采样器
        
        Args:
            strategy: 采样策略（"random"或"layered"）
            **kwargs: 策略特定参数
            
        Returns:
            段落采样器实例
            
        Raises:
            ValueError: 不支持的策略类型
        """
        if strategy == "random":
            return RandomParagraphSampler(**kwargs)
        elif strategy == "layered":
            return LayeredParagraphSampler(**kwargs)
        else:
            raise ValueError(f"不支持的采样策略: {strategy}")