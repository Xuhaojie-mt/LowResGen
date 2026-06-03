"""
Prompt策略模块

实现消融实验2的两种Prompt策略
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Union, Optional
from pathlib import Path


class BasePromptBuilder(ABC):
    """Prompt构建器抽象基类"""
    
    def __init__(
        self,
        topic_separator: str = ", ",
        example_separator: str = "\n\n",
        strip_empty: bool = True
    ):
        """
        初始化Prompt构建器
        
        Args:
            topic_separator: 主题连接符
            example_separator: 示例连接符
            strip_empty: 是否移除空项
        """
        self.topic_separator = topic_separator
        self.example_separator = example_separator
        self.strip_empty = strip_empty
    
    def _process_string_or_list(self, data: Union[str, List[str]]) -> str:
        """处理字符串或列表输入"""
        if isinstance(data, str):
            return data.strip()
        
        items = [item.strip() for item in data if isinstance(item, str)]
        
        if self.strip_empty:
            items = [item for item in items if item]
        
        return self.example_separator.join(items)
    
    def _process_topics(self, topics: Union[str, List[str]]) -> str:
        """处理主题输入"""
        if isinstance(topics, str):
            return topics.strip()
        
        items = [item.strip() for item in topics if isinstance(item, str)]
        
        if self.strip_empty:
            items = [item for item in items if item]
        
        return self.topic_separator.join(items)
    
    @abstractmethod
    def build(
        self,
        language_name: str,
        topics: Union[str, List[str]],
        seed_paragraphs: Union[str, List[str]],
        seed_sentences: Union[str, List[str]],
        n_paragraphs: int
    ) -> str:
        """
        构建prompt
        
        Args:
            language_name: 目标语言名称
            topics: 主题
            seed_paragraphs: 种子段落
            seed_sentences: 种子句子
            n_paragraphs: 需要生成的段落数
            
        Returns:
            构建好的prompt字符串
        """
        pass


class UnifiedPromptBuilder(BasePromptBuilder):
    """
    统一Prompt构建器（消融实验2的基线）
    
    所有topic使用同一个prompt模板
    """
    
    # 默认TopXGen模板
    DEFAULT_TEMPLATE = """You are a precise, multilingual writing assistant with strong proficiency in {lrl}.

Below are example paragraphs written in various languages. They illustrate the style, length, and level of detail you should produce.
<Examples>
{seed_paragraphs_hrls}
</Examples>

Task:
Write {n_paragraphs} diverse, informative, and insightful paragraphs in {lrl} about the following topic(s): {topics}.

Guidelines:
- Aim to inform, engage, and illustrate.
- Use topic-relevant vocabulary and concepts.
- Maintain grammatical correctness and natural phrasing in {lrl}.
- Do NOT translate, paraphrase, or reuse the example texts above. They are only for reference.
- Do NOT include titles, bullet lists, or meta commentary (e.g., "Here are the paragraphs…"). Output only the paragraphs.
- Make the paragraphs meaningfully different from each other (different aspects, facts, or angles).

Here are high-quality sentences in {lrl}. Use them only as language/orthography guidance (not for copying verbatim):
<Examples>
{seed_sentences_lrl}
</Examples>

Now produce exactly {n_paragraphs} paragraphs in {lrl}, separated by a blank line.
"""
    
    def __init__(
        self,
        template: Optional[str] = None,
        template_file: Optional[str] = None,
        **kwargs
    ):
        """
        初始化统一Prompt构建器
        
        Args:
            template: 直接提供的模板内容
            template_file: 模板文件路径
            **kwargs: 其他参数传递给基类
        """
        super().__init__(**kwargs)
        
        # 加载模板
        if template:
            self.template = template
        elif template_file:
            with open(template_file, 'r', encoding='utf-8') as f:
                self.template = f.read()
        else:
            self.template = self.DEFAULT_TEMPLATE
    
    def build(
        self,
        language_name: str,
        topics: Union[str, List[str]],
        seed_paragraphs: Union[str, List[str]],
        seed_sentences: Union[str, List[str]],
        n_paragraphs: int
    ) -> str:
        """构建统一prompt"""
        if not isinstance(n_paragraphs, int) or n_paragraphs <= 0:
            raise ValueError(f"n_paragraphs必须是正整数，当前值: {n_paragraphs}")
        
        prompt = self.template.format(
            lrl=language_name.strip(),
            topics=self._process_topics(topics),
            seed_paragraphs_hrls=self._process_string_or_list(seed_paragraphs),
            seed_sentences_lrl=self._process_string_or_list(seed_sentences),
            n_paragraphs=n_paragraphs
        )
        
        return prompt


class TopicSpecificPromptBuilder(BasePromptBuilder):
    """
    Topic-specific Prompt构建器（消融实验2的实验组）
    
    不同topic使用不同的prompt模板
    """
    
    def __init__(
        self,
        topic_template_mapping: Optional[Dict[str, str]] = None,
        default_template_file: Optional[str] = None,
        topic_templates: Optional[Dict[str, str]] = None,
        **kwargs
    ):
        """
        初始化Topic-specific Prompt构建器
        
        Args:
            topic_template_mapping: topic到模板文件的映射
            default_template_file: 默认模板文件
            topic_templates: topic到模板内容的直接映射
            **kwargs: 其他参数传递给基类
        """
        super().__init__(**kwargs)
        
        self.topic_templates: Dict[str, str] = {}
        self.default_template: str = ""
        
        # 加载topic特定的模板
        if topic_templates:
            self.topic_templates = topic_templates
        elif topic_template_mapping:
            for topic, template_file in topic_template_mapping.items():
                with open(template_file, 'r', encoding='utf-8') as f:
                    self.topic_templates[topic] = f.read()
        
        # 加载默认模板
        if default_template_file:
            with open(default_template_file, 'r', encoding='utf-8') as f:
                self.default_template = f.read()
        elif topic_templates:
            # 如果提供了topic_templates但没有默认模板，使用第一个作为默认
            self.default_template = list(topic_templates.values())[0]
        else:
            # 使用UnifiedPromptBuilder的默认模板
            self.default_template = UnifiedPromptBuilder.DEFAULT_TEMPLATE
    
    def _get_template_for_topic(self, topic: str) -> str:
        """
        获取topic对应的模板
        
        Args:
            topic: 主题名称
            
        Returns:
            对应的prompt模板
        """
        # 精确匹配
        if topic in self.topic_templates:
            return self.topic_templates[topic]
        
        # 部分匹配（topic包含在key中或key包含在topic中）
        for key, template in self.topic_templates.items():
            if key.lower() in topic.lower() or topic.lower() in key.lower():
                return template
        
        # 使用默认模板
        return self.default_template
    
    def build(
        self,
        language_name: str,
        topics: Union[str, List[str]],
        seed_paragraphs: Union[str, List[str]],
        seed_sentences: Union[str, List[str]],
        n_paragraphs: int
    ) -> str:
        """构建topic-specific prompt"""
        if not isinstance(n_paragraphs, int) or n_paragraphs <= 0:
            raise ValueError(f"n_paragraphs必须是正整数，当前值: {n_paragraphs}")
        
        # 获取主题字符串
        topic_str = self._process_topics(topics)
        
        # 选择模板（使用第一个topic）
        first_topic = topic_str.split(self.topic_separator)[0].strip()
        template = self._get_template_for_topic(first_topic)
        
        # 构建prompt
        prompt = template.format(
            lrl=language_name.strip(),
            topics=topic_str,
            seed_paragraphs_hrls=self._process_string_or_list(seed_paragraphs),
            seed_sentences_lrl=self._process_string_or_list(seed_sentences),
            n_paragraphs=n_paragraphs
        )
        
        return prompt
    
    def get_template_coverage(self) -> Dict[str, int]:
        """获取模板覆盖统计"""
        return {
            "total_templates": len(self.topic_templates),
            "topics": list(self.topic_templates.keys())
        }


class PromptBuilderFactory:
    """Prompt构建器工厂"""
    
    @staticmethod
    def create_builder(
        strategy: str,
        **kwargs
    ) -> BasePromptBuilder:
        """
        创建Prompt构建器
        
        Args:
            strategy: Prompt策略（"unified"或"topic_specific"）
            **kwargs: 策略特定参数
            
        Returns:
            Prompt构建器实例
            
        Raises:
            ValueError: 不支持的策略类型
        """
        if strategy == "unified":
            return UnifiedPromptBuilder(**kwargs)
        elif strategy == "topic_specific":
            return TopicSpecificPromptBuilder(**kwargs)
        else:
            raise ValueError(f"不支持的Prompt策略: {strategy}")