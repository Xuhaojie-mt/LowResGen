"""
Prompt 构建模块

负责构建符合 TopXGen 规范的生成提示词
"""

from typing import List, Union


class PromptTemplate:
    """Prompt模板类"""
    
    # TopXGen标准模板
    TOPXGEN_TEMPLATE = """You are a precise, multilingual writing assistant with strong proficiency in {lrl}.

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


class PromptBuilder:
    """Prompt构建器"""
    
    def __init__(
        self,
        template: str = PromptTemplate.TOPXGEN_TEMPLATE,
        topic_separator: str = ", ",
        example_separator: str = "\n\n",
        strip_empty: bool = True
    ):
        """
        初始化Prompt构建器
        
        Args:
            template: Prompt模板
            topic_separator: 主题连接符
            example_separator: 示例连接符
            strip_empty: 是否移除空项
        """
        self.template = template
        self.topic_separator = topic_separator
        self.example_separator = example_separator
        self.strip_empty = strip_empty
    
    def _process_string_or_list(self, data: Union[str, List[str]]) -> str:
        """
        处理字符串或列表输入
        
        Args:
            data: 字符串或字符串列表
            
        Returns:
            处理后的字符串
        """
        if isinstance(data, str):
            return data.strip()
        
        items = [item.strip() for item in data if isinstance(item, str)]
        
        if self.strip_empty:
            items = [item for item in items if item]
        
        return self.example_separator.join(items)
    
    def _process_topics(self, topics: Union[str, List[str]]) -> str:
        """
        处理主题输入
        
        Args:
            topics: 主题字符串或列表
            
        Returns:
            处理后的主题字符串
        """
        if isinstance(topics, str):
            return topics.strip()
        
        items = [item.strip() for item in topics if isinstance(item, str)]
        
        if self.strip_empty:
            items = [item for item in items if item]
        
        return self.topic_separator.join(items)
    
    def build(
        self,
        language_name: str,
        topics: Union[str, List[str]],
        seed_paragraphs: Union[str, List[str]],
        seed_sentences: Union[str, List[str]],
        n_paragraphs: int
    ) -> str:
        """
        构建完整的prompt
        
        Args:
            language_name: 目标语言名称
            topics: 主题
            seed_paragraphs: 种子段落
            seed_sentences: 种子句子
            n_paragraphs: 需要生成的段落数
            
        Returns:
            构建好的prompt字符串
            
        Raises:
            ValueError: n_paragraphs无效
        """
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