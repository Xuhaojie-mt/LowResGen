

"""
LLM 客户端模块

封装模型调用逻辑，支持不同的LLM后端
"""

from abc import ABC, abstractmethod
from typing import Optional, List, Callable
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed


class BaseLLMClient(ABC):
    """LLM客户端抽象基类"""
    
    @abstractmethod
    def generate(self, prompt: str, system_prompt: str = "") -> str:
        """
        生成文本
        
        Args:
            prompt: 用户提示词
            system_prompt: 系统提示词
            
        Returns:
            生成的文本
        """
        pass
    
    def batch_generate(
        self, 
        prompts: List[tuple],
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> List[str]:
        """
        批量生成文本（默认单线程实现，子类可重写）
        
        Args:
            prompts: 提示词列表，每个元素为 (prompt, system_prompt) 元组
            progress_callback: 进度回调函数 callback(completed, total)
            
        Returns:
            生成结果列表，顺序与输入对应
        """
        results = []
        for i, (prompt, system_prompt) in enumerate(prompts):
            result = self.generate(prompt, system_prompt)
            results.append(result)
            if progress_callback:
                progress_callback(i + 1, len(prompts))
        return results


class QwenClient(BaseLLMClient):
    """Qwen模型客户端"""
    
    def __init__(
        self,
        model_path: str,
        api_base: str = "http://localhost:8010/v1",
        api_key: str = "EMPTY",
        max_tokens: int = 2048,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 1.0,
        max_workers: int = 5
    ):
        """
        初始化Qwen客户端
        
        Args:
            model_path: 模型路径
            api_base: API端点URL
            api_key: API密钥
            max_tokens: 最大token数
            temperature: 采样温度
            top_p: Nucleus采样参数
            top_k: Top-k采样参数
            presence_penalty: 存在惩罚系数
            max_workers: 最大并发线程数
        """
        self.model_path = model_path
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.presence_penalty = presence_penalty
        self.max_workers = max_workers
        
        # OpenAI客户端是线程安全的，可以在多线程中共享
        self.client = OpenAI(
            api_key=api_key,
            base_url=api_base
        )
    
    def generate(self, prompt: str, system_prompt: str = "") -> str:
        """
        调用Qwen模型生成文本
        
        Args:
            prompt: 用户提示词
            system_prompt: 系统提示词
            
        Returns:
            生成的文本
        """
        chat_response = self.client.chat.completions.create(
            model=self.model_path,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            presence_penalty=self.presence_penalty,
            extra_body={
                "top_k": self.top_k,
                "chat_template_kwargs": {"enable_thinking": False}
            }
        )
        
        return chat_response.choices[0].message.content.strip()
    
    def batch_generate(
        self, 
        prompts: List[tuple],
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> List[str]:
        """
        批量并发生成文本
        
        Args:
            prompts: 提示词列表，每个元素为 (prompt, system_prompt) 元组
            progress_callback: 进度回调函数 callback(completed, total)
            
        Returns:
            生成结果列表，顺序与输入对应
        """
        results = [None] * len(prompts)
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # 提交所有任务
            future_to_index = {
                executor.submit(self.generate, prompt, system_prompt): i
                for i, (prompt, system_prompt) in enumerate(prompts)
            }
            
            # 收集结果
            completed = 0
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                try:
                    results[index] = future.result()
                    completed += 1
                    if progress_callback:
                        progress_callback(completed, len(prompts))
                except Exception as e:
                    print(f"请求 {index} 失败: {e}")
                    results[index] = f"ERROR: {str(e)}"
                    completed += 1
                    if progress_callback:
                        progress_callback(completed, len(prompts))
        
        return results


class LLMClientFactory:
    """LLM客户端工厂"""
    
    @staticmethod
    def create_client(
        client_type: str = "qwen",
        **kwargs
    ) -> BaseLLMClient:
        """
        创建LLM客户端
        
        Args:
            client_type: 客户端类型
            **kwargs: 客户端配置参数
            
        Returns:
            LLM客户端实例
            
        Raises:
            ValueError: 不支持的客户端类型
        """
        if client_type.lower() == "qwen":
            return QwenClient(**kwargs)
        else:
            raise ValueError(f"不支持的客户端类型: {client_type}")