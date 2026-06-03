# src/generator.py
"""
主生成流程模块（支持消融实验 + 多线程 + 修复tqdm显示）
"""

import logging
import json
import sys
from typing import Dict, Any, Optional
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

from .prompt_strategies import BasePromptBuilder
from .llm_client import BaseLLMClient
from .output_parser import OutputParser, OutputValidator
from .seed_data_loader import SeedDataManager


class GenerationOrchestrator:
    """生成流程编排器（支持消融实验 + 多线程）"""
    
    def __init__(
        self,
        language_name: str,
        language_code: str,
        experiment_name: str,
        seed_manager: SeedDataManager,
        llm_client: BaseLLMClient,
        prompt_builder: BasePromptBuilder,
        output_parser: OutputParser,
        output_validator: OutputValidator,
        logger: Optional[logging.Logger] = None,
        max_workers: int = 5
    ):
        """初始化生成编排器"""
        self.language_name = language_name
        self.language_code = language_code
        self.experiment_name = experiment_name
        self.seed_manager = seed_manager
        self.llm_client = llm_client
        self.prompt_builder = prompt_builder
        self.output_parser = output_parser
        self.output_validator = output_validator
        self.logger = logger or logging.getLogger(__name__)
        self.max_workers = max_workers
        
        # 线程安全：文件写入锁
        self._file_lock = Lock()
        
        # 线程安全：统计锁
        self._stats_lock = Lock()
    
    def generate_single_iteration(
        self,
        n_paragraphs: int,
        n_seed_paragraphs: int,
        n_seed_sentences: int,
        topic_strategy: str,
        success_file: Path,
        failure_file: Path,
        iteration_id: int
    ) -> Dict[str, Any]:
        """执行单次生成迭代（线程安全版本）"""
        try:
            # 1. 采样种子数据（需要加锁保护）
            with self._stats_lock:
                topic = self.seed_manager.topic_sampler.sample(topic_strategy)
                seed_paragraphs = self.seed_manager.paragraph_sampler.sample(
                    n_seed_paragraphs
                )
                seed_sentences = self.seed_manager.sentence_sampler.sample(
                    n_seed_sentences
                )
            
            # 2. 构建prompt（根据策略自动选择模板）
            prompt = self.prompt_builder.build(
                language_name=self.language_name,
                topics=topic,
                seed_paragraphs=seed_paragraphs,
                seed_sentences=seed_sentences,
                n_paragraphs=n_paragraphs
            )
            
            # 3. 调用LLM（OpenAI客户端本身是线程安全的）
            response = self.llm_client.generate(prompt)
            
            # 4. 解析输出
            records = self.output_parser.parse_paragraphs(response, n_paragraphs)
            
            # 5. 保存结果（需要加锁保护文件写入）
            metadata = {
                "iteration": iteration_id,
                "topic": topic,
                "language": self.language_code,
                "experiment": self.experiment_name
            }
            
            with self._file_lock:
                stats = self.output_validator.save_records(
                    records,
                    success_file,
                    failure_file,
                    metadata
                )
            
            return {
                "success": True,
                "topic": topic,
                "stats": stats,
                "iteration_id": iteration_id
            }
        
        except Exception as e:
            self.logger.error(f"迭代 {iteration_id} 失败: {e}")
            return {
                "success": False,
                "error": str(e),
                "iteration_id": iteration_id
            }
    
    def run_batch_generation(
        self,
        n_iterations: int,
        n_paragraphs: int,
        n_seed_paragraphs: int,
        n_seed_sentences: int,
        topic_strategy: str,
        success_file: Path,
        failure_file: Path,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """执行批量生成（多线程版本 - 修复tqdm显示）"""
        total_success = 0
        total_failure = 0
        error_count = 0
        
        # 创建进度条（关键：设置正确的输出流和参数）
        if verbose:
            progress_bar = tqdm(
                total=n_iterations,
                desc=f"实验: {self.experiment_name}",
                file=sys.stdout,  # 强制输出到stdout
                ncols=100,        # 固定宽度
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}',
                position=0,       # 固定位置
                leave=True        # 完成后保留进度条
            )
        
        # 使用线程池执行并行生成
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # 提交所有任务
            futures = {
                executor.submit(
                    self.generate_single_iteration,
                    n_paragraphs=n_paragraphs,
                    n_seed_paragraphs=n_seed_paragraphs,
                    n_seed_sentences=n_seed_sentences,
                    topic_strategy=topic_strategy,
                    success_file=success_file,
                    failure_file=failure_file,
                    iteration_id=i + 1
                ): i
                for i in range(n_iterations)
            }
            
            # 收集结果
            for future in as_completed(futures):
                result = future.result()
                
                if result["success"]:
                    total_success += result["stats"]["success_count"]
                    total_failure += result["stats"]["failure_count"]
                    
                    if verbose:
                        # 截断topic显示，避免过长
                        topic_display = result["topic"]
                        if len(topic_display) > 30:
                            topic_display = topic_display[:27] + "..."
                        
                        progress_bar.set_postfix({
                            '✓': total_success,
                            '✗': total_failure,
                            'err': error_count,
                            'topic': topic_display
                        })
                else:
                    error_count += 1
                    if verbose:
                        progress_bar.set_postfix({
                            '✓': total_success,
                            '✗': total_failure,
                            'err': error_count,
                            'status': 'ERROR'
                        })
                
                if verbose:
                    progress_bar.update(1)
            
            if verbose:
                progress_bar.close()
        
        # 收集最终统计
        seed_stats = self.seed_manager.get_all_stats()
        
        return {
            "total_iterations": n_iterations,
            "total_success": total_success,
            "total_failure": total_failure,
            "error_iterations": error_count,
            "success_rate": (
                total_success / (total_success + total_failure)
                if (total_success + total_failure) > 0
                else 0
            ),
            "seed_stats": seed_stats
        }