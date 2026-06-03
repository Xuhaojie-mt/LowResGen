#!/usr/bin/env python3
"""
TopXGen 数据生成主入口（支持消融实验 + 多线程）

使用方法:
    # 单个实验（默认5线程）
    python main.py --config config/experiments/ablation1_random.yaml
    
    # 单个实验（自定义线程数）
    python main.py --config config/experiments/ablation1_random.yaml --workers 10
    
    # 批量实验
    python main.py --config-dir config/experiments --pattern "ablation*.yaml"
"""

import sys
import argparse
import logging
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any

from src.config_loader import ConfigLoader
from src.sampling_strategies import ParagraphSamplerFactory
from src.prompt_strategies import PromptBuilderFactory
from src.llm_client import LLMClientFactory
from src.output_parser import OutputParser, OutputValidator
from src.seed_data_loader import SeedDataManager
from src.generator import GenerationOrchestrator


def setup_logging(log_file: Path, verbose: bool = False) -> logging.Logger:
    """设置日志配置（优化tqdm兼容性）"""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    logger = logging.getLogger('topxgen')
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()  # 清除现有handlers
    
    # 文件handler - 记录所有日志
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)
    
    # 控制台handler - 只在verbose时启用，且级别较高
    if verbose:
        console_handler = logging.StreamHandler(sys.stderr)  # 使用stderr避免与tqdm冲突
        console_handler.setLevel(logging.WARNING)  # 只显示WARNING及以上
        console_formatter = logging.Formatter('%(levelname)s: %(message)s')
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)
    
    # 防止传播到root logger
    logger.propagate = False
    
    return logger


def save_experiment_summary(
    summary_file: Path,
    config: Any,
    results: Dict[str, Any]
) -> None:
    """保存实验结果摘要"""
    summary = {
        "experiment_name": config.experiment.name,
        "experiment_description": config.experiment.description,
        "experiment_tags": config.experiment.tags,
        "language": {
            "name": config.language.name,
            "code": config.language.code
        },
        "configuration": {
            "paragraph_sampling_strategy": config.seed_data.paragraph_pool.sampling_strategy,
            "prompt_strategy": config.prompt.strategy,
            "n_iterations": config.generation.n_iterations,
            "n_paragraphs_per_iteration": config.generation.n_paragraphs_per_iteration
        },
        "results": results,
        "timestamp": datetime.now().isoformat()
    }
    
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def run_single_experiment(
    config_path: str, 
    verbose: bool = False,
    max_workers: int = 5  # 新增参数
) -> Dict[str, Any]:
    """运行单个实验"""
    # 1. 加载配置
    print(f"\n{'='*60}")
    print(f"加载配置: {config_path}")
    print(f"{'='*60}")
    
    config = ConfigLoader.load_config(config_path)
    
    # 2. 设置日志
    logger = setup_logging(config.output.log_path, verbose)
    logger.info(f"开始实验: {config.experiment.name}")
    logger.info(f"语言: {config.language.name}")
    logger.info(f"配置文件: {config_path}")
    logger.info(f"并发线程数: {max_workers}")  # 新增日志
    
    # 3. 初始化组件
    logger.info("初始化组件...")
    
    # 3.1 段落采样器（根据策略创建）
    sampling_config = config.seed_data.paragraph_pool
    
    if sampling_config.sampling_strategy == "random":
        paragraph_sampler = ParagraphSamplerFactory.create_sampler(
            strategy="random",
            file_paths=sampling_config.random_config.file_paths,
            file_weights=sampling_config.random_config.file_weights
        )
        logger.info("使用随机采样策略")
    else:  # layered
        paragraph_sampler = ParagraphSamplerFactory.create_sampler(
            strategy="layered",
            language_paths=sampling_config.language_paths,
            layers=sampling_config.layered_config.layers,
            sampling_ratio=sampling_config.layered_config.sampling_ratio,
            layer_weights=sampling_config.layered_config.layer_weights
        )
        logger.info("使用分层采样策略")
    
    # 3.2 种子数据管理器
    seed_manager = SeedDataManager(
        categories_file=config.seed_data.categories_file,
        sentences_file=config.seed_data.sentences_file,
        paragraph_sampler=paragraph_sampler
    )
    
    # 3.3 Prompt构建器（根据策略创建）
    prompt_config = config.prompt
    
    if prompt_config.strategy == "unified":
        prompt_builder = PromptBuilderFactory.create_builder(
            strategy="unified",
            template=prompt_config.unified_config.template,
            template_file=prompt_config.unified_config.template_file
        )
        logger.info("使用统一Prompt策略")
    else:  # topic_specific
        prompt_builder = PromptBuilderFactory.create_builder(
            strategy="topic_specific",
            topic_template_mapping=prompt_config.topic_specific_config.topic_template_mapping,
            default_template_file=prompt_config.topic_specific_config.default_template_file,
            topic_templates=prompt_config.topic_specific_config.topic_templates
        )
        logger.info("使用Topic-specific Prompt策略")
    
    # 3.4 LLM客户端
    llm_client = LLMClientFactory.create_client(
        client_type="qwen",
        model_path=config.llm.model_path,
        api_base=config.llm.api_base,
        api_key=config.llm.api_key,
        max_tokens=config.llm.max_tokens,
        temperature=config.llm.temperature,
        top_p=config.llm.top_p,
        top_k=config.llm.top_k,
        presence_penalty=config.llm.presence_penalty
    )
    
    # 3.5 输出处理器
    output_parser = OutputParser()
    output_validator = OutputValidator()
    
    # 3.6 生成编排器（新增max_workers参数）
    orchestrator = GenerationOrchestrator(
        language_name=config.language.name,
        language_code=config.language.code,
        experiment_name=config.experiment.name,
        seed_manager=seed_manager,
        llm_client=llm_client,
        prompt_builder=prompt_builder,
        output_parser=output_parser,
        output_validator=output_validator,
        logger=logger,
        max_workers=max_workers  # 新增参数
    )
    
    # 4. 执行生成
    logger.info("开始批量生成（多线程模式）...")
    results = orchestrator.run_batch_generation(
        n_iterations=config.generation.n_iterations,
        n_paragraphs=config.generation.n_paragraphs_per_iteration,
        n_seed_paragraphs=config.generation.n_seed_paragraphs,
        n_seed_sentences=config.generation.n_seed_sentences,
        topic_strategy=config.generation.balance_strategy,
        success_file=config.output.success_path,
        failure_file=config.output.failure_path,
        verbose=verbose
    )
    
    # 5. 保存实验摘要
    save_experiment_summary(
        config.output.summary_path,
        config,
        results
    )
    
    # 6. 输出结果
    print("\n" + "="*60)
    print(f"=== 实验完成: {config.experiment.name} ===")
    print("="*60)
    print(f"描述: {config.experiment.description}")
    print(f"标签: {', '.join(config.experiment.tags)}")
    print(f"语言: {config.language.name}")
    print(f"并发线程数: {max_workers}")  # 新增输出
    print(f"\n配置:")
    print(f"  段落采样策略: {sampling_config.sampling_strategy}")
    print(f"  Prompt策略: {prompt_config.strategy}")
    print(f"\n结果:")
    print(f"  总迭代次数: {results['total_iterations']}")
    print(f"  成功段落数: {results['total_success']}")
    print(f"  失败段落数: {results['total_failure']}")
    print(f"  成功率: {results['success_rate']:.2%}")
    print(f"\n输出文件:")
    print(f"  成功: {config.output.success_path}")
    print(f"  失败: {config.output.failure_path}")
    print(f"  日志: {config.output.log_path}")
    print(f"  摘要: {config.output.summary_path}")
    
    logger.info("实验流程完成")
    
    return results


def run_batch_experiments(
    config_dir: str,
    pattern: str = "*.yaml",
    verbose: bool = False,
    max_workers: int = 5  # 新增参数
) -> Dict[str, Dict[str, Any]]:
    """批量运行多个实验"""
    configs = ConfigLoader.load_multiple_configs(config_dir, pattern)
    
    if not configs:
        print(f"未找到匹配的配置文件: {config_dir}/{pattern}")
        return {}
    
    print(f"\n找到 {len(configs)} 个实验配置")
    print("="*60)
    
    all_results = {}
    
    for i, (exp_name, config) in enumerate(configs.items(), 1):
        print(f"\n[{i}/{len(configs)}] 运行实验: {exp_name}")
        
        try:
            # 重新加载配置（避免缓存问题）
            config_path = Path(config_dir) / f"{exp_name}.yaml"
            if not config_path.exists():
                # 尝试查找匹配的文件
                for f in Path(config_dir).glob(pattern):
                    test_config = ConfigLoader.load_config(f)
                    if test_config.experiment.name == exp_name:
                        config_path = f
                        break
            
            results = run_single_experiment(str(config_path), verbose, max_workers)
            all_results[exp_name] = results
            
        except Exception as e:
            print(f"✗ 实验 {exp_name} 失败: {e}")
            all_results[exp_name] = {"error": str(e)}
    
    # 输出总体摘要
    print("\n" + "="*60)
    print("=== 批量实验完成 ===")
    print("="*60)
    
    for exp_name, results in all_results.items():
        if "error" in results:
            print(f"✗ {exp_name}: 失败")
        else:
            print(f"✓ {exp_name}: {results['total_success']} 成功, "
                  f"{results['total_failure']} 失败 "
                  f"({results['success_rate']:.1%})")
    
    return all_results


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='TopXGen: 低资源语言数据生成工具（支持消融实验 + 多线程）'
    )
    
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        '--config',
        type=str,
        help='单个配置文件路径'
    )
    group.add_argument(
        '--config-dir',
        type=str,
        help='配置文件目录（批量实验）'
    )
    
    parser.add_argument(
        '--pattern',
        type=str,
        default='*.yaml',
        help='配置文件匹配模式（用于批量实验）'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='显示详细日志'
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=5,
        help='并发线程数（默认5）'
    )
    
    args = parser.parse_args()
    
    try:
        if args.config:
            # 单个实验
            run_single_experiment(args.config, args.verbose, args.workers)
            return 0
        else:
            # 批量实验
            run_batch_experiments(args.config_dir, args.pattern, args.verbose, args.workers)
            return 0
    
    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())