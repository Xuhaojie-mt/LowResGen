#!/usr/bin/env python3
"""
批量生成多语言数据

使用方法:
    python scripts/batch_generate.py --config-dir config/languages
"""

import argparse
import subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed


def run_generation(config_file: Path) -> dict:
    """
    运行单个语言的生成任务
    
    Args:
        config_file: 配置文件路径
        
    Returns:
        包含结果的字典
    """
    lang_name = config_file.stem
    
    try:
        result = subprocess.run(
            ['python', 'main.py', '--config', str(config_file)],
            capture_output=True,
            text=True,
            check=True
        )
        
        return {
            'language': lang_name,
            'success': True,
            'output': result.stdout
        }
    
    except subprocess.CalledProcessError as e:
        return {
            'language': lang_name,
            'success': False,
            'error': e.stderr
        }


def main():
    parser = argparse.ArgumentParser(description='批量生成多语言数据')
    parser.add_argument(
        '--config-dir',
        type=str,
        default='config/languages',
        help='配置文件目录'
    )
    parser.add_argument(
        '--max-workers',
        type=int,
        default=2,
        help='最大并行任务数'
    )
    
    args = parser.parse_args()
    
    config_dir = Path(args.config_dir)
    config_files = list(config_dir.glob('*.yaml'))
    
    if not config_files:
        print(f"未找到配置文件: {config_dir}")
        return 1
    
    print(f"找到 {len(config_files)} 个配置文件")
    print(f"最大并行数: {args.max_workers}")
    
    with ProcessPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {
            executor.submit(run_generation, cf): cf 
            for cf in config_files
        }
        
        for future in as_completed(futures):
            result = future.result()
            
            if result['success']:
                print(f"✓ {result['language']} 生成成功")
            else:
                print(f"✗ {result['language']} 生成失败")
                print(f"  错误: {result['error']}")
    
    return 0


if __name__ == '__main__':
    exit(main())