#!/usr/bin/env python3
"""
消融实验结果分析脚本

分析并对比不同实验配置的结果
"""

import json
import argparse
from pathlib import Path
from typing import Dict, List, Any
import pandas as pd


def load_experiment_summaries(
    output_dirs: List[str]
) -> Dict[str, Dict[str, Any]]:
    """加载所有实验摘要"""
    summaries = {}
    
    for output_dir in output_dirs:
        summary_file = Path(output_dir) / "experiment_summary.json"
        
        if summary_file.exists():
            with open(summary_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                summaries[data['experiment_name']] = data
        else:
            print(f"警告: 摘要文件不存在 - {summary_file}")
    
    return summaries


def create_comparison_table(summaries: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """创建对比表格"""
    rows = []
    
    for exp_name, summary in summaries.items():
        row = {
            '实验名称': exp_name,
            '描述': summary.get('experiment_description', ''),
            '语言': summary['language']['name'],
            '段落采样策略': summary['configuration']['paragraph_sampling_strategy'],
            'Prompt策略': summary['configuration']['prompt_strategy'],
            '迭代次数': summary['results']['total_iterations'],
            '成功段落数': summary['results']['total_success'],
            '失败段落数': summary['results']['total_failure'],
            '成功率': f"{summary['results']['success_rate']:.2%}",
            '时间': summary.get('timestamp', '')
        }
        rows.append(row)
    
    df = pd.DataFrame(rows)
    return df


def analyze_ablation_study(
    baseline_exp: str,
    experimental_exps: List[str],
    summaries: Dict[str, Dict[str, Any]]
) -> None:
    """分析消融实验结果"""
    if baseline_exp not in summaries:
        print(f"错误: 基线实验 '{baseline_exp}' 未找到")
        return
    
    baseline = summaries[baseline_exp]
    baseline_success_rate = baseline['results']['success_rate']
    
    print(f"\n{'='*60}")
    print(f"消融实验分析: {baseline_exp} (基线)")
    print(f"{'='*60}")
    print(f"基线成功率: {baseline_success_rate:.2%}")
    print(f"\n实验组对比:")
    print("-" * 60)
    
    for exp_name in experimental_exps:
        if exp_name not in summaries:
            print(f"  ✗ {exp_name}: 未找到")
            continue
        
        exp = summaries[exp_name]
        exp_success_rate = exp['results']['success_rate']
        
        # 计算差异
        diff = exp_success_rate - baseline_success_rate
        diff_pct = (diff / baseline_success_rate * 100) if baseline_success_rate > 0 else 0
        
        # 显示对比
        symbol = "↑" if diff > 0 else "↓" if diff < 0 else "="
        print(f"\n  {exp_name}:")
        print(f"    成功率: {exp_success_rate:.2%} {symbol} "
              f"({diff:+.2%}, {diff_pct:+.1f}%)")
        print(f"    成功: {exp['results']['total_success']} "
              f"(基线: {baseline['results']['total_success']})")


def main():
    parser = argparse.ArgumentParser(
        description='分析消融实验结果'
    )
    parser.add_argument(
        '--output-dirs',
        nargs='+',
        required=True,
        help='实验输出目录列表'
    )
    parser.add_argument(
        '--baseline',
        type=str,
        help='基线实验名称'
    )
    parser.add_argument(
        '--experimental',
        nargs='+',
        help='实验组实验名称列表'
    )
    parser.add_argument(
        '--save-csv',
        type=str,
        help='保存对比表格到CSV文件'
    )
    
    args = parser.parse_args()
    
    # 加载所有实验摘要
    summaries = load_experiment_summaries(args.output_dirs)
    
    if not summaries:
        print("错误: 未找到任何实验摘要")
        return 1
    
    # 创建对比表格
    df = create_comparison_table(summaries)
    
    print("\n=== 实验结果对比 ===")
    print(df.to_string(index=False))
    
    # 保存CSV
    if args.save_csv:
        df.to_csv(args.save_csv, index=False, encoding='utf-8-sig')
        print(f"\n对比表格已保存到: {args.save_csv}")
    
    # 消融实验分析
    if args.baseline and args.experimental:
        analyze_ablation_study(args.baseline, args.experimental, summaries)
    
    return 0


if __name__ == '__main__':
    exit(main())