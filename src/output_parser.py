# src/output_parser.py
"""
输出解析和验证模块

负责解析LLM输出并验证格式
"""

import re
import json
from typing import List, Dict, Any, Optional
from pathlib import Path


class OutputParser:
    """输出解析器"""
    
    # 段落分隔正则（两个或以上换行）
    PARAGRAPH_SPLIT_PATTERN = re.compile(r"(?:\r?\n\s*){2,}")
    
    @classmethod
    def parse_paragraphs(
        cls,
        llm_output: str,
        expected_count: int
    ) -> List[Dict[str, Any]]:
        """
        解析LLM输出为段落记录
        
        Args:
            llm_output: LLM原始输出
            expected_count: 期望的段落数量
            
        Returns:
            段落记录列表
        """
        raw_text = (llm_output or "").strip()
        paragraphs = [
            p.strip() 
            for p in cls.PARAGRAPH_SPLIT_PATTERN.split(raw_text) 
            if p.strip()
        ]
        
        # 成功情况：段落数量匹配
        if len(paragraphs) == expected_count:
            return [
                {
                    "tag": "ok",
                    "id": i + 1,
                    "text": p
                }
                for i, p in enumerate(paragraphs)
            ]
        
        # 失败情况：保留原文用于调试
        return [{
            "tag": f"SPLIT_FAIL_expected_{expected_count}_got_{len(paragraphs)}",
            "raw_text": raw_text,
            "paragraph_count": len(paragraphs),
            "paragraphs_preview": paragraphs[:min(len(paragraphs), expected_count + 2)]
        }]


class OutputValidator:
    """输出验证和保存器"""
    
    @staticmethod
    def save_records(
        records: List[Dict[str, Any]],
        success_file: Path,
        failure_file: Path,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, int]:
        """
        保存记录到对应文件
        
        Args:
            records: 待保存的记录列表
            success_file: 成功记录文件路径
            failure_file: 失败记录文件路径
            metadata: 可选的元数据
            
        Returns:
            统计信息字典
        """
        success_count = 0
        failure_count = 0
        
        # 确保目录存在
        success_file.parent.mkdir(parents=True, exist_ok=True)
        failure_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(success_file, 'a', encoding='utf-8') as f_success, \
             open(failure_file, 'a', encoding='utf-8') as f_failure:
            
            for record in records:
                # 添加元数据
                if metadata:
                    record.update(metadata)
                
                # 根据tag分流
                if record.get("tag") == "ok":
                    json.dump(record, f_success, ensure_ascii=False)
                    f_success.write('\n')
                    success_count += 1
                else:
                    json.dump(record, f_failure, ensure_ascii=False)
                    f_failure.write('\n')
                    failure_count += 1
        
        return {
            "total_records": len(records),
            "success_count": success_count,
            "failure_count": failure_count
        }