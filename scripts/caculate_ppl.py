import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np
from tqdm import tqdm
import json
from typing import List, Dict, Tuple
import logging
from collections import defaultdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FairPerplexityCalculator:
    """
    公平的多语言困惑度计算器
    解决分词粒度差异导致的评估偏差
    """
    
    def __init__(self, model_name: str = "Qwen/Qwen2.5-14B", device: str = "cuda"):
        self.device = device
        logger.info(f"加载模型: {model_name}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, 
            trust_remote_code=True
        )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto",
            trust_remote_code=True
        )
        
        self.model.eval()
        logger.info("模型加载完成")
    
    def analyze_tokenization(self, texts: List[str]) -> Dict:
        """
        分析分词特征，诊断"作弊"问题
        """
        stats = {
            'total_chars': 0,
            'total_tokens': 0,
            'total_bytes': 0,
            'char_per_token': [],
            'byte_per_token': [],
            'token_lengths': [],
            'sample_tokens': []  # 保存前10个文本的分词示例
        }
        
        for idx, text in enumerate(texts[:10]):  # 只分析前10个样本避免过慢
            # 字符统计
            char_count = len(text)
            byte_count = len(text.encode('utf-8'))
            
            # 分词
            tokens = self.tokenizer.encode(text, add_special_tokens=False)
            token_count = len(tokens)
            
            stats['total_chars'] += char_count
            stats['total_tokens'] += token_count
            stats['total_bytes'] += byte_count
            
            if token_count > 0:
                stats['char_per_token'].append(char_count / token_count)
                stats['byte_per_token'].append(byte_count / token_count)
            
            stats['token_lengths'].extend([len(self.tokenizer.decode([t])) for t in tokens])
            
            # 保存示例
            if idx < 3:
                decoded_tokens = [self.tokenizer.decode([t]) for t in tokens[:20]]
                stats['sample_tokens'].append({
                    'text_preview': text[:100],
                    'tokens_preview': decoded_tokens,
                    'token_ids': tokens[:20]
                })
        
        return {
            'avg_char_per_token': np.mean(stats['char_per_token']) if stats['char_per_token'] else 0,
            'avg_byte_per_token': np.mean(stats['byte_per_token']) if stats['byte_per_token'] else 0,
            'avg_token_length': np.mean(stats['token_lengths']) if stats['token_lengths'] else 0,
            'median_token_length': np.median(stats['token_lengths']) if stats['token_lengths'] else 0,
            'char_to_token_ratio': stats['total_chars'] / stats['total_tokens'] if stats['total_tokens'] > 0 else 0,
            'byte_to_token_ratio': stats['total_bytes'] / stats['total_tokens'] if stats['total_tokens'] > 0 else 0,
            'sample_tokenizations': stats['sample_tokens']
        }
    
    def calculate_metrics(
        self,
        texts: List[str],
        max_length: int = 2048,
        stride: int = 1024
    ) -> Dict:
        """
        计算多种公平性指标
        
        返回指标：
        1. Token-level PPL (传统 PPL，受分词影响)
        2. Character-level PPL (按字符数归一化)
        3. Byte-level PPL (按字节数归一化)
        4. Bits-per-character (BPC)
        5. Bits-per-byte (BPB)
        """
        
        # 累积统计量
        total_nll = 0.0
        total_tokens = 0
        total_chars = 0
        total_bytes = 0
        
        # 用于分析低 loss token
        low_loss_tokens = []  # 保存 loss < 0.1 的 token
        high_loss_tokens = []  # 保存 loss > 5.0 的 token
        
        logger.info(f"开始计算 {len(texts)} 个文本的多维度指标...")
        
        for text in tqdm(texts, desc="Processing texts"):
            # 统计原始文本信息
            char_count = len(text)
            byte_count = len(text.encode('utf-8'))
            
            # 编码
            encodings = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
            input_ids = encodings.input_ids
            seq_len = input_ids.size(1)
            
            # 滑动窗口处理
            prev_end_loc = 0
            
            for begin_loc in range(0, seq_len, stride):
                end_loc = min(begin_loc + max_length, seq_len)
                
                # 提取窗口
                window_input_ids = input_ids[:, begin_loc:end_loc].to(self.device)
                target_ids = window_input_ids.clone()
                
                # 计算重叠并 mask
                overlap = max(0, prev_end_loc - begin_loc)
                if overlap > 0:
                    target_ids[:, :overlap] = -100
                
                # 有效 token 数
                valid_mask = (target_ids != -100)
                valid_tokens = valid_mask.sum().item()
                
                if valid_tokens == 0:
                    prev_end_loc = end_loc
                    continue
                
                # 前向传播
                with torch.no_grad():
                    outputs = self.model(window_input_ids, labels=target_ids)
                    
                    # 获取每个 token 的 loss（用于诊断）
                    logits = outputs.logits
                    shift_logits = logits[:, :-1, :].contiguous()
                    shift_labels = target_ids[:, 1:].contiguous()
                    
                    loss_fct = torch.nn.CrossEntropyLoss(reduction='none', ignore_index=-100)
                    token_losses = loss_fct(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1)
                    )
                    
                    # 统计异常 token
                    valid_losses = token_losses[token_losses > 0]
                    if len(valid_losses) > 0:
                        low_loss_mask = valid_losses < 0.1
                        high_loss_mask = valid_losses > 5.0
                        
                        if low_loss_mask.any():
                            low_indices = torch.where(low_loss_mask)[0][:5]  # 只保存前5个
                            for idx in low_indices:
                                token_id = shift_labels.view(-1)[idx].item()
                                if token_id != -100:
                                    low_loss_tokens.append({
                                        'token': self.tokenizer.decode([token_id]),
                                        'token_id': token_id,
                                        'loss': valid_losses[idx].item()
                                    })
                        
                        if high_loss_mask.any():
                            high_indices = torch.where(high_loss_mask)[0][:5]
                            for idx in high_indices:
                                token_id = shift_labels.view(-1)[idx].item()
                                if token_id != -100:
                                    high_loss_tokens.append({
                                        'token': self.tokenizer.decode([token_id]),
                                        'token_id': token_id,
                                        'loss': valid_losses[idx].item()
                                    })
                    
                    # 累积 NLL
                    neg_log_likelihood = outputs.loss.item() * valid_tokens
                
                total_nll += neg_log_likelihood
                total_tokens += valid_tokens
                
                prev_end_loc = end_loc
                if end_loc == seq_len:
                    break
            
            # 累积字符和字节统计
            total_chars += char_count
            total_bytes += byte_count
        
        # 计算各种指标
        if total_tokens > 0:
            # 1. Token-level metrics (传统指标)
            avg_nll_per_token = total_nll / total_tokens
            token_ppl = np.exp(avg_nll_per_token)
            
            # 2. Character-level metrics (公平对比指标)
            avg_nll_per_char = total_nll / total_chars if total_chars > 0 else float('inf')
            char_ppl = np.exp(avg_nll_per_char)
            bits_per_char = avg_nll_per_char / np.log(2)  # 转换为 bits
            
            # 3. Byte-level metrics (最公平的对比指标)
            avg_nll_per_byte = total_nll / total_bytes if total_bytes > 0 else float('inf')
            byte_ppl = np.exp(avg_nll_per_byte)
            bits_per_byte = avg_nll_per_byte / np.log(2)
            
            # 4. 计算分词粒度
            tokens_per_char = total_tokens / total_chars if total_chars > 0 else 0
            tokens_per_byte = total_tokens / total_bytes if total_bytes > 0 else 0
            
        else:
            token_ppl = char_ppl = byte_ppl = float('inf')
            bits_per_char = bits_per_byte = float('inf')
            avg_nll_per_token = avg_nll_per_char = avg_nll_per_byte = float('inf')
            tokens_per_char = tokens_per_byte = 0
        
        return {
            # 传统指标（不公平）
            'token_ppl': token_ppl,
            'avg_nll_per_token': avg_nll_per_token,
            'total_tokens': total_tokens,
            
            # 公平对比指标
            'char_ppl': char_ppl,
            'bits_per_char': bits_per_char,
            'total_chars': total_chars,
            
            # 最公平指标
            'byte_ppl': byte_ppl,
            'bits_per_byte': bits_per_byte,
            'total_bytes': total_bytes,
            
            # 分词粒度指标
            'tokens_per_char': tokens_per_char,
            'tokens_per_byte': tokens_per_byte,
            'chars_per_token': 1/tokens_per_char if tokens_per_char > 0 else 0,
            'bytes_per_token': 1/tokens_per_byte if tokens_per_byte > 0 else 0,
            
            # 诊断信息
            'num_texts': len(texts),
            'low_loss_token_samples': low_loss_tokens[:20],  # 保存前20个
            'high_loss_token_samples': high_loss_tokens[:20]
        }


def load_jsonl_data(file_path: str, max_samples: int = None) -> List[str]:
    """加载 JSONL 数据"""
    texts = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            data = json.loads(line)
            if 'text' in data:
                texts.append(data['text'])
    return texts


def main():
    """主函数"""
    config = {
        "model_name": "/home/xuhaojie/jupyterlab/models/Qwen3-14B",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "languages": {
            "English": "/home/xuhaojie/jupyterlab/TopxGenPro/flore_dev_js/eng_Latn.jsonl",
            "Khmer": "/home/xuhaojie/jupyterlab/TopxGenPro/flore_dev_js/khm_Khmr.jsonl",
            "Burmese": "/home/xuhaojie/jupyterlab/TopxGenPro/flore_dev_js/mya_Mymr.jsonl",
            "Lao": "/home/xuhaojie/jupyterlab/TopxGenPro/flore_dev_js/lao_Laoo.jsonl",
            "Azerbaijani":"/home/xuhaojie/jupyterlab/TopxGenPro/flore_dev_js/azj_Latn.jsonl",
            "Kazakh":"/home/xuhaojie/jupyterlab/TopxGenPro/flore_dev_js/kaz_Cyrl.jsonl",
            "Nepali":"/home/xuhaojie/jupyterlab/TopxGenPro/flore_dev_js/npi_Deva.jsonl"
        },
        "max_samples": 100,
        "max_length": 2048,
        "stride": 1024
    }
    
    calculator = FairPerplexityCalculator(
        model_name=config["model_name"],
        device=config["device"]
    )
    
    results = {}
    tokenization_stats = {}
    
    for lang, file_path in config["languages"].items():
        logger.info(f"\n{'='*70}")
        logger.info(f"处理语言: {lang}")
        logger.info(f"{'='*70}")
        
        try:
            texts = load_jsonl_data(file_path, max_samples=config["max_samples"])
            
            if not texts:
                logger.warning(f"未找到 {lang} 的文本数据")
                continue
            
            # 1. 分析分词特征
            logger.info(f"\n[1/2] 分析 {lang} 的分词特征...")
            tok_stats = calculator.analyze_tokenization(texts)
            tokenization_stats[lang] = tok_stats
            
            logger.info(f"  平均每 Token 字符数: {tok_stats['avg_char_per_token']:.2f}")
            logger.info(f"  平均每 Token 字节数: {tok_stats['avg_byte_per_token']:.2f}")
            logger.info(f"  Token 平均长度: {tok_stats['avg_token_length']:.2f} 字符")
            
            # 2. 计算多维度指标
            logger.info(f"\n[2/2] 计算 {lang} 的多维度指标...")
            metrics = calculator.calculate_metrics(
                texts,
                max_length=config["max_length"],
                stride=config["stride"]
            )
            results[lang] = metrics
            
            # 打印结果
            logger.info(f"\n{lang} 评估结果:")
            logger.info(f"  {'='*60}")
            logger.info(f"  [传统指标 - 不公平]")
            logger.info(f"    Token-level PPL: {metrics['token_ppl']:.4f}")
            logger.info(f"    Total Tokens: {metrics['total_tokens']:,}")
            logger.info(f"  ")
            logger.info(f"  [公平对比指标]")
            logger.info(f"    Char-level PPL: {metrics['char_ppl']:.4f}")
            logger.info(f"    Bits per Character: {metrics['bits_per_char']:.4f}")
            logger.info(f"  ")
            logger.info(f"  [最公平指标 - 推荐]")
            logger.info(f"    Byte-level PPL: {metrics['byte_ppl']:.4f}")
            logger.info(f"    Bits per Byte (BPB): {metrics['bits_per_byte']:.4f}")
            logger.info(f"  ")
            logger.info(f"  [分词粒度]")
            logger.info(f"    Chars per Token: {metrics['chars_per_token']:.2f}")
            logger.info(f"    Bytes per Token: {metrics['bytes_per_token']:.2f}")
            logger.info(f"  {'='*60}")
            
        except Exception as e:
            logger.error(f"处理 {lang} 时出错: {str(e)}")
            import traceback
            traceback.print_exc()
    
    # 保存详细结果
    output = {
        'metrics': results,
        'tokenization_stats': tokenization_stats,
        'config': config
    }
    
    with open("fair_ppl_results.json", 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    # ============= 对比分析报告 =============
    print("\n" + "="*100)
    print("多语言困惑度对比分析报告")
    print("="*100)
    
    # 表1：分词粒度对比
    print("\n【表1：分词粒度分析】")
    print(f"{'语言':<12} {'Chars/Token':<15} {'Bytes/Token':<15} {'Token密度':<15}")
    print("-"*100)
    for lang in ['English', 'Khmer', 'Burmese', 'Lao']:
        if lang in results:
            m = results[lang]
            print(f"{lang:<12} {m['chars_per_token']:<15.2f} {m['bytes_per_token']:<15.2f} {m['tokens_per_char']:<15.2f}")
    
    # 表2：传统指标（不公平）
    print("\n【表2：传统 Token-level PPL（受分词影响，不推荐用于跨语言对比）】")
    print(f"{'语言':<12} {'Token PPL':<15} {'相对英语':<15} {'Tokens':<15}")
    print("-"*100)
    english_token_ppl = results.get('English', {}).get('token_ppl', 1)
    for lang in ['English', 'Khmer', 'Burmese', 'Lao']:
        if lang in results:
            m = results[lang]
            ratio = m['token_ppl'] / english_token_ppl if english_token_ppl > 0 else float('inf')
            print(f"{lang:<12} {m['token_ppl']:<15.4f} {ratio:<15.2f}x {m['total_tokens']:<15,}")
    
    # 表3：公平指标
    print("\n【表3：Byte-level 指标（最公平，推荐用于跨语言对比）】")
    print(f"{'语言':<12} {'Byte PPL':<15} {'BPB':<15} {'相对英语':<15} {'Bytes':<15}")
    print("-"*100)
    english_byte_ppl = results.get('English', {}).get('byte_ppl', 1)
    for lang in ['English', 'Khmer', 'Burmese', 'Lao']:
        if lang in results:
            m = results[lang]
            ratio = m['byte_ppl'] / english_byte_ppl if english_byte_ppl > 0 else float('inf')
            print(f"{lang:<12} {m['byte_ppl']:<15.4f} {m['bits_per_byte']:<15.4f} {ratio:<15.2f}x {m['total_bytes']:<15,}")
    
    # 表4：Character-level 指标
    print("\n【表4：Character-level 指标（较公平，适用于 Unicode 文本）】")
    print(f"{'语言':<12} {'Char PPL':<15} {'BPC':<15} {'相对英语':<15} {'Chars':<15}")
    print("-"*100)
    english_char_ppl = results.get('English', {}).get('char_ppl', 1)
    for lang in ['English', 'Khmer', 'Burmese', 'Lao']:
        if lang in results:
            m = results[lang]
            ratio = m['char_ppl'] / english_char_ppl if english_char_ppl > 0 else float('inf')
            print(f"{lang:<12} {m['char_ppl']:<15.4f} {m['bits_per_char']:<15.4f} {ratio:<15.2f}x {m['total_chars']:<15,}")
    
    print("\n" + "="*100)
    print("【结论】")
    print("1. Token-level PPL 受分词器影响严重，小语种因字节级分词导致虚假的低 PPL")
    print("2. Byte-level PPL (BPB) 是最公平的跨语言对比指标")
    print("3. Character-level PPL (BPC) 适合 Unicode 文本，但多字节字符语言仍有优势")
    print("4. 推荐使用 Bits-per-Byte (BPB) 作为标准评估指标")
    print("="*100)
    
    # 保存诊断信息
    print("\n正在保存低/高 loss token 诊断信息...")
    for lang in results:
        if results[lang].get('low_loss_token_samples'):
            print(f"\n{lang} - 低 Loss Token 示例（疑似'作弊' token）:")
            for i, item in enumerate(results[lang]['low_loss_token_samples'][:5], 1):
                print(f"  {i}. '{item['token']}' (ID: {item['token_id']}) - Loss: {item['loss']:.4f}")
    
    logger.info(f"\n完整结果已保存至: fair_ppl_results.json")


if __name__ == "__main__":
    main()