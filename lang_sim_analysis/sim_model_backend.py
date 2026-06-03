# backend.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from vllm import LLM
from typing import List
import logging

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# 全局模型变量
model = None

def initialize_model():
    """初始化模型（只在启动时加载一次）"""
    global model
    try:
        logger.info("正在加载 Qwen3-Embedding-8B 模型...")
        model = LLM(model="Qwen/Qwen3-Embedding-8B", task="embed")
        logger.info("模型加载成功！")
    except Exception as e:
        logger.error(f"模型加载失败: {str(e)}")
        raise

def compute_embeddings(texts: List[str]) -> torch.Tensor:
    """计算文本的embeddings"""
    outputs = model.embed(texts)
    embeddings = torch.tensor([o.outputs.embedding for o in outputs])
    return embeddings

def compute_similarity(embedding1: torch.Tensor, embedding2: torch.Tensor) -> float:
    """计算两个embedding的余弦相似度"""
    similarity = (embedding1 @ embedding2.T).item()
    return similarity

@app.route('/health', methods=['GET'])
def health_check():
    """健康检查接口"""
    if model is None:
        return jsonify({"status": "error", "message": "模型未加载"}), 503
    return jsonify({"status": "ok", "message": "服务正常运行"})

@app.route('/compute_similarity', methods=['POST'])
def compute_similarity_endpoint():
    """
    计算两个文本的相似度
    请求格式: {"text1": "文本1", "text2": "文本2"}
    返回格式: {"similarity": 0.85}
    """
    try:
        data = request.get_json()
        
        if not data or 'text1' not in data or 'text2' not in data:
            return jsonify({"error": "请提供 text1 和 text2"}), 400
        
        text1 = data['text1'].strip()
        text2 = data['text2'].strip()
        
        if not text1 or not text2:
            return jsonify({"error": "文本不能为空"}), 400
        
        # 计算embeddings
        embeddings = compute_embeddings([text1, text2])
        
        # 计算相似度
        similarity = compute_similarity(embeddings[0], embeddings[1])
        
        return jsonify({
            "similarity": similarity,
            "text1_length": len(text1),
            "text2_length": len(text2)
        })
    
    except Exception as e:
        logger.error(f"计算相似度时出错: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/batch_compute_similarity', methods=['POST'])
def batch_compute_similarity_endpoint():
    """
    批量计算相似度（推荐使用，性能更好）
    请求格式: {"texts1": ["文本1", "文本2"], "texts2": ["文本3", "文本4"]}
    返回格式: {"similarities": [0.85, 0.92], "average": 0.885}
    """
    try:
        data = request.get_json()
        
        if not data or 'texts1' not in data or 'texts2' not in data:
            return jsonify({"error": "请提供 texts1 和 texts2"}), 400
        
        texts1 = data['texts1']
        texts2 = data['texts2']
        
        if len(texts1) != len(texts2):
            return jsonify({"error": "两个文本列表长度必须相同"}), 400
        
        # 合并所有文本一次性计算embeddings
        all_texts = texts1 + texts2
        embeddings = compute_embeddings(all_texts)
        
        # 分割embeddings
        n = len(texts1)
        embeddings1 = embeddings[:n]
        embeddings2 = embeddings[n:]
        
        # 计算每对文本的相似度
        similarities = []
        for i in range(n):
            sim = compute_similarity(embeddings1[i], embeddings2[i])
            similarities.append(sim)
        
        average_similarity = sum(similarities) / len(similarities)
        
        return jsonify({
            "similarities": similarities,
            "average": average_similarity,
            "count": len(similarities)
        })
    
    except Exception as e:
        logger.error(f"批量计算相似度时出错: {str(e)}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # 启动时加载模型
    initialize_model()
    
    # 启动Flask服务
    app.run(host='0.0.0.0', port=5000, debug=False)