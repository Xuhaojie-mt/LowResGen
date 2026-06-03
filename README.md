# LowResGen：面向低资源机器翻译的合成语料生成框架

LowResGen 是一个面向低资源机器翻译任务的合成语料生成框架，主要用于实现“基于语言学相关性引导的分层数据合成”流程。项目通过相关语言篇章种子、主题集合、Prompt 模板和大语言模型生成目标低资源语言文本，为后续低资源机器翻译模型训练提供合成语料支持。

本项目主要对应低资源机器翻译研究中的数据构建环节，重点关注在真实平行语料不足的情况下，如何利用大语言模型和语言学相关性信息构造更适合目标语言分布的合成数据。

## 1. 项目功能

本项目主要包含以下功能：

* 支持低资源语言目标语段落生成；
* 支持基于 YAML 配置文件管理实验参数；
* 支持随机采样与分层采样两类篇章种子采样策略；
* 支持统一 Prompt 与 Topic-specific Prompt；
* 支持多线程并行生成，提高数据构建效率；
* 支持生成结果保存、失败样本记录和实验摘要输出；
* 支持 KNN-Instruct 和 Self-Instruct 两种对比方法；
* 支持生成文本切分、GPT 自动评分、多样性统计、PPL 评估等后处理与评估脚本。

## 2. 方法概述

LowResGen 的基本流程如下：

1. 读取 YAML 配置文件，加载实验名称、目标语言、采样策略、Prompt 策略、模型接口和输出路径；
2. 从主题集合文件中读取生成主题；
3. 从目标语言相关的高资源语言或近邻语言中采样篇章种子；
4. 根据配置构造 Prompt；
5. 调用大语言模型生成目标低资源语言段落；
6. 解析并校验模型输出；
7. 保存成功样本、失败样本、日志文件和实验摘要；
8. 后续可进一步将段落切分为句级数据，用于回译、筛选、评估和训练。

整体思路是：不直接从英语生成低资源语言翻译，而是先构造目标语言侧的单语文本，再为后续平行语料构建和低资源机器翻译训练提供数据基础。

## 3. 项目结构

```text
LowResGen/
├── main.py                         # 主入口脚本，用于启动合成语料生成实验
├── run.sh                          # 示例运行脚本
├── eval.sh                         # 示例评估脚本
├── requirements.txt                # Python 环境依赖
├── README.md                       # 项目说明文档
│
├── src/                            # 核心代码模块
│   ├── config_loader.py             # 配置文件加载
│   ├── generator.py                 # 数据生成调度与多线程编排
│   ├── llm_client.py                # 大语言模型接口封装
│   ├── output_parser.py             # 模型输出解析与校验
│   ├── prompt_builder.py            # Prompt 构造基础逻辑
│   ├── prompt_strategies.py         # Prompt 策略实现
│   ├── sampling_strategies.py       # 段落采样策略实现
│   └── seed_data_loader.py          # 种子语料与主题数据加载
│
├── config/                         # 实验配置文件
│   ├── base_config.yaml             # 基础配置
│   ├── lao/                         # Lao 相关实验配置
│   ├── khm/                         # Khmer 相关实验配置
│   ├── azj/                         # Azerbaijani 相关实验配置
│   ├── ml/                          # Malayalam 相关实验配置
│   ├── thai/                        # Thai 相关实验配置
│   ├── topic_nums/                  # 不同主题数量设置
│   ├── temperature/                 # 不同 temperature 设置
│   └── languages/                   # 语言相关配置
│
├── prompts/                        # Prompt 模板
│   ├── default.txt
│   ├── abstract_meta.txt
│   ├── business_econ.txt
│   ├── culture_hum.txt
│   ├── digital_info.txt
│   ├── life_health.txt
│   ├── media_ent_sports.txt
│   ├── nature_geo.txt
│   ├── soc_gov.txt
│   └── stem.txt
│
├── seed_corpus/                    # 相关语言篇章种子语料
│   ├── seed_en.jsonl
│   ├── seed_tha.jsonl
│   ├── seed_vie.jsonl
│   ├── seed_mya.jsonl
│   └── ...
│
├── topic_sets/                     # 主题集合
│   ├── topics_k10.json
│   ├── topics_k20.json
│   ├── topics_k40.json
│   ├── topics_k80.json
│   ├── topics_k160.json
│   ├── topics_k320.json
│   └── topics_k640.json
│
├── comparison_methods/             # 对比方法
│   ├── knn_instruct.py              # KNN-Instruct 生成方法
│   ├── self_instruct.py             # Self-Instruct 生成方法
│   ├── run_ki.sh                    # KNN-Instruct 示例脚本
│   └── run_si.sh                    # Self-Instruct 示例脚本
│
├── eval/                           # 评估脚本
│   ├── gpt_score.py                 # GPT 自动评分
│   ├── diversity_calcu.py           # 多样性计算
│   ├── qwen_online_ppl.py           # Qwen PPL 评估
│   ├── cacu_lao_len.py              # Lao 长度统计
│   └── cacu_lao_diversity.py        # Lao 多样性统计
│
├── scripts/                        # 数据处理、统计和绘图脚本
│   ├── split_jsonl_text.py           # 将段落级输出切分为句级数据
│   ├── batch_generate.py
│   ├── analyze_experiments.py
│   ├── score_en2lo_nll.py
│   └── ...
│
├── eval_train_model/               # 翻译模型推理与吞吐测试相关脚本
│   ├── infer_en2lo_vllm.py
│   ├── bench_en2lo_throughput.py
│   ├── run_en2lo.sh
│   └── run_vllm.sh
│
├── flore_dev_js/                   # FLORES 开发集 jsonl 形式示例
├── wiki_100/                       # 小规模 wiki 示例语料
├── few_shot/                       # few-shot 示例 Prompt
├── lang_sim_analysis/              # 语言相似度分析脚本
└── phd_draw/                       # 论文绘图相关文件
```

## 4. 环境配置

建议使用 Conda 创建独立环境：

```bash
conda create -n lowresgen python=3.10
conda activate lowresgen
```

安装依赖：

```bash
pip install -r requirements.txt
```

推荐运行环境：

```text
Python >= 3.10
CUDA 12.x
PyTorch 2.6.0
Transformers 4.51.3
vLLM 0.8.5.post1
```

如果使用本地大语言模型服务，需要提前启动 OpenAI-compatible API 服务，例如 vLLM 服务。

示例：

```bash
vllm serve /path/to/Qwen3-14B \
  --served-model-name Qwen3-14B \
  --port 8010 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.6 \
  --generation-config vllm 
```

实际模型路径和端口需要根据本地环境调整。

## 5. 数据准备

项目运行需要准备以下几类数据：

### 5.1 主题集合

主题集合文件位于：

```text
topic_sets/
```

例如：

```text
topic_sets/topics_k640.json
```

该文件用于控制生成主题数量和主题类别。

### 5.2 篇章种子语料

篇章种子文件位于：

```text
seed_corpus/
```

例如：

```text
seed_corpus/seed_en.jsonl
seed_corpus/seed_tha.jsonl
seed_corpus/seed_vie.jsonl
seed_corpus/seed_mya.jsonl
```

这些文件用于为目标低资源语言生成提供相关语言篇章种子。

### 5.3 FLORES 数据

部分实验配置中需要指定 FLORES-200 数据路径，例如：

```yaml
sentences_file: "/path/to/flores200_dataset/dev/lao_Laoo.dev"
```

请将配置文件中的绝对路径修改为自己本地的数据路径。FLORES-200 数据集可从 Hugging Face 下载：[Muennighoff/flores200](https://huggingface.co/datasets/Muennighoff/flores200)。

## 6. 配置文件说明

LowResGen 主要通过 YAML 文件管理实验参数。配置文件通常位于：

```text
config/lao/
config/khm/
config/azj/
config/topic_nums/
config/temperature/
```

一个典型配置文件包含以下部分：

```yaml
experiment:
  name: "ablation1_layered_sampling"
  description: "使用基于语言关系的分层采样策略"
  tags: ["ablation", "paragraph_sampling", "experimental"]

language:
  name: "Lao"
  code: "lao"

seed_data:
  categories_file: "topic_sets/topics_k640.json"
  sentences_file: "/path/to/flores200_dataset/dev/lao_Laoo.dev"

prompt:
  strategy: "unified"

generation:
  n_iterations: 16000
  n_paragraphs_per_iteration: 3

llm:
  model_path: "/path/to/Qwen3-14B"
  api_base: "http://localhost:8010/v1"
  api_key: "EMPTY"

output:
  base_dir: "output/lao/ablation1_layered_all"
```

### 6.1 采样策略

项目目前主要支持3类采样策略。

#### 单语采样

随机采样用于基线实验，从给定种子语料中随机选择篇章。

配置示例：

```yaml
  paragraph_pool:
    sampling_strategy: "random"
    
    language_paths:
      tha: "/data/seed_corpus/tha/seed_tha.jsonl"
```

#### 随机采样

随机采样用于基线实验，从给定种子语料中随机选择篇章。

配置示例：

```yaml
  paragraph_pool:
    sampling_strategy: "random"
    
    language_paths:
      tha: "/data/seed_corpus/tha/seed_tha.jsonl"
      vie: "/data/seed_corpus/vi/seed_vie.jsonl"
      khm: "/data/seed_corpus/km/seed_khm.jsonl"
      mya: "/data/seed_corpus/my/seed_mya.jsonl"
```

#### 分层采样

分层采样根据语言学相关性将相关语言划分为不同层级，例如核心层、支持层和补充层。

配置示例：

```yaml
paragraph_pool:
  sampling_strategy: "layered"

  layered_config:
    layers:
      core: ["tha"]
      support: ["en", "mya"]
      supplement: ["vie"]

    sampling_ratio:
      core: 0.60
      support: 0.30
      supplement: 0.10
```

### 6.2 Prompt 策略

项目支持统一 Prompt 和 Topic-specific Prompt。

#### 统一 Prompt

```yaml
prompt:
  strategy: "unified"
  unified_config:
    template_file: "prompts/default.txt"
```

#### Topic-specific Prompt

```yaml
prompt:
  strategy: "topic_specific"
```

待补充：Topic-specific Prompt 的完整配置字段可在后续根据具体配置文件继续补充。

### 6.3 生成参数

```yaml
generation:
  n_iterations: 16000
  n_paragraphs_per_iteration: 3
  n_seed_paragraphs: 2
  n_seed_sentences: 2
  balance_strategy: "min_count"
```

字段说明：

```text
n_iterations                 生成迭代次数
n_paragraphs_per_iteration   每次迭代生成的段落数量
n_seed_paragraphs            每次构造 Prompt 使用的种子段落数量
n_seed_sentences             每次构造 Prompt 使用的种子句子数量
balance_strategy             主题均衡策略
```

### 6.4 大语言模型接口

```yaml
llm:
  model_path: "/path/to/Qwen3-14B"
  api_base: "http://localhost:8010/v1"
  api_key: "EMPTY"
  max_tokens: 4096
  temperature: 1.0
  top_p: 0.95
  top_k: 20
  presence_penalty: 1.0
```

说明：

```text
model_path        本地模型路径
api_base          OpenAI-compatible API 地址
api_key           API Key，本地服务通常可设为 EMPTY
max_tokens        最大生成长度
temperature       采样温度
top_p             nucleus sampling 参数
top_k             top-k sampling 参数
presence_penalty  重复惩罚参数
```

注意：不要将真实 API Key 写入公开仓库。建议使用环境变量管理密钥。

## 7. 使用指南

### 7.1 运行单个实验

主入口为项目根目录下的 `main.py`。

#### 消融实验 1：单语采样

```bash
python main.py --config config/lao/ablation1_random_en.yaml --verbose
```
#### 消融实验 2：基线，随机采样

```bash
python main.py --config config/lao/ablation1_random.yaml --verbose
```

#### 消融实验 3：实验组，分层采样

```bash
python main.py --config config/lao/ablation1_layered.yaml --verbose
```

也有针对topic选择、temp选择、prompt选择的消融实验配置，分别对应不同的config文件

### 7.2 设置并发线程数

程序支持多线程并行生成，可通过 `--workers` 设置并发线程数。

```bash
python main.py --config config/lao/ablation1_layered.yaml --verbose --workers 16
```

参数说明：

```text
--config      指定单个 YAML 配置文件
--verbose     显示详细运行信息
--workers     设置并发线程数，默认为 5
```

### 7.3 批量运行实验

如果需要批量运行某个目录下的多个 YAML 配置文件，可以使用：

```bash
python main.py --config-dir config/lao --pattern "ablation*.yaml" --verbose --workers 16
```

参数说明：

```text
--config-dir  指定配置文件目录
--pattern     指定配置文件匹配模式，默认为 *.yaml
```

例如，批量运行 Lao 相关消融实验：

```bash
python main.py --config-dir config/lao --pattern "ablation*.yaml" --verbose --workers 16
```

批量运行不同主题数量实验：

```bash
python main.py --config-dir config/topic_nums --pattern "*.yaml" --verbose --workers 16
```

批量运行不同温度实验：

```bash
python main.py --config-dir config/temperature --pattern "*.yaml" --verbose --workers 16
```

## 8. 输出文件说明

生成结果由 YAML 配置文件中的 `output` 字段控制。

示例：

```yaml
output:
  base_dir: "output/lao/ablation1_layered_all"
  success_file: "lao_success.jsonl"
  failure_file: "lao_failure.jsonl"
  success_sentences_file: "lao_success.sentences.jsonl"
  gpt_eval_file: "lao_success.sentences.gpt_eval.jsonl"
  gpt_eval_summary_file: "lao_success.sentences.gpt_eval.summary.json"
  log_file: "lao_generation.log"
  experiment_summary_file: "experiment_summary.json"
```

生成后通常会得到：

```text
output/lao/ablation1_layered_all/
├── lao_success.jsonl
├── lao_failure.jsonl
├── lao_success.sentences.jsonl
├── lao_success.sentences.gpt_eval.jsonl
├── lao_success.sentences.gpt_eval.summary.json
├── lao_generation.log
└── experiment_summary.json
```

文件说明：

```text
success.jsonl                  成功生成的段落级样本
failure.jsonl                  生成失败或解析失败的样本
success.sentences.jsonl        由段落切分得到的句级样本
gpt_eval.jsonl                 GPT 自动评估的样本级结果
gpt_eval.summary.json          GPT 自动评估的统计摘要
generation.log                 生成过程日志
experiment_summary.json        实验运行摘要
```

待补充：如果需要更精确说明每个 jsonl 文件的字段，需要补充一两行实际输出样例。

## 9. 段落切分为单句

生成得到的低资源语言段落可以进一步切分为句级数据。

```bash
python scripts/split_jsonl_text.py config/lao/ablation1_random.yaml
```

该步骤通常用于将段落级生成结果转换为句级样本，便于后续回译、质量评估或训练数据构造。

也可以对分层采样实验结果进行切分：

```bash
python scripts/split_jsonl_text.py config/lao/ablation1_layered.yaml
```

## 10. 单语质量评估-GPT score

项目提供基于 GPT 的自动评估脚本，可对生成文本进行抽样评分。

```bash
python eval/gpt_score.py config/lao/ablation1_random.yaml
```

也可以评估分层采样结果：

```bash
python eval/gpt_score.py config/lao/ablation1_layered.yaml
```

评估相关参数通常在 YAML 配置文件的 `eval` 字段中设置：

```yaml
eval:
  method: "gpt"
  sampling:
    n_samples: 200
    random_seed: 42
  llm:
    model: "gpt-5"
    api_base: "https://api.example.com/v1"
    api_key_env: "OPENAI_API_KEY"
    temperature: 0.0
    max_tokens: 512
```

建议使用环境变量保存 API Key：

```bash
export OPENAI_API_KEY="your_api_key_here"
```

注意：不要在配置文件中直接写入真实 API Key。

## 11. 单语多样性评估

项目提供了单语语义多样性评估脚本，可用于评估生成语料内部的语义覆盖范围和重复程度。脚本默认读取 JSONL 文件中每一行的 `text` 字段，并基于句向量计算全局离散度和局部多样性。

运行示例：

```bash
python eval/diversity_calcu.py output/lao/ablation1_layered_all/lao_success.sentences.jsonl
```

也可以指定输出文件路径：

```bash
python eval/diversity_calcu.py \
    output/lao/ablation1_layered_all/lao_success.sentences.jsonl \
    --output output/lao/ablation1_layered_all/lao_success.sentences.metrics.json
```

常用参数说明：

```text
input_file       输入 JSONL 文件路径，每行应包含 text 字段
--model          句向量模型，可选 labse 或 multilingual-e5，默认 labse
--k              局部多样性计算中的近邻数量，默认 20
--sample-size    全局两两距离计算时的抽样数量，默认 10000
--max-samples    最多读取的样本数量，默认读取全部样本
--batch-size     句向量编码 batch size，默认 32
--output         输出 JSON 文件路径，默认保存为 metrics.json 文件
```

例如，只抽取前 10000 条样本进行多样性评估：

```bash
python eval/diversity_calcu.py \
    output/lao/ablation1_layered_all/lao_success.sentences.jsonl \
    --model labse \
    --k 20 \
    --max-samples 10000 \
    --batch-size 32 \
    --output output/lao/ablation1_layered_all/lao_diversity.metrics.json
```

输出结果包括：

```text
n_samples                  样本数量
avg_length                 平均词数
median_length              中位词数
global_dispersion          全局语义离散度，越高表示整体语义覆盖越广
global_dispersion_ci       全局离散度的置信区间
knn_similarity             k 近邻平均相似度，越低表示局部重复越少
local_diversity            局部多样性，越高表示局部重复程度越低
```

注意：该脚本默认使用 LaBSE 句向量模型。如果本地 LaBSE 模型路径不同，需要在 `eval/diversity_calcu.py` 中修改模型路径；也可以使用 `--model multilingual-e5` 切换为 multilingual-e5 模型。


## 12. 运行对比方法

项目包含两个对比方法：KNN-Instruct 和 Self-Instruct。

相关代码位于：

```text
comparison_methods/
```

### 12.1 KNN-Instruct

进入对比方法目录：

```bash
cd comparison_methods
```

运行 KNN-Instruct：

```bash
python knn_instruct.py \
    --language Azerbaijani \
    --flores_path /path/to/flores200_dataset/dev/azj_Latn.dev \
    --num_threads 32 \
    --max_total_instructions 100000 \
    --number_of_rounds 8
```

参数说明：

```text
--language                 目标语言名称
--flores_path              FLORES-200 dev 文件路径
--num_threads              并发线程数
--max_total_instructions   最大生成指令数量
--number_of_rounds         迭代轮数
```

### 12.2 Self-Instruct

进入对比方法目录：

```bash
cd comparison_methods
```

运行 Self-Instruct：

```bash
python self_instruct.py \
    --language Lao \
    --flores_path /path/to/flores200_dataset/dev/lao_Laoo.dev \
    --num_total_instructions 100000 \
    --num_threads 16 \
    --queue_depth 32
```

参数说明：

```text
--language                目标语言名称
--flores_path             FLORES-200 dev 文件路径
--num_total_instructions  最大生成指令数量
--num_threads             并发线程数
--queue_depth             任务队列深度
```


## 13. 翻译模型推理与吞吐测试

`eval_train_model/` 目录中包含翻译模型推理和吞吐测试相关脚本：

```text
eval_train_model/
├── infer_en2lo_vllm.py
├── bench_en2lo_throughput.py
├── convert_jsonl_to_txt.py
├── run_en2lo.sh
├── run_vllm.sh
└── batch_run_lora.sh
```

这些脚本主要用于后续低资源机器翻译模型验证、vLLM 推理和吞吐效率测试。









