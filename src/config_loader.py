"""
配置加载和验证模块（支持消融实验）
"""

import yaml
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from pydantic import BaseModel, Field, field_validator, model_validator


class ExperimentConfig(BaseModel):
    """实验元信息配置"""
    name: str = Field(default="", description="实验名称")
    description: str = Field(default="", description="实验描述")
    tags: List[str] = Field(default_factory=list, description="实验标签")


class LanguageConfig(BaseModel):
    """语言配置"""
    name: str = Field(..., description="语言名称")
    code: str = Field(..., description="语言代码")


# ===== 消融实验1：段落采样策略配置 =====

class RandomSamplingConfig(BaseModel):
    """随机采样策略配置"""
    file_paths: List[str] = Field(..., description="所有语言文件路径列表")
    file_weights: Optional[Dict[str, float]] = Field(
        default=None,
        description="各文件权重（可选，不设置则均等）"
    )
    
    @model_validator(mode='after')
    def validate_weights(self) -> 'RandomSamplingConfig':
        """验证权重配置"""
        if self.file_weights:
            # 检查权重键是否都在file_paths中
            weight_keys = set(self.file_weights.keys())
            path_set = set(self.file_paths)
            
            if not weight_keys.issubset(path_set):
                unknown = weight_keys - path_set
                raise ValueError(f"权重配置中包含未知路径: {unknown}")
            
            # 检查权重总和
            total = sum(self.file_weights.values())
            if not (0.99 <= total <= 1.01):
                raise ValueError(f"权重总和必须为1.0，当前为{total}")
        
        return self


class LayeredSamplingConfig(BaseModel):
    """分层采样策略配置"""
    layers: Dict[str, List[str]] = Field(..., description="语言分层配置")
    sampling_ratio: Dict[str, float] = Field(..., description="各层采样比例")
    layer_weights: Dict[str, Dict[str, float]] = Field(
        default_factory=dict,
        description="层内语言权重"
    )
    
    @field_validator('sampling_ratio')
    @classmethod
    def validate_sampling_ratio(cls, v: Dict[str, float]) -> Dict[str, float]:
        """验证采样比例总和为1.0"""
        total = sum(v.values())
        if not (0.99 <= total <= 1.01):
            raise ValueError(f"采样比例总和必须为1.0，当前为{total}")
        return v
    
    @model_validator(mode='after')
    def validate_layers_consistency(self) -> 'LayeredSamplingConfig':
        """验证层配置的一致性"""
        ratio_keys = set(self.sampling_ratio.keys())
        layer_keys = set(self.layers.keys())
        if ratio_keys != layer_keys:
            raise ValueError(f"采样比例键 {ratio_keys} 与层配置键 {layer_keys} 不一致")
        
        return self


class ParagraphPoolConfig(BaseModel):
    """段落池配置（支持多种采样策略）"""
    language_paths: Dict[str, str] = Field(..., description="语言文件路径映射")
    sampling_strategy: str = Field(
        default="layered",
        pattern="^(random|layered)$",
        description="采样策略：random或layered"
    )
    
    # 策略特定配置
    random_config: Optional[RandomSamplingConfig] = Field(
        default=None,
        description="随机采样配置"
    )
    layered_config: Optional[LayeredSamplingConfig] = Field(
        default=None,
        description="分层采样配置"
    )
    
    @model_validator(mode='after')
    def validate_strategy_config(self) -> 'ParagraphPoolConfig':
        """验证策略配置的完整性"""
        if self.sampling_strategy == "random":
            if not self.random_config:
                raise ValueError("random策略需要提供random_config配置")
        elif self.sampling_strategy == "layered":
            if not self.layered_config:
                raise ValueError("layered策略需要提供layered_config配置")
            
            # 验证所有语言都有对应的路径
            all_langs = set()
            for langs in self.layered_config.layers.values():
                all_langs.update(langs)
            
            missing_langs = all_langs - set(self.language_paths.keys())
            if missing_langs:
                raise ValueError(f"语言 {missing_langs} 在层配置中但缺少文件路径")
        
        return self


# ===== 消融实验2：Prompt策略配置 =====

class UnifiedPromptConfig(BaseModel):
    """统一Prompt配置"""
    template_file: Optional[str] = Field(
        default=None,
        description="模板文件路径"
    )
    template: Optional[str] = Field(
        default=None,
        description="直接内嵌的模板内容"
    )
    
    @model_validator(mode='after')
    def validate_template_source(self) -> 'UnifiedPromptConfig':
        """验证模板来源"""
        if not self.template_file and not self.template:
            raise ValueError("必须提供template_file或template之一")
        
        if self.template_file and self.template:
            raise ValueError("template_file和template不能同时设置")
        
        return self


class TopicSpecificPromptConfig(BaseModel):
    """Topic-specific Prompt配置"""
    topic_template_mapping: Optional[Dict[str, str]] = Field(
        default=None,
        description="topic到模板文件的映射"
    )
    default_template_file: Optional[str] = Field(
        default=None,
        description="默认模板文件路径"
    )
    topic_templates: Optional[Dict[str, str]] = Field(
        default=None,
        description="topic到模板内容的直接映射"
    )
    
    @model_validator(mode='after')
    def validate_config(self) -> 'TopicSpecificPromptConfig':
        """验证配置完整性"""
        # 至少需要一种配置方式
        if not any([
            self.topic_template_mapping,
            self.topic_templates
        ]):
            raise ValueError(
                "必须提供topic_template_mapping或topic_templates之一"
            )
        
        # 必须提供默认模板
        if not self.default_template_file and not self.topic_templates:
            raise ValueError("必须提供default_template_file作为后备")
        
        return self


class PromptConfig(BaseModel):
    """Prompt配置（支持多种策略）"""
    strategy: str = Field(
        default="unified",
        pattern="^(unified|topic_specific)$",
        description="Prompt策略"
    )
    
    unified_config: Optional[UnifiedPromptConfig] = Field(
        default=None,
        description="统一Prompt配置"
    )
    topic_specific_config: Optional[TopicSpecificPromptConfig] = Field(
        default=None,
        description="Topic-specific Prompt配置"
    )
    
    @model_validator(mode='after')
    def validate_strategy_config(self) -> 'PromptConfig':
        """验证策略配置"""
        if self.strategy == "unified":
            if not self.unified_config:
                raise ValueError("unified策略需要提供unified_config配置")
        elif self.strategy == "topic_specific":
            if not self.topic_specific_config:
                raise ValueError(
                    "topic_specific策略需要提供topic_specific_config配置"
                )
        
        return self


class SeedDataConfig(BaseModel):
    """种子数据配置"""
    categories_file: str = Field(..., description="主题分类文件路径")
    sentences_file: str = Field(..., description="种子句子文件路径")
    paragraph_pool: ParagraphPoolConfig = Field(..., description="段落池配置")


class GenerationConfig(BaseModel):
    """生成参数配置"""
    n_iterations: int = Field(gt=0, description="生成迭代次数")
    n_paragraphs_per_iteration: int = Field(gt=0, description="每次迭代生成段落数")
    n_seed_paragraphs: int = Field(gt=0, description="每次采样的种子段落数")
    n_seed_sentences: int = Field(gt=0, description="每次采样的种子句子数")
    balance_strategy: str = Field(
        default="min_count",
        pattern="^(random|min_count)$",
        description="主题平衡策略"
    )


class LLMConfig(BaseModel):
    """LLM配置"""
    model_path: str = Field(..., description="模型路径")
    api_base: str = Field(..., description="API端点")
    api_key: str = Field(default="EMPTY", description="API密钥")
    max_tokens: int = Field(gt=0, default=2048, description="最大token数")
    temperature: float = Field(ge=0.0, le=2.0, default=1.0, description="采样温度")
    top_p: float = Field(ge=0.0, le=1.0, default=0.95, description="nucleus采样参数")
    top_k: int = Field(gt=0, default=20, description="top-k采样参数")
    presence_penalty: float = Field(ge=0.0, le=2.0, default=1.0, description="存在惩罚")


class OutputConfig(BaseModel):
    """输出配置"""
    base_dir: str = Field(..., description="输出基础目录")
    success_file: str = Field(..., description="成功输出文件名")
    failure_file: str = Field(..., description="失败输出文件名")
    log_file: str = Field(..., description="日志文件名")
    experiment_summary_file: str = Field(
        default="experiment_summary.json",
        description="实验结果汇总文件"
    )
    
    def get_full_path(self, filename: str) -> Path:
        """获取完整路径"""
        return Path(self.base_dir) / filename
    
    @property
    def success_path(self) -> Path:
        return self.get_full_path(self.success_file)
    
    @property
    def failure_path(self) -> Path:
        return self.get_full_path(self.failure_file)
    
    @property
    def log_path(self) -> Path:
        return self.get_full_path(self.log_file)
    
    @property
    def summary_path(self) -> Path:
        return self.get_full_path(self.experiment_summary_file)


class TopXGenConfig(BaseModel):
    """顶层配置（支持消融实验）"""
    experiment: ExperimentConfig = Field(
        default_factory=ExperimentConfig,
        description="实验元信息"
    )
    language: LanguageConfig
    seed_data: SeedDataConfig
    prompt: PromptConfig
    generation: GenerationConfig
    llm: LLMConfig
    output: OutputConfig
    
    @classmethod
    def from_yaml(cls, config_path: str | Path) -> 'TopXGenConfig':
        """从YAML文件加载配置"""
        config_path = Path(config_path)
        
        if not config_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        
        with open(config_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        
        return cls(**config_dict)
    
    def validate_paths(self) -> None:
        """验证所有文件路径是否存在"""
        paths_to_check = {
            "主题分类文件": self.seed_data.categories_file,
            "种子句子文件": self.seed_data.sentences_file,
        }
        
        # 添加所有语言文件路径
        for lang_code, path in self.seed_data.paragraph_pool.language_paths.items():
            paths_to_check[f"语言文件 ({lang_code})"] = path
        
        # 添加prompt模板文件路径
        if self.prompt.strategy == "unified":
            if self.prompt.unified_config.template_file:
                paths_to_check["Prompt模板文件"] = (
                    self.prompt.unified_config.template_file
                )
        elif self.prompt.strategy == "topic_specific":
            config = self.prompt.topic_specific_config
            
            if config.default_template_file:
                paths_to_check["默认Prompt模板"] = config.default_template_file
            
            if config.topic_template_mapping:
                for topic, path in config.topic_template_mapping.items():
                    paths_to_check[f"Prompt模板 ({topic})"] = path
        
        missing_paths = []
        for name, path in paths_to_check.items():
            if not Path(path).exists():
                missing_paths.append(f"{name}: {path}")
        
        if missing_paths:
            raise FileNotFoundError(
                "以下路径不存在:\n" + "\n".join(missing_paths)
            )
    
    def ensure_output_dirs(self) -> None:
        """确保输出目录存在"""
        Path(self.output.base_dir).mkdir(parents=True, exist_ok=True)


class ConfigLoader:
    """配置加载器工具类"""
    
    @staticmethod
    def load_config(config_path: str | Path) -> TopXGenConfig:
        """加载并验证配置文件"""
        config = TopXGenConfig.from_yaml(config_path)
        config.validate_paths()
        config.ensure_output_dirs()
        return config
    
    @staticmethod
    def load_multiple_configs(
        config_dir: str | Path,
        pattern: str = "*.yaml"
    ) -> Dict[str, TopXGenConfig]:
        """批量加载配置文件"""
        config_dir = Path(config_dir)
        configs = {}
        
        for config_file in config_dir.glob(pattern):
            try:
                config = ConfigLoader.load_config(config_file)
                # 使用实验名称作为key
                key = config.experiment.name or config.language.code
                configs[key] = config
            except Exception as e:
                print(f"加载配置失败 {config_file}: {e}")
        
        return configs