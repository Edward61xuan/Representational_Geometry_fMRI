from dataclasses import dataclass, field
from typing import Optional
# from transformers.testing_utils import CaptureLogger
# from transformers.trainer_utils import get_last_checkpoint
# from transformers.utils import check_min_version, send_example_telemetry
from transformers.utils.versions import require_version
from torchscale.architecture.config import RetNetConfig
from torchscale.architecture.retnet import DecoderLayer
import retnet
import torch
import json

from transformers import MODEL_FOR_CAUSAL_LM_MAPPING
MODEL_CONFIG_CLASSES = list(MODEL_FOR_CAUSAL_LM_MAPPING.keys())
MODEL_TYPES = tuple(conf.model_type for conf in MODEL_CONFIG_CLASSES)

def save_config(config, filepath):
    with open(filepath, 'w') as f:
        json.dump(config.__dict__, f, indent=2)

def load_config(filepath,model_type):
    with open(filepath, 'r') as f:
        config_dict = json.load(f)
    if model_type == 'Retnet':
        config = RetNetConfig()
    for key, value in config_dict.items():
        setattr(config, key, value)
    return config

@dataclass
class ModelArguments:
    """
    Arguments pertaining to which model/config/tokenizer we are going to fine-tune, or train from scratch.
    """

    model_name_or_path: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "The model checkpoint for weights initialization.Don't set if you want to train a model from scratch."
            )
        },
    )
    model_type: Optional[str] = field(
        default=None,
        metadata={"help": "If training from scratch, pass a model type from the list: " + ", ".join(MODEL_TYPES)},
    )
    config_overrides: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Override some existing default config settings when a model is trained from scratch. Example: "
                "n_embd=10,resid_pdrop=0.2,scale_attn_weights=false,summary_type=cls_index"
            )
        },
    )
    config_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained config name or path if not the same as model_name"}
    )
    tokenizer_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained tokenizer name or path if not the same as model_name"}
    )
    cache_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Where do you want to store the pretrained models downloaded from huggingface.co"},
    )
    use_fast_tokenizer: bool = field(
        default=True,
        metadata={"help": "Whether to use one of the fast tokenizer (backed by the tokenizers library) or not."},
    )
    model_revision: str = field(
        default="main",
        metadata={"help": "The specific model version to use (can be a branch name, tag name or commit id)."},
    )
    use_auth_token: bool = field(
        default=False,
        metadata={
            "help": (
                "Will use the token generated when running `huggingface-cli login` (necessary to use this script "
                "with private models)."
            )
        },
    )
    torch_dtype: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Override the default `torch.dtype` and load the model under this dtype. If `auto` is passed, the "
                "dtype will be automatically derived from the model's weights."
            ),
            "choices": ["auto", "bfloat16", "float16", "float32"],
        },
    )
    low_cpu_mem_usage: bool = field(
        default=False,
        metadata={
            "help": (
                "It is an option to create the model as an empty shell, then only materialize its parameters when the pretrained weights are loaded."
                "set True will benefit LLM loading time and RAM consumption."
            )
        },
    )

    def __post_init__(self):
        if self.config_overrides is not None and (self.config_name is not None or self.model_name_or_path is not None):
            raise ValueError(
                "--config_overrides can't be used in combination with --config_name or --model_name_or_path"
            )

@dataclass
class DataTrainingArguments:
    """
    Arguments pertaining to what data we are going to input our model for training and eval.
    """

    dataset_name: Optional[str] = field(
        default=None, metadata={"help": "The name of the dataset to use (via the datasets library)."}
    )
    dataset_config_name: Optional[str] = field(
        default=None, metadata={"help": "The configuration name of the dataset to use (via the datasets library)."}
    )
    train_file: Optional[str] = field(default=None, metadata={"help": "The input training data file (a text file)."})
    validation_file: Optional[str] = field(
        default=None,
        metadata={"help": "An optional input evaluation data file to evaluate the perplexity on (a text file)."},
    )
    max_train_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "For debugging purposes or quicker training, truncate the number of training examples to this "
                "value if set."
            )
        },
    )
    max_eval_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "For debugging purposes or quicker training, truncate the number of evaluation examples to this "
                "value if set."
            )
        },
    )
    streaming: bool = field(default=False, metadata={"help": "Enable streaming mode"})
    block_size: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "Optional input sequence length after tokenization. "
                "The training dataset will be truncated in block of this size for training. "
                "Default to the model max input length for single sentence inputs (take into account special tokens)."
            )
        },
    )
    overwrite_cache: bool = field(
        default=False, metadata={"help": "Overwrite the cached training and evaluation sets"}
    )
    validation_split_percentage: Optional[int] = field(
        default=5,
        metadata={
            "help": "The percentage of the train set used as validation set in case there's no validation split"
        },
    )
    preprocessing_num_workers: Optional[int] = field(
        default=None,
        metadata={"help": "The number of processes to use for the preprocessing."},
    )
    keep_linebreaks: bool = field(
        default=True, metadata={"help": "Whether to keep line breaks when using TXT files or not."}
    )

    def __post_init__(self):
        if self.streaming:
            require_version("datasets>=2.0.0", "The streaming feature requires `datasets>=2.0.0`")

        if self.dataset_name is None and self.train_file is None and self.validation_file is None:
            raise ValueError("Need either a dataset name or a training/validation file.")
        else:
            if self.train_file is not None:
                extension = self.train_file.split(".")[-1]
                assert extension in ["csv", "json", "txt"], "`train_file` should be a csv, a json or a txt file."
            if self.validation_file is not None:
                extension = self.validation_file.split(".")[-1]
                assert extension in ["csv", "json", "txt"], "`validation_file` should be a csv, a json or a txt file."

def update_from_string(self, update_str: str):
    """
    Updates attributes of this class with attributes from `update_str`.

    The expected format is ints, floats and strings as is, and for booleans use `true` or `false`. For example:
    "n_embd=10,resid_pdrop=0.2,scale_attn_weights=false,summary_type=cls_index"

    The keys to change have to already exist in the config object.

    Args:
        update_str (`str`): String with attributes that should be updated for this class.

    """
    d = dict(x.split("=") for x in update_str.split(","))
    for k, v in d.items():
        if not hasattr(self, k):
            raise ValueError(f"key {k} isn't in the original config dict")

        old_v = getattr(self, k)
        if isinstance(old_v, bool):
            if v.lower() in ["true", "1", "y", "yes"]:
                v = True
            elif v.lower() in ["false", "0", "n", "no"]:
                v = False
            else:
                raise ValueError(f"can't derive true or false from {v} (key {k})")
        elif isinstance(old_v, int):
            v = int(v)
        elif isinstance(old_v, float):
            v = float(v)
        elif not isinstance(old_v, str):
            raise ValueError(
                f"You can only update int, float, bool or string values in the config, got {v} for key {k}"
            )

        setattr(self, k, v)
        
class RetNet():
    def __init__(self,model_type):
        
        from transformers import (
            AutoTokenizer,
        )
        model_args = ModelArguments(
        # output_dir='./results/bookcorpus/std_scale_notime',
        # overwrite_output_dir=True,
            model_type='RetNetBrain_v4', # Default Model type
            tokenizer_name='gpt2',
            # config_overrides='decoder_embed_dim=5952,decoder_ffn_embed_dim=1488,decoder_retention_heads=62,vocab_size=50257,decoder_layers=6,layernorm_embedding=True,decoder_normalize_before=False'
            # config_overrides='decoder_embed_dim=1984,decoder_ffn_embed_dim=1488,decoder_retention_heads=62,vocab_size=50257,decoder_layers=12,layernorm_embedding=True,decoder_normalize_before=False'
            # config_overrides='decoder_embed_dim=1984,decoder_ffn_embed_dim=1488,decoder_retention_heads=62,vocab_size=50257,decoder_layers=12,layernorm_embedding=True,decoder_normalize_before=False',
            config_overrides = 'vocab_size=50257' #Override for Original RetNet
        )
        data_args = DataTrainingArguments(
                dataset_name='bookcorpus',
                dataset_config_name='plain_text',
                block_size=512,
                preprocessing_num_workers=4
        )
        tokenizer_kwargs = {
            "cache_dir": model_args.cache_dir,
            "use_fast": model_args.use_fast_tokenizer,
            "revision": model_args.model_revision,
            "use_auth_token": True if model_args.use_auth_token else None,
        }
        self.config = RetNetConfig()
        update_from_string(self.config, model_args.config_overrides)
        self.config.model_type = model_args.model_type
        
        # model_path = "/home/gpt/retbrain/results/bookcorpus/std_scale_notime/checkpoint-60000/pytorch_model.bin"
        model_path = "/home/gpt/retbrain/results/bookcorpus/lyx_run/Retnet-origin/checkpoint-60000/pytorch_model.bin"
        
        if model_type == 'retnet-v3':
            self.model = retnet.RetNetBrain_v3(self.config)
        elif model_type == 'retnet-v4':
            self.model = retnet.RetNetBrain_v4(self.config)
        elif model_type == 'retnet-original':
            # self.config = CustomRetNetConfig(vocab_size=50257)
            # Original_DecoderLayer = retnet.DecoderLayer
            from torchscale.component.multiscale_retention import MultiScaleRetention
            OriginalMultiScaleRetention = MultiScaleRetention
            # retnet.DecoderLayer = CustomDecoderLayer
            MultiScaleRetention = CustomMultiScaleRetention
            config_filepath="/home/gpt/retbrain/results/bookcorpus/lyx_test/Retnet-origin/model_config.json"
            self.config = load_config(config_filepath,model_type='Retnet')
            BIASED = True
            GET_TIME = True
            if BIASED:
                self.config.retnet_use_proj_bias = True
            self.model = retnet.RetNetDecoder(self.config)
            MultiScaleRetention = OriginalMultiScaleRetention
            
            # retnet.DecoderLayer = Original_DecoderLayer
            
            # self.model = retnet.RetNetDecoder(self.config)
        self.model.load_state_dict(torch.load(model_path))
        if GET_TIME:    
            from utils import get_timeconstant

        self.model.eval()
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_args.tokenizer_name, **tokenizer_kwargs)
    
    def get_config(self):
        return self.config
    
    def get_tokenizer(self):
        return self.tokenizer
    
    def get_model(self):
        return self.model

from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer, GPT2Config, GPT2PreTrainedModel
import torch.nn as nn

class GPT2Model(GPT2PreTrainedModel):
    config_class = GPT2Config
  
    def __init__(self, config):
        
        modified_config = GPT2Config.from_dict(config.to_dict())
        modified_config.use_bias = False  # 全局关闭bias
        modified_config.scale_attn_weights = False  # 关闭masked_bias相关计算
        super().__init__(modified_config)
        # super().__init__(config)
        self.config = modified_config
        self.model = AutoModelForCausalLM.from_config(modified_config)
        # self._validate_loading()  # 初始化时自动验证
        self.tokenizer = AutoTokenizer.from_pretrained("gpt2")

    def _validate_loading(self):
        """内置参数加载验证方法（兼容model前缀）"""
        # 验证点1：检查关键参数是否存在（修改后）
        required_base_keys = [
            "transformer.wte.weight",
            "transformer.wpe.weight",
            "transformer.h.0.attn.c_attn.weight"
        ]
    
        # 存储实际找到的参数路径
        param_paths = {}
    
        # 动态匹配参数路径
        state_dict_keys = self.state_dict().keys()
        for base_key in required_base_keys:
            candidates = [base_key, f"model.{base_key}"]
            found = False
            for candidate in candidates:
                if candidate in state_dict_keys:
                    param_paths[base_key] = candidate.split('.')
                    found = True
                    break
            if not found:
                raise RuntimeError(f"参数缺失: 未找到 {base_key} 或 model.{base_key}")

        # 验证点2：参数值合理性检查（修改后）
        def get_nested_param(obj, path):
            """递归获取嵌套参数"""
            for part in path:
                obj = getattr(obj, part)
            return obj
    
        # 检查嵌入层NaN值
        wte_path = param_paths["transformer.wte.weight"]
        wte = get_nested_param(self, wte_path)
        if torch.isnan(wte).any():
            raise ValueError("检测到NaN值在token嵌入层")

        # 验证点3：对比随机初始化差异（修改后）
        random_model = self.__class__(self.config)
    
        # 获取随机模型的对应参数
        random_wte = get_nested_param(random_model, wte_path)
    
        # 计算相似度
        similarity = torch.cosine_similarity(
            random_wte.flatten().to(wte.device),
            wte.flatten(),
            dim=0
        )
        print(f"参数相似度: {similarity.item():.4f} (接近0表示加载成功)")
        if similarity > 0.1:
            raise Warning("加载参数与随机初始化相似度过高，可能未正确加载")
            

    def forward(
        self,
        input_ids,
        labels=None,
        attention_mask=None,
        # 以下参数仅为接口兼容保留
        incremental_state=None,
        features_only=False,
        return_all_hiddens=False,
        token_embeddings=None,
        **kwargs
    ):
        # 主处理逻辑
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            return_dict = True
        )

        if isinstance(outputs.logits, tuple):
            logits = outputs.logits[0]  # 取第一个有效元素
        else:
            logits = outputs.logits
        # 对齐输出格式
        assert torch.is_tensor(logits)
        return {
            'loss': outputs.loss if labels is not None else None,
            'logits': logits,
            'activation': None  # 如果不需要激活值可设为None
        }

    # 可选：添加与RetNetBrain_v4兼容的方法
    def output_layer(self, features):
        return self.model.lm_head(features)
    
    def get_config(self):
        return self.config
    def get_tokenizer(self):
        return self.tokenizer
    def get_model(self) : 
        return self.model
        
class CustomRetNetConfig(RetNetConfig):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 强制启用所有投影层的bias
        self.retnet_use_proj_bias = True  # 新增配置参数
        # 保持FFN维度与旧版一致
        self.decoder_ffn_embed_dim = 1536  # 768*2
            
        import torch.nn as nn

from torchscale.component.multiscale_retention import MultiScaleRetention
from torchscale.component.multiway_network import MultiwayWrapper
from torchscale.component.rms_norm import RMSNorm
import math

class CustomMultiScaleRetention(MultiScaleRetention):
    def __init__(self, args, embed_dim, value_dim, num_heads, gate_fn="swish"):
        super().__init__(args, embed_dim, value_dim, num_heads, gate_fn)
      
        # 覆盖投影层定义，强制启用bias
        self.q_proj = MultiwayWrapper(args, nn.Linear(embed_dim, embed_dim, bias=True))
        self.k_proj = MultiwayWrapper(args, nn.Linear(embed_dim, embed_dim, bias=True))
        self.v_proj = MultiwayWrapper(args, nn.Linear(embed_dim, value_dim, bias=True))
        self.g_proj = MultiwayWrapper(args, nn.Linear(embed_dim, value_dim, bias=True))
        self.out_proj = MultiwayWrapper(args, nn.Linear(value_dim, embed_dim, bias=True))
      
        # 重新初始化参数
        self.reset_parameters()

class CustomDecoderLayer(DecoderLayer):
    def __init__(self, args, depth, is_moe_layer=False):
        # 保留原始初始化逻辑
        super().__init__(args,depth,is_moe_layer)  # 避免直接调用原DecoderLayer的__init__
      
        # 复制原始DecoderLayer的初始化逻辑
        self.embed_dim = args.decoder_embed_dim
        self.dropout_module = torch.nn.Dropout(args.dropout)
      
        # 替换retention层
        self.retention = CustomMultiScaleRetention(
            args,
            embed_dim=args.decoder_embed_dim,
            value_dim=args.decoder_value_embed_dim,
            num_heads=args.decoder_retention_heads,
            # gate_fn=args.retnet_gate_fn
            gate_fn="swish",
        )

        # 保持原有FFN结构（确保维度兼容）
        self.ffn = self.build_ffn(self.embed_dim,args)
      
        # 保持原有norm层
        self.retention_layer_norm = MultiwayWrapper(args, RMSNorm(self.embed_dim, eps=args.layernorm_eps))
        self.ffn_layer_norm = MultiwayWrapper(args, RMSNorm(self.embed_dim, eps=args.layernorm_eps))
      
        # 保持原有deepnorm初始化
        if args.deepnorm:
            init_scale = math.pow(8.0 * args.decoder_layers, 0.25)
            for name, p in self.named_parameters():
                if "fc1" in name or "fc2" in name or "out_proj" in name or "v_proj" in name:
                    p.data.div_(init_scale)