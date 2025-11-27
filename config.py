from dataclasses import dataclass, asdict
from typing import Dict, Optional


@dataclass
class MTMOGRPOConfig:
    # Base and reference models (decoder-only LLMs)
    model_name: str = "meta-llama/Llama-3.2-3B-Instruct"
    ref_model_name: Optional[str] = None  # if None, use model_name snapshot as ref

    # Languages
    source_lang: str = "en"
    target_lang: str = "ja"  # "zh" for Chinese, etc.

    # Data
    dataset_name: str = "wmt14"      # or your internal dataset
    dataset_config: str = "en-ja"    # adjust to your pair
    train_split: str = "train"
    text_column_src: str = "translation.en"
    text_column_tgt: str = "translation.ja"

    # Prompt template (like in Table 1 of the paper) :contentReference[oaicite:7]{index=7}
    prompt_template: str = (
        "Translate the following {src_lang} into easily readable {tgt_lang}.\n"
        "{src_text}"
    )

    # Training hyperparams (roughly inspired by Table 12) :contentReference[oaicite:8]{index=8}
    learning_rate: float = 2e-6
    weight_decay: float = 0.1
    adam_beta1: float = 0.9
    adam_beta2: float = 0.99
    batch_size: int = 4          # prompts per batch (before grouping)
    group_size: int = 8          # G in the paper
    num_train_epochs: int = 3
    max_train_steps: int = 3000  # or computed from epochs
    max_new_tokens: int = 128

    # Sampling config
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50

    # PPO / GRPO bits
    clip_range: float = 0.2
    kl_beta: float = 0.04

    # Reward weights (optional; 1.0 = equal weight)
    reward_weights: Dict[str, float] = None  # {"bleurt": 1.0, "readability": 1.0, "lang_valid": 1.0}

    # Language penalty
    lang_penalty: float = 5.0  # negative reward if wrong language

    # Logging / checkpoints
    output_dir: str = "checkpoints/mt-mogrpo"
    log_every: int = 50
    save_every: int = 500

    def __post_init__(self):
        if self.ref_model_name is None:
            self.ref_model_name = self.model_name
        if self.reward_weights is None:
            self.reward_weights = {
                "bleurt": 1.0,
                "readability": 1.0,
                "lang_valid": 1.0,
            }

    def to_dict(self):
        return asdict(self)
