from typing import Dict, Iterable, List, Tuple
from dataclasses import dataclass

from datasets import load_dataset
from torch.utils.data import DataLoader

from config import MTMOGRPOConfig


@dataclass
class MTExample:
    prompt: str
    reference: str


def build_prompt(cfg: MTMOGRPOConfig, src: str) -> str:
    return cfg.prompt_template.format(
        src_lang=cfg.source_lang,
        tgt_lang=cfg.target_lang,
        src_text=src.strip(),
    )


def load_mt_dataset(cfg: MTMOGRPOConfig) -> List[MTExample]:
    ds = load_dataset(
        cfg.dataset_name,
        cfg.dataset_config,
        split=cfg.train_split,
    )

    examples: List[MTExample] = []
    for row in ds:
        # Example assumes WMT "translation" dict with "en"/"ja" keys; adjust as needed
        src = row["translation"][cfg.source_lang]
        tgt = row["translation"][cfg.target_lang]
        prompt = build_prompt(cfg, src)
        examples.append(MTExample(prompt=prompt, reference=tgt))
    return examples


def make_dataloader(cfg: MTMOGRPOConfig, examples: List[MTExample]) -> DataLoader:
    def collate(batch: List[MTExample]) -> Dict[str, List[str]]:
        prompts = [ex.prompt for ex in batch]
        refs = [ex.reference for ex in batch]
        return {"prompts": prompts, "references": refs}

    return DataLoader(
        examples,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collate,
    )
