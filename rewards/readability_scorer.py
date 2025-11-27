from typing import List, Literal, Optional

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from huggingface_hub import PyTorchModelHubMixin
from jreadability import compute_readability


TargetLang = Literal["ja", "zh", "other"]


class JapaneseReadabilityScorer:
    """
    jReadability: higher = easier text for non-native learners. :contentReference[oaicite:11]{index=11}
    """

    def __init__(self):
        pass

    def score(self, texts: List[str]) -> np.ndarray:
        # jreadability throws ZeroDivisionError on empty / sentence-less text,
        # so we guard against that and give such cases a low readability score.
        scores = []
        for t in texts:
            text = (t or "").strip()
            if not text:
                # Completely empty output -> treat as very hard to read
                scores.append(0.0)
                continue
            try:
                s = compute_readability(text)
            except ZeroDivisionError:
                # jreadability couldn't find any sentences -> penalize
                s = 0.0
            except Exception:
                # Any other weird parsing issue -> be safe, give low score
                s = 0.0
            scores.append(s)
        return np.asarray(scores, dtype="float32")


BASE_MODEL = "Peltarion/xlm-roberta-longformer-base-4096"


class ReadabilityModel(nn.Module, PyTorchModelHubMixin):
    """
    TRank model as described in the TRank tutorial. :contentReference[oaicite:12]{index=12}
    """

    def __init__(self, model_name: str = BASE_MODEL):
        super().__init__()
        self.model = AutoModel.from_pretrained(model_name)
        self.drop = nn.Dropout(p=0.2)
        self.fc = nn.Linear(768, 1)

    def forward(self, ids, mask):
        out = self.model(input_ids=ids, attention_mask=mask, output_hidden_states=False)
        out = self.drop(out[1])
        outputs = self.fc(out)
        return outputs


class TRankReadabilityScorer:
    """
    TRank: higher = more difficult text.
    For our reward we flip sign so higher reward = easier text, matching MO-GRPO's "higher is better".
    :contentReference[oaicite:13]{index=13}
    """

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.model = ReadabilityModel.from_pretrained("trokhymovych/TRank_readability").to(
            device
        )
        self.tokenizer = AutoTokenizer.from_pretrained("trokhymovych/TRank_readability")
        self.model.eval()

    @torch.no_grad()
    def score(self, texts: List[str]) -> np.ndarray:
        # Batch scoring for speed
        batch_size = 16
        all_scores: List[float] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            ids = enc["input_ids"].to(self.device)
            mask = enc["attention_mask"].to(self.device)
            outputs = self.model(ids, mask)  # shape [B,1]
            # TRank: higher = harder; convert to readability-reward by flipping sign
            scores = -outputs.squeeze(-1).cpu().numpy()
            all_scores.extend(scores.tolist())
        return np.asarray(all_scores, dtype="float32")


class ReadabilityScorer:
    """
    Simple dispatcher: jReadability for Japanese, TRank otherwise.
    """

    def __init__(self, target_lang: str, device: str = "cuda"):
        self.target_lang = target_lang.lower()
        self.device = device

        if self.target_lang == "ja":
            self.j_sc = JapaneseReadabilityScorer()
            self.tr_sc = None
        else:
            self.j_sc = None
            self.tr_sc = TRankReadabilityScorer(device=device)

    def score(self, texts: List[str]) -> np.ndarray:
        if self.target_lang == "ja":
            return self.j_sc.score(texts)
        else:
            return self.tr_sc.score(texts)
